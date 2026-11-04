/*
 * ea_capture: the KWS Stage 4b acquisition boundary (issue #3,
 * docs/results-kws-stage4b.md). Two source adapters feed one edge-audio
 * stream (the edge-audio/ submodule, pinned by SHA):
 *
 *   --source alsa  the ES8388 capture PCM (default hw:CARD=rockchipes8388,DEV=0), 16 kHz mono
 *                  S16_LE natively, read one 320-sample block (one K-06 frame,
 *                  20 ms) at a time;
 *   --source wav   a 16 kHz mono 16-bit WAV, released one 320-sample block
 *                  every 20 ms on an absolute CLOCK_MONOTONIC schedule (the
 *                  digital-injection path: the same core, queue, consumer, and
 *                  pipe as the microphone, minus the microphone).
 *
 * Two clocks, never mixed here:
 *   capture sample clock  edge-audio's first_sample_index (samples since
 *                         ea_start; the adapter mirrors it, including gaps);
 *   host monotonic clock  CLOCK_MONOTONIC in ns, the same clock as Python's
 *                         time.monotonic_ns() in the consuming process.
 * Each block carries one anchor joining them: t_acquire (CLOCK_MONOTONIC when
 * the adapter held the block in user space, right after the read or the
 * scheduled release) and, for ALSA, the driver's (hardware write position,
 * timestamp) pair from snd_pcm_status.
 *
 * Loss is counted, never inferred from time: an ALSA overrun is detected from
 * the hardware pointer (avail > buffer, stop_threshold = boundary), skipped
 * with snd_pcm_forward, and reported to edge-audio as gap_samples (E-03); a
 * slow consumer overflows edge-audio's bounded queue (drop-oldest, one
 * QUEUE_OVERFLOW event per episode, K-04). Both reach the pipe as event
 * records, and the next frame carries discontinuity = true.
 *
 * Output: binary records on stdout (struct rec, little-endian, followed by
 * FRAME int16 samples for a frame record) and a JSON run record (--meta) with
 * the negotiated ALSA configuration and every counter, written at exit.
 */
#define _GNU_SOURCE
#include <alsa/asoundlib.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "edge_audio/edge_audio.h"
#include "edge_audio/version.h"

#ifndef EA_SUBMODULE_COMMIT
#define EA_SUBMODULE_COMMIT "unknown"
#endif

#define RATE 16000u
#define FRAME 320u /* K-06: 20 ms at 16 kHz */
#define ANCHORS 4096u
#define REC_FRAME 1u
#define REC_EVENT 2u
#define FLAG_DISCONTINUITY 1u
#define FLAG_CLIPPED 2u
#define FLAG_SILENT 4u
#define FLAG_NO_ANCHOR 256u

/* One record header; 56 bytes, no padding (checked below). */
typedef struct {
    uint32_t type;         /* REC_FRAME | REC_EVENT */
    uint32_t flags;        /* frame: FLAG_*; event: ea_event_kind */
    uint64_t index;        /* frame: first_sample_index; event: at_sample */
    uint64_t value;        /* frame: hardware write position (capture clock) at t_hw; event: detail */
    int64_t t_acquire_ns;  /* frame: CLOCK_MONOTONIC when the adapter held this block */
    int64_t t_hw_ns;       /* frame: driver timestamp of that position (wav: scheduled release) */
    int64_t t_pop_ns;      /* frame: CLOCK_MONOTONIC when the consumer popped it */
    uint32_t backlog;      /* frame: samples already captured behind this block in the ALSA ring */
    uint32_t depth;        /* frame: frames captured after this one when it was popped; event: events_dropped */
} rec;
_Static_assert(sizeof(rec) == 56, "rec layout");

typedef struct {
    uint64_t end;     /* capture-clock index one past the block's last sample */
    uint64_t hw_pos;  /* hardware write position at t_hw */
    int64_t t_acquire, t_hw;
    uint32_t backlog;
} anchor;

static struct {
    const char *source, *device, *wav, *meta;
    uint32_t queue_capacity, period, buffer;
    double seconds;
} opt = { "alsa", "hw:CARD=rockchipes8388,DEV=0", NULL, NULL, 100, FRAME, 10 * FRAME, 0 };

static ea_stream *g_s;
static sem_t g_ready;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static anchor g_anchor[ANCHORS];
static uint64_t g_blocks;      /* blocks pushed (anchors written) */
static uint64_t g_clock_end;   /* adapter mirror of the capture clock */
static volatile sig_atomic_t g_stop;        /* signal, output closed, or adapter fault: stop capturing */
static int g_output_closed;
static char g_stop_reason[32];               /* first reason wins; "signal" when only g_stop is set */

static struct {
    uint64_t gap_samples, overrun_recoveries, push_failures, short_reads, status_failures;
    uint64_t frames_popped, events, events_by_kind[4], events_dropped, write_failures, no_anchor;
    uint64_t max_backlog, max_depth;
    int adapter_fault;
    char fault[160];
} g_n;

static struct {
    unsigned rate, channels, periods;
    snd_pcm_uframes_t period, buffer, avail_min, start_threshold, stop_threshold, boundary;
    char format[24], access[32], tstamp_type[16];
} g_alsa;

static int64_t mono_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static int64_t real_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void on_signal(int sig)
{
    (void)sig;
    g_stop = 1;
}

static pthread_mutex_t g_reason_lock = PTHREAD_MUTEX_INITIALIZER;

static void stop_reason(const char *why)
{
    pthread_mutex_lock(&g_reason_lock);
    if (!*g_stop_reason)
        snprintf(g_stop_reason, sizeof(g_stop_reason), "%s", why);
    pthread_mutex_unlock(&g_reason_lock);
}

static void fail_adapter(const char *what, int err)
{
    stop_reason("adapter fault");
    snprintf(g_n.fault, sizeof(g_n.fault), "%s: %s", what, err ? snd_strerror(err) : "error");
    g_n.adapter_fault = 1;
    ea_capture_fault(g_s, (uint32_t)(err < 0 ? -err : err)); /* E-06 */
}

static bool accept_profile(const ea_stream_config *cfg)
{
    return cfg->sample_rate_hz == RATE && cfg->channels == 1; /* this harness's only profile */
}

static ea_adapter_desc adapter_desc = { "rk3576-es8388-alsa", accept_profile, NULL, 0 };

/* Publishes the anchor BEFORE the push, so a consumer that pops the frame
 * always finds it; then hands the block to edge-audio and wakes the consumer. */
static void push_block(const int16_t *buf, uint64_t gap, int64_t t_acq, int64_t t_hw,
                       uint64_t hw_pos, uint32_t backlog)
{
    pthread_mutex_lock(&g_lock);
    uint64_t end = g_clock_end + gap + FRAME;
    g_anchor[g_blocks % ANCHORS] = (anchor){ end, hw_pos ? hw_pos : end, t_acq, t_hw, backlog };
    g_blocks++;
    g_clock_end = end;
    if (backlog > g_n.max_backlog)
        g_n.max_backlog = backlog;
    pthread_mutex_unlock(&g_lock);
    if (ea_capture_push_block(g_s, buf, FRAME, gap) != EA_OK)
        g_n.push_failures++;
    sem_post(&g_ready);
}

static int alsa_setup(snd_pcm_t **out)
{
    snd_pcm_t *pcm;
    snd_pcm_hw_params_t *hw;
    snd_pcm_sw_params_t *sw;
    int err;
    if ((err = snd_pcm_open(&pcm, opt.device, SND_PCM_STREAM_CAPTURE, 0)) < 0) {
        fprintf(stderr, "snd_pcm_open %s: %s\n", opt.device, snd_strerror(err));
        return err;
    }
    snd_pcm_hw_params_alloca(&hw);
    snd_pcm_sw_params_alloca(&sw);
    unsigned rate = RATE;
    snd_pcm_uframes_t period = opt.period, buffer = opt.buffer;
    int dir = 0;
#define CHECK(call)                                                            \
    do {                                                                       \
        if ((err = (call)) < 0) {                                              \
            fprintf(stderr, "%s: %s\n", #call, snd_strerror(err));             \
            snd_pcm_close(pcm);                                                \
            return err;                                                        \
        }                                                                      \
    } while (0)
    CHECK(snd_pcm_hw_params_any(pcm, hw));
    CHECK(snd_pcm_hw_params_set_rate_resample(pcm, hw, 0)); /* no software resampling */
    CHECK(snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED));
    CHECK(snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_S16_LE));
    CHECK(snd_pcm_hw_params_set_channels(pcm, hw, 1));
    CHECK(snd_pcm_hw_params_set_rate(pcm, hw, rate, 0)); /* exact, or refuse */
    CHECK(snd_pcm_hw_params_set_period_size_near(pcm, hw, &period, &dir));
    CHECK(snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &buffer));
    CHECK(snd_pcm_hw_params(pcm, hw));
    snd_pcm_hw_params_get_rate(hw, &g_alsa.rate, &dir);
    snd_pcm_hw_params_get_channels(hw, &g_alsa.channels);
    snd_pcm_hw_params_get_period_size(hw, &g_alsa.period, &dir);
    snd_pcm_hw_params_get_buffer_size(hw, &g_alsa.buffer);
    snd_pcm_hw_params_get_periods(hw, &g_alsa.periods, &dir);
    snprintf(g_alsa.format, sizeof(g_alsa.format), "%s", snd_pcm_format_name(SND_PCM_FORMAT_S16_LE));
    snprintf(g_alsa.access, sizeof(g_alsa.access), "%s", snd_pcm_access_name(SND_PCM_ACCESS_RW_INTERLEAVED));
    if (g_alsa.rate != RATE || g_alsa.channels != 1) {
        fprintf(stderr, "negotiated %u Hz x %u, need %u x 1\n", g_alsa.rate, g_alsa.channels, RATE);
        snd_pcm_close(pcm);
        return -EINVAL;
    }
    CHECK(snd_pcm_sw_params_current(pcm, sw));
    CHECK(snd_pcm_sw_params_get_boundary(sw, &g_alsa.boundary));
    CHECK(snd_pcm_sw_params_set_avail_min(pcm, sw, FRAME));
    CHECK(snd_pcm_sw_params_set_start_threshold(pcm, sw, 1));
    /* never stop on overrun: the hardware pointer keeps counting, so loss is measured from it */
    CHECK(snd_pcm_sw_params_set_stop_threshold(pcm, sw, g_alsa.boundary));
    CHECK(snd_pcm_sw_params_set_tstamp_mode(pcm, sw, SND_PCM_TSTAMP_ENABLE));
    CHECK(snd_pcm_sw_params_set_tstamp_type(pcm, sw, SND_PCM_TSTAMP_TYPE_MONOTONIC));
    CHECK(snd_pcm_sw_params(pcm, sw));
    snd_pcm_sw_params_get_avail_min(sw, &g_alsa.avail_min);
    snd_pcm_sw_params_get_start_threshold(sw, &g_alsa.start_threshold);
    snd_pcm_sw_params_get_stop_threshold(sw, &g_alsa.stop_threshold);
    snprintf(g_alsa.tstamp_type, sizeof(g_alsa.tstamp_type), "MONOTONIC");
#undef CHECK
    *out = pcm;
    return 0;
}

static void *alsa_adapter(void *arg)
{
    snd_pcm_t *pcm = arg;
    snd_pcm_status_t *st;
    snd_pcm_status_alloca(&st);
    int16_t buf[FRAME];
    uint64_t limit = opt.seconds > 0 ? (uint64_t)(opt.seconds * RATE / FRAME) : UINT64_MAX;
    int err = snd_pcm_start(pcm);
    if (err < 0) {
        fail_adapter("snd_pcm_start", err);
        return NULL;
    }
    uint64_t gap = 0;
    for (uint64_t k = 0; k < limit && !g_stop; k++) {
        snd_pcm_sframes_t avail = snd_pcm_avail(pcm); /* syncs the hardware pointer */
        if (avail < 0) {
            fail_adapter("snd_pcm_avail", (int)avail);
            break;
        }
        if ((snd_pcm_uframes_t)avail > g_alsa.buffer) {
            /* overrun: the oldest samples were overwritten; skip past them plus
             * one period of margin, and count them from the pointer (E-03) */
            snd_pcm_uframes_t lost = (snd_pcm_uframes_t)avail - g_alsa.buffer + g_alsa.period;
            snd_pcm_sframes_t fwd = snd_pcm_forward(pcm, lost);
            if (fwd < 0) {
                fail_adapter("snd_pcm_forward", (int)fwd);
                break;
            }
            gap += (uint64_t)fwd;
            g_n.gap_samples += (uint64_t)fwd;
            g_n.overrun_recoveries++;
        }
        uint32_t got = 0;
        while (got < FRAME) {
            snd_pcm_sframes_t r = snd_pcm_readi(pcm, buf + got, FRAME - got);
            if (r == -EINTR) {
                if (g_stop) /* a requested stop interrupted the read: not a fault */
                    goto out;
                continue;
            }
            if (r < 0) {
                fail_adapter("snd_pcm_readi", (int)r);
                goto out;
            }
            if ((uint32_t)r < FRAME - got)
                g_n.short_reads++;
            got += (uint32_t)r;
        }
        int64_t t_acq = mono_ns();
        uint32_t backlog = 0;
        int64_t t_hw = 0;
        if ((err = snd_pcm_status(pcm, st)) == 0) {
            snd_htimestamp_t ts;
            snd_pcm_status_get_htstamp(st, &ts);
            t_hw = (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
            backlog = (uint32_t)snd_pcm_status_get_avail(st);
        } else {
            g_n.status_failures++;
        }
        uint64_t end = g_clock_end + gap + FRAME;
        push_block(buf, gap, t_acq, t_hw, end + backlog, backlog);
        gap = 0;
        if (k + 1 == limit)
            stop_reason("duration");
    }
out:
    snd_pcm_drop(pcm);
    return NULL;
}

/* Minimal RIFF reader: PCM, 1 channel, 16 bits, 16 kHz, or refuse. */
static int16_t *wav_load(const char *path, uint64_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return NULL;
    }
    unsigned char h[12];
    int16_t *pcm = NULL;
    int fmt_ok = 0;
    if (fread(h, 1, 12, f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4))
        goto bad;
    for (;;) {
        unsigned char c[8];
        if (fread(c, 1, 8, f) != 8)
            goto bad;
        uint32_t size = c[4] | c[5] << 8 | c[6] << 16 | (uint32_t)c[7] << 24;
        if (!memcmp(c, "fmt ", 4)) {
            unsigned char b[16];
            if (size < 16 || fread(b, 1, 16, f) != 16)
                goto bad;
            unsigned tag = b[0] | b[1] << 8, ch = b[2] | b[3] << 8, bits = b[14] | b[15] << 8;
            unsigned rate = b[4] | b[5] << 8 | b[6] << 16 | (unsigned)b[7] << 24;
            fmt_ok = tag == 1 && ch == 1 && bits == 16 && rate == RATE;
            if (fseek(f, (long)(size - 16 + (size & 1)), SEEK_CUR))
                goto bad;
        } else if (!memcmp(c, "data", 4)) {
            if (!fmt_ok)
                goto bad;
            *n = size / 2;
            pcm = malloc(size ? size : 1);
            if (!pcm || fread(pcm, 2, *n, f) != *n) /* little-endian host (aarch64) */
                goto bad;
            fclose(f);
            return pcm;
        } else if (fseek(f, (long)(size + (size & 1)), SEEK_CUR)) {
            goto bad;
        }
    }
bad:
    fprintf(stderr, "%s: not a 16 kHz mono 16-bit PCM WAV\n", path);
    free(pcm);
    fclose(f);
    return NULL;
}

typedef struct {
    int16_t *pcm;
    uint64_t n;
} wav_src;

static void *wav_adapter(void *arg)
{
    wav_src *w = arg;
    uint64_t blocks = w->n / FRAME; /* a trailing partial block is not released */
    if (opt.seconds > 0 && (uint64_t)(opt.seconds * RATE / FRAME) < blocks)
        blocks = (uint64_t)(opt.seconds * RATE / FRAME);
    int64_t t0 = mono_ns();
    for (uint64_t k = 0; k < blocks && !g_stop; k++) {
        int64_t due = t0 + (int64_t)((k + 1) * FRAME) * 1000000000 / RATE;
        struct timespec ts = { due / 1000000000, due % 1000000000 };
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR && !g_stop)
            ;
        if (g_stop) /* a requested stop cut the sleep short: never release a block early */
            break;
        int64_t t_acq = mono_ns();
        push_block(w->pcm + k * FRAME, 0, t_acq, due, 0, 0);
    }
    if (!g_stop)
        stop_reason(blocks == w->n / FRAME ? "end of file" : "duration");
    return NULL;
}

static int write_all(const void *p, size_t n)
{
    const char *c = p;
    while (n) {
        ssize_t w = write(STDOUT_FILENO, c, n);
        if (w < 0 && errno == EINTR)
            continue;
        if (w <= 0)
            return -1;
        c += w;
        n -= (size_t)w;
    }
    return 0;
}

/* Finds the anchor of the block that completed the frame [first, first + FRAME). */
static int find_anchor(uint64_t *cursor, uint64_t first, anchor *a, uint64_t *latest_end)
{
    int found = 0;
    pthread_mutex_lock(&g_lock);
    if (*cursor + ANCHORS < g_blocks)
        *cursor = g_blocks - ANCHORS;
    for (; *cursor < g_blocks; (*cursor)++) {
        anchor *x = &g_anchor[*cursor % ANCHORS];
        if (x->end == first + FRAME) {
            *a = *x;
            found = 1;
            (*cursor)++;
            break;
        }
        if (x->end > first + FRAME)
            break;
    }
    *latest_end = g_clock_end;
    pthread_mutex_unlock(&g_lock);
    return found;
}

static void drain_events(void)
{
    ea_event ev[16];
    size_t k;
    while ((k = ea_poll_events(g_s, ev, 16)) > 0) {
        for (size_t i = 0; i < k; i++) {
            rec r = { 0 };
            r.type = REC_EVENT;
            r.flags = (uint32_t)ev[i].kind;
            r.index = ev[i].at_sample;
            r.value = ev[i].kind == EA_EVENT_QUEUE_OVERFLOW ? ev[i].detail.queue_overflow.frames_dropped
                      : ev[i].kind == EA_EVENT_DISCONTINUITY ? ev[i].detail.discontinuity.gap_samples
                                                             : ev[i].detail.adapter_fault.code;
            r.depth = ev[i].events_dropped;
            g_n.events++;
            if ((unsigned)ev[i].kind < 4)
                g_n.events_by_kind[ev[i].kind]++;
            g_n.events_dropped += ev[i].events_dropped;
            if (!g_output_closed && write_all(&r, sizeof(r))) {
                g_n.write_failures++;
                g_output_closed = 1;
            }
        }
    }
}

/* Drains the queue on every wake; runs until edge-audio reports end_of_stream,
 * which comes only after ea_stop(), so an overflow episode closed by the stop
 * (K-04) still reaches the pipe. If the reader goes away, frames are still
 * popped and counted, but no longer written. */
static void *consumer(void *arg)
{
    (void)arg;
    uint64_t cursor = 0;
    ea_pop_kind kind = EA_POP_EMPTY;
    while (kind != EA_POP_END_OF_STREAM) {
        sem_wait(&g_ready);
        ea_frame f;
        while (ea_pop(g_s, &f, &kind) == EA_OK && kind == EA_POP_FRAME) {
            int64_t t_pop = mono_ns();
            anchor a = { 0 };
            uint64_t latest = 0;
            rec r = { 0 };
            r.type = REC_FRAME;
            r.flags = (f.discontinuity ? FLAG_DISCONTINUITY : 0) | (f.clipped ? FLAG_CLIPPED : 0) |
                      (f.silent ? FLAG_SILENT : 0);
            if (!find_anchor(&cursor, f.first_sample_index, &a, &latest)) {
                r.flags |= FLAG_NO_ANCHOR;
                g_n.no_anchor++;
            }
            r.index = f.first_sample_index;
            r.value = a.hw_pos;
            r.t_acquire_ns = a.t_acquire;
            r.t_hw_ns = a.t_hw;
            r.t_pop_ns = t_pop;
            r.backlog = a.backlog;
            r.depth = (uint32_t)((latest - (f.first_sample_index + FRAME)) / FRAME);
            if (r.depth > g_n.max_depth)
                g_n.max_depth = r.depth;
            g_n.frames_popped++;
            if (!g_output_closed &&
                (write_all(&r, sizeof(r)) || write_all(f.samples, FRAME * sizeof(int16_t)))) {
                g_n.write_failures++;
                g_output_closed = 1;
                stop_reason("output closed");
                g_stop = 1;
            }
            drain_events();
        }
        drain_events();
    }
    return NULL;
}

static void write_meta(const char *path, int64_t mono0, int64_t real0, int64_t mono1, int64_t real1,
                       const ea_stream_config *cfg, uint32_t stream_id, uint64_t wav_samples)
{
    FILE *m = fopen(path, "w");
    if (!m) {
        perror(path);
        return;
    }
    cpu_set_t set;
    char cpus[64] = "";
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
        for (int c = 0; c < 64 && strlen(cpus) < sizeof(cpus) - 4; c++)
            if (CPU_ISSET(c, &set))
                snprintf(cpus + strlen(cpus), sizeof(cpus) - strlen(cpus), "%s%d", *cpus ? "," : "", c);
    int alsa = !strcmp(opt.source, "alsa");
    fprintf(m, "{\n  \"tool\": \"ea_capture\",\n  \"edge_audio_version\": \"%s\",\n"
               "  \"edge_audio_commit\": \"%s\",\n  \"alsa_lib_version\": \"%s\",\n",
            ea_version(), EA_SUBMODULE_COMMIT, snd_asoundlib_version());
    fprintf(m, "  \"source\": \"%s\",\n  \"device\": %s%s%s,\n  \"wav\": %s%s%s,\n  \"wav_samples\": %llu,\n",
            opt.source, alsa ? "\"" : "", alsa ? opt.device : "null", alsa ? "\"" : "",
            alsa ? "" : "\"", alsa ? "null" : opt.wav, alsa ? "" : "\"", (unsigned long long)wav_samples);
    fprintf(m, "  \"seconds_requested\": %.3f,\n  \"stop_reason\": \"%s\",\n", opt.seconds, g_stop_reason);
    fprintf(m, "  \"stream\": {\"stream_id\": %u, \"sample_rate_hz\": %u, \"channels\": %u, "
               "\"format\": \"PCM_S16LE\", \"frame_samples\": %u, \"queue_capacity_frames\": %u, "
               "\"history_capacity\": %u, \"adapter\": \"%s\"},\n",
            stream_id, cfg->sample_rate_hz, cfg->channels, FRAME, cfg->queue_capacity, cfg->history_capacity,
            adapter_desc.name);
    if (alsa)
        fprintf(m, "  \"alsa\": {\"rate\": %u, \"channels\": %u, \"format\": \"%s\", \"access\": \"%s\", "
                   "\"period_size\": %lu, \"periods\": %u, \"buffer_size\": %lu, \"avail_min\": %lu, "
                   "\"start_threshold\": %lu, \"stop_threshold\": %lu, \"boundary\": %lu, "
                   "\"read_block\": %u, \"tstamp_mode\": \"ENABLE\", \"tstamp_type\": \"%s\", "
                   "\"rate_resample\": false},\n",
                g_alsa.rate, g_alsa.channels, g_alsa.format, g_alsa.access, g_alsa.period, g_alsa.periods,
                g_alsa.buffer, g_alsa.avail_min, g_alsa.start_threshold, g_alsa.stop_threshold,
                g_alsa.boundary, FRAME, g_alsa.tstamp_type);
    else
        fprintf(m, "  \"alsa\": null,\n");
    fprintf(m, "  \"counters\": {\"blocks_pushed\": %llu, \"capture_clock_end\": %llu, "
               "\"adapter_gap_samples\": %llu, \"overrun_recoveries\": %llu, \"short_reads\": %llu, "
               "\"status_failures\": %llu, "
               "\"push_failures\": %llu, \"frames_popped\": %llu, \"events\": %llu, "
               "\"queue_overflow_events\": %llu, \"discontinuity_events\": %llu, \"adapter_fault_events\": %llu, "
               "\"events_dropped\": %llu, \"write_failures\": %llu, \"frames_without_anchor\": %llu, "
               "\"max_backlog_samples\": %llu, \"max_queue_depth_frames\": %llu},\n",
            (unsigned long long)g_blocks, (unsigned long long)g_clock_end,
            (unsigned long long)g_n.gap_samples, (unsigned long long)g_n.overrun_recoveries,
            (unsigned long long)g_n.short_reads, (unsigned long long)g_n.status_failures,
            (unsigned long long)g_n.push_failures,
            (unsigned long long)g_n.frames_popped, (unsigned long long)g_n.events,
            (unsigned long long)g_n.events_by_kind[EA_EVENT_QUEUE_OVERFLOW],
            (unsigned long long)g_n.events_by_kind[EA_EVENT_DISCONTINUITY],
            (unsigned long long)g_n.events_by_kind[EA_EVENT_ADAPTER_FAULT],
            (unsigned long long)g_n.events_dropped, (unsigned long long)g_n.write_failures,
            (unsigned long long)g_n.no_anchor, (unsigned long long)g_n.max_backlog,
            (unsigned long long)g_n.max_depth);
    fprintf(m, "  \"adapter_fault\": %s%s%s,\n", g_n.adapter_fault ? "\"" : "",
            g_n.adapter_fault ? g_n.fault : "null", g_n.adapter_fault ? "\"" : "");
    fprintf(m, "  \"cpus_allowed\": \"%s\",\n  \"sched_policy\": %d,\n", cpus, sched_getscheduler(0));
    fprintf(m, "  \"clock_monotonic_ns\": [%lld, %lld],\n  \"clock_realtime_ns\": [%lld, %lld]\n}\n",
            (long long)mono0, (long long)mono1, (long long)real0, (long long)real1);
    fclose(m);
}

static void usage(void)
{
    fprintf(stderr, "usage: ea_capture --source alsa|wav [--device PCM] [--wav file] [--seconds S]\n"
                    "                  [--queue FRAMES] [--period FRAMES] [--buffer FRAMES] --meta out.json\n");
    exit(2);
}

int main(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v)
            usage();
        if (!strcmp(a, "--source"))
            opt.source = v;
        else if (!strcmp(a, "--device"))
            opt.device = v;
        else if (!strcmp(a, "--wav"))
            opt.wav = v;
        else if (!strcmp(a, "--seconds"))
            opt.seconds = atof(v);
        else if (!strcmp(a, "--queue"))
            opt.queue_capacity = (uint32_t)atol(v);
        else if (!strcmp(a, "--period"))
            opt.period = (uint32_t)atol(v);
        else if (!strcmp(a, "--buffer"))
            opt.buffer = (uint32_t)atol(v);
        else if (!strcmp(a, "--meta"))
            opt.meta = v;
        else
            usage();
        i++;
    }
    int alsa = !strcmp(opt.source, "alsa");
    if (!opt.meta || (!alsa && strcmp(opt.source, "wav")) || (!alsa && !opt.wav))
        usage();
    if (!alsa)
        adapter_desc.name = "paced-wav";
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa = { 0 };
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    snd_pcm_t *pcm = NULL;
    wav_src w = { 0 };
    if (alsa ? alsa_setup(&pcm) != 0 : (w.pcm = wav_load(opt.wav, &w.n)) == NULL)
        return 1;
    ea_stream_config cfg = { RATE, 1, opt.queue_capacity, 0 };
    if (ea_open(&cfg, &adapter_desc, &g_s) != EA_OK || ea_start(g_s) != EA_OK) {
        fprintf(stderr, "edge-audio refused the stream configuration\n");
        return 1;
    }
    ea_stream_info info;
    ea_stream_info_get(g_s, &info);
    sem_init(&g_ready, 0, 0);
    int64_t mono0 = mono_ns(), real0 = real_ns();
    pthread_t ta, tc;
    pthread_create(&tc, NULL, consumer, NULL);
    pthread_create(&ta, NULL, alsa ? alsa_adapter : wav_adapter, alsa ? (void *)pcm : (void *)&w);
    pthread_join(ta, NULL);
    stop_reason("signal");
    ea_stop(g_s); /* closes any open overflow episode (K-04); queued frames stay drainable;
                     a FAULTED stream refuses stop and drains the same way (E-06) */
    sem_post(&g_ready);
    pthread_join(tc, NULL);
    int64_t mono1 = mono_ns(), real1 = real_ns();
    write_meta(opt.meta, mono0, real0, mono1, real1, &cfg, info.stream_id, w.n);
    ea_close(g_s);
    if (pcm)
        snd_pcm_close(pcm);
    free(w.pcm);
    return g_n.adapter_fault || g_n.write_failures ? 1 : 0;
}

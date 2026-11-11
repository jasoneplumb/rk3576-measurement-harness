/*
 * rknn_phase_probe: per-call phase split of one RKNN inference call (issue #104).
 * Board-only, plain C (the board has gcc and /usr/include/rknn_api.h, no C++).
 * Built natively on the board by scripts/build_rknn_phase_probe.sh.
 *
 * Per measured call, on CLOCK_MONOTONIC_RAW (host clock, ns):
 *   normal I/O   t_set = rknn_inputs_set (float32 in the model's input layout,
 *                        pass_through 0: the runtime converts the dtype)
 *                t_run = rknn_run wall
 *                t_get = rknn_outputs_get (want_float, preallocated buffer)
 *   zero-copy    t_set = memcpy of the pre-converted native-layout input into the
 *                        rknn_create_mem buffer + rknn_mem_sync(TO_DEVICE)
 *                        (t_copy = the memcpy alone)
 *                t_run = rknn_run wall
 *                t_get = rknn_mem_sync(FROM_DEVICE) on the native-layout output
 * and, outside the timed phases, run_duration from rknn_query(RKNN_QUERY_PERF_RUN)
 * when the context was created with RKNN_FLAG_COLLECT_PERF_MASK (--perf on).
 * The flag perturbs the run (rknn_run +18-31 % in the #105 board smoke), so the
 * default is --perf off and timing invocations never collect perf data.
 *
 * run_duration is DRIVER-REPORTED (us). It is never measured accelerator time and
 * is labelled as such in every artifact. The wall phases are host-clock times.
 *
 * Outside the timed phases each call also records the CPU it ran on, that CPU's
 * cpufreq, and the NPU and DDR devfreq cur_freq, just before and just after the
 * call; and checks the output against the stored reference (element count,
 * finiteness, |a - r| <= atol + rtol*|r| everywhere, as benchmark.evaluate()).
 * A zero-copy output is converted from its native layout to float32 for the
 * check, untimed.
 *
 * Normal-I/O input layout: librknnrt 2.3.2 on the RK3576 does NOT accept a float32
 * NCHW buffer for a model whose input attribute is NHWC. rknn_inputs_set logs
 * "Meet unsupported src layout for normalize: NCHW, only support NHWC src layout!"
 * and "normalize error(-1)" yet returns RKNN_SUCC, and the model runs on a stale
 * input buffer (issue #104 smoke: every normal-mode output wrong). So the probe
 * transposes the logical NCHW input to NHWC once, before any call (the producer's
 * job, as the zero-copy input is pre-converted), and passes fmt = NHWC. This is
 * what RKNNLite.inference(data_format='nchw') does on the host before it calls the
 * runtime. A model whose input attribute is not NHWC gets the buffer as stored.
 * Every output is still checked against the reference: the runtime's return code
 * alone does not show that the input was consumed.
 *
 * Protocol: --warmup calls before each run (discarded), --iterations measured
 * calls per run, --repeats runs; one process, one context. Rows are buffered
 * and written after the last run, so no file I/O sits between measured calls.
 *
 * Output: --out FILE (JSONL, one row per measured call) and --meta FILE (JSON:
 * runtime/driver versions, tensor attributes, flags, affinity, clock, coverage).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <math.h>
#include <sched.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include <rknn_api.h>

#define PROBE_SCHEMA "rknn-phase-probe-0.2"
#define RUN_DURATION_LABEL "driver-reported (rknn_query RKNN_QUERY_PERF_RUN run_duration, us); not measured accelerator time"
#define MAX_CPUS 64

__attribute__((noreturn, format(printf, 1, 2))) static void die(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "FAIL: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

static int64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

/* ---- .npy (little-endian float32 or float64, C order) ------------------------ */

typedef struct {
    float *data;
    size_t n;
    int ndim;
    long shape[8];
} npy_t;

static void load_npy(const char *path, npy_t *out)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open %s (errno %d)", path, errno);
    unsigned char magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "\x93NUMPY", 6) != 0) die("%s is not a .npy file", path);
    uint32_t hlen = 0;
    if (magic[6] == 1) {
        unsigned char b[2];
        if (fread(b, 1, 2, f) != 2) die("%s: short header", path);
        hlen = b[0] | (b[1] << 8);
    } else {
        unsigned char b[4];
        if (fread(b, 1, 4, f) != 4) die("%s: short header", path);
        hlen = b[0] | (b[1] << 8) | (b[2] << 16) | ((uint32_t)b[3] << 24);
    }
    char *h = calloc(hlen + 1, 1);
    if (!h || fread(h, 1, hlen, f) != hlen) die("%s: short header", path);
    int f8 = strstr(h, "'<f8'") != NULL;
    if (!f8 && !strstr(h, "'<f4'")) die("%s: dtype must be <f4 or <f8", path);
    if (strstr(h, "'fortran_order': True")) die("%s: fortran_order arrays are not supported", path);
    char *s = strstr(h, "'shape': (");
    if (!s) die("%s: no shape in header", path);
    s += strlen("'shape': (");
    out->ndim = 0;
    out->n = 1;
    while (*s && *s != ')') {
        char *end;
        long v = strtol(s, &end, 10);
        if (end == s) { s++; continue; }
        if (out->ndim == 8) die("%s: more than 8 dims", path);
        out->shape[out->ndim++] = v;
        out->n *= (size_t)v;
        s = end;
    }
    free(h);
    size_t esz = f8 ? 8 : 4;
    void *raw = malloc(out->n * esz);
    out->data = malloc(out->n * sizeof(float));
    if (!raw || !out->data || fread(raw, esz, out->n, f) != out->n) die("%s: short data", path);
    for (size_t i = 0; i < out->n; i++)
        out->data[i] = f8 ? (float)((double *)raw)[i] : ((float *)raw)[i];
    free(raw);
    fclose(f);
}

/* ---- native layout <-> logical float32 NCHW ---------------------------------- */

typedef struct {
    int is4d;
    long N, C, H, W;
    size_t n;
} logical_t;

/* The logical tensor as NCHW: 4-D as stored; 2-D [N, C] (class scores, logits) as
 * [N, C, 1, 1], since the runtime may hold it natively as NC1HWC2 with padded C. */
static logical_t logical_of(const npy_t *a)
{
    logical_t L = {0};
    L.n = a->n;
    if (a->ndim == 4) {
        L.is4d = 1;
        L.N = a->shape[0]; L.C = a->shape[1]; L.H = a->shape[2]; L.W = a->shape[3];
    } else if (a->ndim == 2) {
        L.is4d = 1;
        L.N = a->shape[0]; L.C = a->shape[1]; L.H = 1; L.W = 1;
    }
    return L;
}

static size_t elem_size(rknn_tensor_type t)
{
    switch (t) {
    case RKNN_TENSOR_FLOAT32: return 4;
    case RKNN_TENSOR_FLOAT16: return 2;
    case RKNN_TENSOR_INT8: case RKNN_TENSOR_UINT8: return 1;
    default: return 0;
    }
}

/* A native tensor laid out exactly as the logical one, element for element: no
 * logical 4-D shape, an UNDEFINED native format, or fewer than 4 native dims. */
static int is_flat(const rknn_tensor_attr *a, const logical_t *L)
{
    return !L->is4d || a->fmt == RKNN_TENSOR_UNDEFINED || a->n_dims < 4;
}

/* Element index of logical (n, c, h, w) inside a native-layout buffer, or of flat
 * index i for non-4D tensors (layout UNDEFINED or identical to the logical one). */
static size_t native_index(const rknn_tensor_attr *a, const logical_t *L, size_t i)
{
    if (is_flat(a, L)) return i;
    long w = i % L->W, h = (i / L->W) % L->H, c = (i / (L->W * L->H)) % L->C, n = i / (L->W * L->H * L->C);
    if (a->fmt == RKNN_TENSOR_NHWC) {
        long Ws = a->w_stride ? (long)a->w_stride : (long)a->dims[2], Cn = a->dims[3];
        return (size_t)(((n * L->H + h) * Ws + w) * Cn + c);
    }
    if (a->fmt == RKNN_TENSOR_NC1HWC2) {
        long C1 = a->dims[1], Ws = a->w_stride ? (long)a->w_stride : (long)a->dims[3], C2 = a->dims[4];
        return (size_t)((((n * C1 + c / C2) * L->H + h) * Ws + w) * C2 + c % C2);
    }
    long Ws = a->w_stride ? (long)a->w_stride : L->W;      /* NCHW */
    return (size_t)(((n * L->C + c) * L->H + h) * Ws + w);
}

static const char *layout_problem(const rknn_tensor_attr *a, const logical_t *L)
{
    if (!elem_size(a->type)) return "native dtype not supported by this probe";
    if (is_flat(a, L))
        return a->n_elems == L->n ? NULL : "native element count differs from the logical tensor";
    if (a->fmt == RKNN_TENSOR_NHWC)
        return (a->n_dims == 4 && a->dims[0] == L->N && a->dims[1] == L->H && a->dims[2] == L->W && a->dims[3] >= L->C)
               ? NULL : "native NHWC dims do not cover the logical NCHW tensor";
    if (a->fmt == RKNN_TENSOR_NC1HWC2)
        return (a->n_dims == 5 && a->dims[0] == L->N && a->dims[2] == L->H && a->dims[3] == L->W
                && (long)(a->dims[1] * a->dims[4]) >= L->C) ? NULL : "native NC1HWC2 dims do not cover the logical tensor";
    if (a->fmt == RKNN_TENSOR_NCHW)
        return (a->n_dims == 4 && a->dims[1] == L->C && a->dims[2] == L->H && a->dims[3] == L->W)
               ? NULL : "native NCHW dims differ from the logical tensor";
    return "native format not supported by this probe";
}

static size_t native_bytes(const rknn_tensor_attr *a)
{
    return a->size_with_stride > a->size ? a->size_with_stride : a->size;
}

static void to_native(const rknn_tensor_attr *a, const logical_t *L, const float *x, void *buf)
{
    memset(buf, 0, native_bytes(a));
    for (size_t i = 0; i < L->n; i++) {
        size_t j = native_index(a, L, i);
        float v = x[i];
        switch (a->type) {
        case RKNN_TENSOR_FLOAT32: ((float *)buf)[j] = v; break;
        case RKNN_TENSOR_FLOAT16: ((__fp16 *)buf)[j] = (__fp16)v; break;
        case RKNN_TENSOR_INT8: {
            long q = lroundf(v / a->scale) + a->zp;
            ((int8_t *)buf)[j] = (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
            break;
        }
        case RKNN_TENSOR_UINT8: {
            long q = lroundf(v / a->scale) + a->zp;
            ((uint8_t *)buf)[j] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
            break;
        }
        default: break;
        }
    }
}

static void from_native(const rknn_tensor_attr *a, const logical_t *L, const void *buf, float *y)
{
    for (size_t i = 0; i < L->n; i++) {
        size_t j = native_index(a, L, i);
        switch (a->type) {
        case RKNN_TENSOR_FLOAT32: y[i] = ((const float *)buf)[j]; break;
        case RKNN_TENSOR_FLOAT16: y[i] = (float)((const __fp16 *)buf)[j]; break;
        case RKNN_TENSOR_INT8: y[i] = (float)(((const int8_t *)buf)[j] - a->zp) * a->scale; break;
        case RKNN_TENSOR_UINT8: y[i] = (float)(((const uint8_t *)buf)[j] - a->zp) * a->scale; break;
        default: y[i] = NAN; break;
        }
    }
}

/* ---- sysfs reads (outside timed phases) -------------------------------------- */

static int open_ro(const char *path) { return open(path, O_RDONLY | O_CLOEXEC); }

static long read_long_fd(int fd)
{
    if (fd < 0) return -1;
    char b[32];
    ssize_t k = pread(fd, b, sizeof b - 1, 0);
    if (k <= 0) return -1;
    b[k] = 0;
    return strtol(b, NULL, 10);
}

typedef struct {
    int npu_fd, ddr_fd, cpu_fd[MAX_CPUS];
} sensors_t;

static void sensors_open(sensors_t *s, const char *npu, const char *ddr)
{
    char p[256];
    snprintf(p, sizeof p, "%s/cur_freq", npu);
    s->npu_fd = open_ro(p);
    snprintf(p, sizeof p, "%s/cur_freq", ddr);
    s->ddr_fd = open_ro(p);
    for (int c = 0; c < MAX_CPUS; c++) {
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", c);
        s->cpu_fd[c] = open_ro(p);
    }
}

typedef struct {
    int cpu;
    long cpu_khz, npu_hz, ddr_hz;
} place_t;

static place_t place_now(const sensors_t *s)
{
    place_t p;
    p.cpu = sched_getcpu();
    p.cpu_khz = (p.cpu >= 0 && p.cpu < MAX_CPUS) ? read_long_fd(s->cpu_fd[p.cpu]) : -1;
    p.npu_hz = read_long_fd(s->npu_fd);
    p.ddr_hz = read_long_fd(s->ddr_fd);
    return p;
}

/* ---- JSON helpers -------------------------------------------------------------- */

static void json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') fprintf(f, "\\%c", c);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

static void json_num_or_null(FILE *f, long v) { if (v < 0) fputs("null", f); else fprintf(f, "%ld", v); }

static const char *fmt_name(rknn_tensor_format f)
{
    switch (f) {
    case RKNN_TENSOR_NCHW: return "NCHW";
    case RKNN_TENSOR_NHWC: return "NHWC";
    case RKNN_TENSOR_NC1HWC2: return "NC1HWC2";
    case RKNN_TENSOR_UNDEFINED: return "UNDEFINED";
    default: return "OTHER";
    }
}

static const char *type_name(rknn_tensor_type t)
{
    switch (t) {
    case RKNN_TENSOR_FLOAT32: return "FP32";
    case RKNN_TENSOR_FLOAT16: return "FP16";
    case RKNN_TENSOR_INT8: return "INT8";
    case RKNN_TENSOR_UINT8: return "UINT8";
    default: return "OTHER";
    }
}

static void json_attr(FILE *f, const rknn_tensor_attr *a)
{
    fprintf(f, "{\"index\": %u, \"name\": ", a->index);
    json_str(f, a->name);
    fputs(", \"dims\": [", f);
    for (uint32_t d = 0; d < a->n_dims; d++) fprintf(f, "%s%u", d ? ", " : "", a->dims[d]);
    fprintf(f, "], \"n_elems\": %u, \"size\": %u, \"size_with_stride\": %u, \"w_stride\": %u, "
               "\"fmt\": \"%s\", \"type\": \"%s\", \"qnt_type\": %d, \"zp\": %d, \"scale\": %.9g}",
            a->n_elems, a->size, a->size_with_stride, a->w_stride, fmt_name(a->fmt), type_name(a->type),
            (int)a->qnt_type, a->zp, a->scale);
}

/* ---- output check (benchmark.evaluate semantics) ------------------------------ */

typedef struct {
    int correct, finite, shape_ok, argmax;
    double max_abs_error;
} check_t;

static check_t check(const float *y, size_t n, const npy_t *ref, double atol, double rtol, int top1_only)
{
    check_t c = {0, 1, n == ref->n, -1, NAN};
    size_t best = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(y[i])) c.finite = 0;
        if (y[i] > y[best]) best = i;
    }
    c.argmax = n ? (int)best : -1;
    if (!c.shape_ok) return c;
    int close = 1;
    double worst = 0;
    size_t rbest = 0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)y[i] - (double)ref->data[i]);
        if (d > worst || isnan(d)) worst = d;
        if (!(d <= atol + rtol * fabs((double)ref->data[i]))) close = 0;
        if (ref->data[i] > ref->data[rbest]) rbest = i;
    }
    c.max_abs_error = worst;
    c.correct = c.finite && (top1_only ? best == rbest : close);
    return c;
}

/* ---- main ----------------------------------------------------------------------- */

typedef struct {
    int64_t t_start_ns, t_set_ns, t_copy_ns, t_run_ns, t_get_ns;
    long run_duration_us;
    place_t before, after;
    check_t chk;
} row_t;

__attribute__((noreturn)) static void usage(void)
{
    fprintf(stderr,
            "usage: rknn_phase_probe --model M.rknn --input X.npy --reference R.npy --atol A --rtol R\n"
            "         [--check tolerance|top1] [--io normal|zerocopy] [--perf off|on] [--warmup 30]\n"
            "         [--iterations 200] [--repeats 3] [--core-mask 0|1|0_1|auto]\n"
            "         [--npu-devfreq /sys/class/devfreq/27700000.npu] [--ddr-devfreq /sys/class/devfreq/dmc]\n"
            "         --out samples.jsonl --meta meta.json\n");
    exit(2);
}

int main(int argc, char **argv)
{
    const char *model = NULL, *input = NULL, *reference = NULL, *out_path = NULL, *meta_path = NULL;
    const char *io = "normal", *perf = "off", *core = "0", *check_mode = "tolerance";
    const char *npu_dev = "/sys/class/devfreq/27700000.npu", *ddr_dev = "/sys/class/devfreq/dmc";
    double atol = -1, rtol = -1;
    long warmup = 30, iterations = 200, repeats = 3;
    static struct option opts[] = {
        {"model", 1, 0, 'm'}, {"input", 1, 0, 'i'}, {"reference", 1, 0, 'r'}, {"atol", 1, 0, 'a'},
        {"rtol", 1, 0, 'R'}, {"io", 1, 0, 'o'}, {"perf", 1, 0, 'p'}, {"warmup", 1, 0, 'w'},
        {"iterations", 1, 0, 'n'}, {"repeats", 1, 0, 'k'}, {"core-mask", 1, 0, 'c'}, {"out", 1, 0, 'O'},
        {"meta", 1, 0, 'M'}, {"check", 1, 0, 'C'}, {"npu-devfreq", 1, 0, 'N'}, {"ddr-devfreq", 1, 0, 'D'},
        {0, 0, 0, 0}};
    int o;
    while ((o = getopt_long(argc, argv, "", opts, NULL)) != -1) {
        switch (o) {
        case 'm': model = optarg; break;
        case 'i': input = optarg; break;
        case 'r': reference = optarg; break;
        case 'a': atol = atof(optarg); break;
        case 'R': rtol = atof(optarg); break;
        case 'o': io = optarg; break;
        case 'p': perf = optarg; break;
        case 'w': warmup = strtol(optarg, NULL, 10); break;
        case 'n': iterations = strtol(optarg, NULL, 10); break;
        case 'k': repeats = strtol(optarg, NULL, 10); break;
        case 'c': core = optarg; break;
        case 'O': out_path = optarg; break;
        case 'M': meta_path = optarg; break;
        case 'C': check_mode = optarg; break;
        case 'N': npu_dev = optarg; break;
        case 'D': ddr_dev = optarg; break;
        default: usage();
        }
    }
    int zerocopy = !strcmp(io, "zerocopy"), perf_on = !strcmp(perf, "on"), top1_only = !strcmp(check_mode, "top1");
    if (!model || !input || !reference || !out_path || !meta_path || atol < 0 || rtol < 0) usage();
    if ((!zerocopy && strcmp(io, "normal")) || (!perf_on && strcmp(perf, "off"))
        || (!top1_only && strcmp(check_mode, "tolerance")) || warmup < 0 || iterations < 1 || repeats < 1)
        usage();
    rknn_core_mask mask = !strcmp(core, "0") ? RKNN_NPU_CORE_0 : !strcmp(core, "1") ? RKNN_NPU_CORE_1
                        : !strcmp(core, "0_1") ? RKNN_NPU_CORE_0_1 : !strcmp(core, "auto") ? RKNN_NPU_CORE_AUTO
                        : (usage(), RKNN_NPU_CORE_AUTO);

    npy_t x, ref;
    load_npy(input, &x);
    load_npy(reference, &ref);
    logical_t Lin = logical_of(&x), Lout = logical_of(&ref);

    uint32_t flags = perf_on ? RKNN_FLAG_COLLECT_PERF_MASK : 0;
    rknn_context ctx;
    int ret = rknn_init(&ctx, (void *)model, 0, flags, NULL);
    if (ret != RKNN_SUCC) die("rknn_init(%s) returned %d", model, ret);
    int core_ret = rknn_set_core_mask(ctx, mask);

    rknn_input_output_num io_num;
    if (rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof io_num) != RKNN_SUCC) die("rknn_query(RKNN_QUERY_IN_OUT_NUM) failed");
    if (io_num.n_input != 1 || io_num.n_output != 1)
        die("only single-input single-output models are supported (%s: %u in, %u out)", model, io_num.n_input, io_num.n_output);
    rknn_tensor_attr in_attr = {.index = 0}, out_attr = {.index = 0}, in_nat = {.index = 0}, out_nat = {.index = 0};
    rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof in_attr);
    rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof out_attr);
    int in_nat_ret = rknn_query(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &in_nat, sizeof in_nat);
    int out_nat_ret = rknn_query(ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &out_nat, sizeof out_nat);
    if (in_attr.n_elems != x.n) die("input %s has %zu elements, the model wants %u", input, x.n, in_attr.n_elems);
    if (out_attr.n_elems != ref.n)
        die("reference %s has %zu elements, the model gives %u", reference, ref.n, out_attr.n_elems);
    rknn_sdk_version ver;
    memset(&ver, 0, sizeof ver);
    rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof ver);
    rknn_mem_size msz;
    memset(&msz, 0, sizeof msz);
    int msz_ret = rknn_query(ctx, RKNN_QUERY_MEM_SIZE, &msz, sizeof msz);

    float *y = malloc(ref.n * sizeof(float));
    rknn_tensor_mem *in_mem = NULL, *out_mem = NULL;
    void *native_in = NULL;
    size_t native_in_bytes = 0;
    if (zerocopy) {
        const char *prob;
        if (in_nat_ret != RKNN_SUCC || out_nat_ret != RKNN_SUCC) die("native attribute query failed (%d / %d)", in_nat_ret, out_nat_ret);
        if ((prob = layout_problem(&in_nat, &Lin))) die("zero-copy input: %s", prob);
        if ((prob = layout_problem(&out_nat, &Lout))) die("zero-copy output: %s", prob);
        native_in_bytes = native_bytes(&in_nat);
        native_in = malloc(native_in_bytes);
        to_native(&in_nat, &Lin, x.data, native_in);           /* once, before any call: the producer's job */
        in_mem = rknn_create_mem(ctx, native_in_bytes);
        out_mem = rknn_create_mem(ctx, native_bytes(&out_nat));
        if (!in_mem || !out_mem) die("rknn_create_mem failed");
        in_nat.pass_through = 1;
        if ((ret = rknn_set_io_mem(ctx, in_mem, &in_nat)) != RKNN_SUCC) die("rknn_set_io_mem(input) returned %d", ret);
        if ((ret = rknn_set_io_mem(ctx, out_mem, &out_nat)) != RKNN_SUCC) die("rknn_set_io_mem(output) returned %d", ret);
    }

    /* Normal I/O: the float32 input in the model's input layout (see the header comment). */
    float *normal_in = x.data;
    rknn_tensor_format normal_fmt = RKNN_TENSOR_NCHW;
    if (!zerocopy && in_attr.fmt == RKNN_TENSOR_NHWC && Lin.is4d) {
        rknn_tensor_attr host = in_attr;               /* the same NHWC layout, unpadded float32 */
        host.type = RKNN_TENSOR_FLOAT32;
        host.w_stride = 0;
        host.size = host.size_with_stride = (uint32_t)(x.n * sizeof(float));
        const char *prob = layout_problem(&host, &Lin);
        if (prob) die("normal input: %s", prob);
        if (in_attr.dims[3] != Lin.C) die("normal input: NHWC attribute has C %u, the input has %ld", in_attr.dims[3], Lin.C);
        normal_in = malloc(x.n * sizeof(float));
        if (!normal_in) die("out of memory");
        to_native(&host, &Lin, x.data, normal_in);       /* once, before any call */
        normal_fmt = RKNN_TENSOR_NHWC;
    }

    sensors_t sens;
    sensors_open(&sens, npu_dev, ddr_dev);
    size_t nrows = (size_t)iterations * (size_t)repeats;
    row_t *rows = calloc(nrows, sizeof(row_t));
    if (!rows || !y) die("out of memory");
    rknn_input in = {.index = 0, .buf = normal_in, .size = (uint32_t)(x.n * sizeof(float)), .pass_through = 0,
                     .type = RKNN_TENSOR_FLOAT32, .fmt = normal_fmt};
    struct timespec res;
    clock_getres(CLOCK_MONOTONIC_RAW, &res);
    time_t utc_start = time(NULL);
    int nice_after_init = getpriority(PRIO_PROCESS, 0);

    for (long run = 0; run < repeats; run++) {
        for (long i = -warmup; i < iterations; i++) {
            row_t r;
            memset(&r, 0, sizeof r);
            r.before = place_now(&sens);                                 /* outside the timed phases */
            int64_t t0, tc, t1, t2, t3;
            int r1, r2, r3;
            rknn_output out = {.want_float = 1, .is_prealloc = 1, .index = 0, .buf = y,
                               .size = (uint32_t)(ref.n * sizeof(float))};
            if (!zerocopy) {
                t0 = now_ns();
                r1 = rknn_inputs_set(ctx, 1, &in);
                tc = t1 = now_ns();
                r2 = rknn_run(ctx, NULL);
                t2 = now_ns();
                r3 = rknn_outputs_get(ctx, 1, &out, NULL);
                t3 = now_ns();
            } else {
                t0 = now_ns();
                memcpy(in_mem->virt_addr, native_in, native_in_bytes);
                tc = now_ns();
                r1 = rknn_mem_sync(ctx, in_mem, RKNN_MEMORY_SYNC_TO_DEVICE);
                t1 = now_ns();
                r2 = rknn_run(ctx, NULL);
                t2 = now_ns();
                r3 = rknn_mem_sync(ctx, out_mem, RKNN_MEMORY_SYNC_FROM_DEVICE);
                t3 = now_ns();
            }
            /* ---- everything below is outside the timed phases ---- */
            if (r1 != RKNN_SUCC || r2 != RKNN_SUCC || r3 != RKNN_SUCC)
                die("call failed in run %ld iteration %ld: %d / %d / %d", run, i, r1, r2, r3);
            r.run_duration_us = -1;
            if (perf_on) {
                rknn_perf_run pr = {0};
                if (rknn_query(ctx, RKNN_QUERY_PERF_RUN, &pr, sizeof pr) == RKNN_SUCC) r.run_duration_us = (long)pr.run_duration;
            }
            if (!zerocopy) rknn_outputs_release(ctx, 1, &out);
            else from_native(&out_nat, &Lout, out_mem->virt_addr, y);
            r.after = place_now(&sens);
            if (i < 0) continue;                                         /* warm-up: discarded */
            r.t_start_ns = t0;
            r.t_set_ns = t1 - t0;
            r.t_copy_ns = zerocopy ? tc - t0 : -1;
            r.t_run_ns = t2 - t1;
            r.t_get_ns = t3 - t2;
            r.chk = check(y, ref.n, &ref, atol, rtol, top1_only);
            rows[run * iterations + i] = r;
        }
    }
    time_t utc_end = time(NULL);

    FILE *f = fopen(out_path, "w");
    if (!f) die("cannot write %s", out_path);
    int all_correct = 1;
    for (size_t k = 0; k < nrows; k++) {
        row_t *r = &rows[k];
        all_correct &= r->chk.correct;
        fprintf(f, "{\"run\": %ld, \"iteration\": %ld, \"io\": \"%s\", \"perf\": %s, \"t_start_ns\": %lld, "
                   "\"t_set_us\": %.3f, \"t_copy_us\": ",
                (long)(k / iterations), (long)(k % iterations), io, perf_on ? "true" : "false",
                (long long)r->t_start_ns, r->t_set_ns / 1000.0);
        if (r->t_copy_ns < 0) fputs("null", f); else fprintf(f, "%.3f", r->t_copy_ns / 1000.0);
        fprintf(f, ", \"t_run_us\": %.3f, \"t_get_us\": %.3f, \"run_duration_us\": ", r->t_run_ns / 1000.0,
                r->t_get_ns / 1000.0);
        json_num_or_null(f, r->run_duration_us);
        fprintf(f, ", \"cpu_before\": %d, \"cpu_after\": %d, \"cpu_khz_before\": ", r->before.cpu, r->after.cpu);
        json_num_or_null(f, r->before.cpu_khz);
        fputs(", \"cpu_khz_after\": ", f);
        json_num_or_null(f, r->after.cpu_khz);
        fputs(", \"npu_hz_before\": ", f);
        json_num_or_null(f, r->before.npu_hz);
        fputs(", \"npu_hz_after\": ", f);
        json_num_or_null(f, r->after.npu_hz);
        fputs(", \"ddr_hz_before\": ", f);
        json_num_or_null(f, r->before.ddr_hz);
        fputs(", \"ddr_hz_after\": ", f);
        json_num_or_null(f, r->after.ddr_hz);
        fprintf(f, ", \"correct\": %s, \"finite\": %s, \"shape_ok\": %s, \"argmax\": %d, \"max_abs_error\": ",
                r->chk.correct ? "true" : "false", r->chk.finite ? "true" : "false",
                r->chk.shape_ok ? "true" : "false", r->chk.argmax);
        if (isfinite(r->chk.max_abs_error)) fprintf(f, "%.9g}\n", r->chk.max_abs_error);
        else fputs("null}\n", f);
    }
    fclose(f);

    cpu_set_t set;
    CPU_ZERO(&set);
    sched_getaffinity(0, sizeof set, &set);
    char lib[512] = "";
    FILE *maps = fopen("/proc/self/maps", "r");
    if (maps) {
        char line[1024];
        while (fgets(line, sizeof line, maps)) {
            char *p = strstr(line, "/");
            if (p && strstr(p, "librknnrt")) {
                p[strcspn(p, "\n")] = 0;
                snprintf(lib, sizeof lib, "%s", p);
                break;
            }
        }
        fclose(maps);
    }
    FILE *m = fopen(meta_path, "w");
    if (!m) die("cannot write %s", meta_path);
    char ts0[32], ts1[32];
    strftime(ts0, sizeof ts0, "%Y-%m-%dT%H:%M:%SZ", gmtime(&utc_start));
    strftime(ts1, sizeof ts1, "%Y-%m-%dT%H:%M:%SZ", gmtime(&utc_end));
    fprintf(m, "{\n  \"schema\": \"%s\",\n  \"utc_start\": \"%s\",\n  \"utc_end\": \"%s\",\n  \"model_file\": ",
            PROBE_SCHEMA, ts0, ts1);
    json_str(m, model);
    fputs(",\n  \"input_file\": ", m);
    json_str(m, input);
    fputs(",\n  \"reference_file\": ", m);
    json_str(m, reference);
    fprintf(m, ",\n  \"io\": \"%s\",\n  \"perf\": %s,\n  \"init_flags\": %u,\n  \"core_mask_requested\": \"%s\",\n"
               "  \"core_mask_ret\": %d,\n  \"warmup\": %ld,\n  \"iterations\": %ld,\n  \"repeats\": %ld,\n"
               "  \"check\": \"%s\",\n  \"atol\": %.9g,\n  \"rtol\": %.9g,\n  \"all_correct\": %s,\n  \"rows\": %zu,\n",
            io, perf_on ? "true" : "false", flags, core, core_ret, warmup, iterations, repeats, check_mode, atol, rtol,
            all_correct ? "true" : "false", nrows);
    fputs("  \"normal_input_host_layout\": ", m);
    if (zerocopy) fputs("null", m);
    else fprintf(m, "{\"fmt\": \"%s\", \"type\": \"FP32\", \"transposed_from_nchw_before_calls\": %s}",
                 fmt_name(normal_fmt), normal_fmt == RKNN_TENSOR_NHWC ? "true" : "false");
    fputs(",\n  \"api_version\": ", m);
    json_str(m, ver.api_version);
    fputs(",\n  \"drv_version\": ", m);
    json_str(m, ver.drv_version);
    fputs(",\n  \"runtime_library\": ", m);
    json_str(m, lib);
    fputs(",\n  \"input_attr\": ", m);
    json_attr(m, &in_attr);
    fputs(",\n  \"output_attr\": ", m);
    json_attr(m, &out_attr);
    fputs(",\n  \"native_input_attr\": ", m);
    if (in_nat_ret == RKNN_SUCC) json_attr(m, &in_nat); else fputs("null", m);
    fputs(",\n  \"native_output_attr\": ", m);
    if (out_nat_ret == RKNN_SUCC) json_attr(m, &out_nat); else fputs("null", m);
    fputs(",\n  \"mem_size_driver_reported\": ", m);
    if (msz_ret == RKNN_SUCC)
        fprintf(m, "{\"total_weight_size\": %u, \"total_internal_size\": %u, \"total_dma_allocated_size\": %llu}",
                msz.total_weight_size, msz.total_internal_size, (unsigned long long)msz.total_dma_allocated_size);
    else fputs("null", m);
    fputs(",\n  \"cpus_allowed\": [", m);
    for (int c = 0, first = 1; c < CPU_SETSIZE; c++)
        if (CPU_ISSET(c, &set)) { fprintf(m, "%s%d", first ? "" : ", ", c); first = 0; }
    fprintf(m, "],\n  \"nice_after_init\": %d,\n  \"clock\": \"CLOCK_MONOTONIC_RAW (clock_gettime)\",\n"
               "  \"clock_resolution_ns\": %ld,\n", nice_after_init, res.tv_nsec + res.tv_sec * 1000000000L);
    fputs("  \"npu_devfreq\": ", m);
    json_str(m, npu_dev);
    fputs(",\n  \"ddr_devfreq\": ", m);
    json_str(m, ddr_dev);
    fprintf(m, ",\n  \"labels\": {\n"
               "    \"run_duration_us\": \"%s\",\n"
               "    \"t_set_us\": \"%s\",\n"
               "    \"t_copy_us\": \"zero-copy only: memcpy of the pre-converted native-layout input into the rknn_create_mem buffer (part of t_set)\",\n"
               "    \"t_run_us\": \"rknn_run wall time, host clock\",\n"
               "    \"t_get_us\": \"%s\",\n"
               "    \"placement\": \"CPU (sched_getcpu), its scaling_cur_freq, NPU and DDR devfreq cur_freq, read just before and after each call, outside it; cur_freq is the requested level, not the hardware clock\"\n"
               "  },\n",
            RUN_DURATION_LABEL,
            zerocopy ? "memcpy of native input + rknn_mem_sync(TO_DEVICE), host clock"
                     : "rknn_inputs_set (float32 in the model input layout, transposed once before the calls; runtime dtype conversion), host clock",
            zerocopy ? "rknn_mem_sync(FROM_DEVICE) on the native output, host clock; native-to-float conversion for the check is untimed"
                     : "rknn_outputs_get (want_float, preallocated), host clock");
    fputs("  \"coverage\": {\n"
          "    \"phase_wall_times\": \"measured, host CLOCK_MONOTONIC_RAW\",\n"
          "    \"run_duration\": \"driver-reported, NOT measured accelerator time\",\n"
          "    \"npu_execution_time\": \"NOT measured\",\n"
          "    \"hardware_npu_clock\": \"NOT measured (devfreq cur_freq is the requested level)\",\n"
          "    \"npu_bytes_moved\": \"NOT measured\",\n"
          "    \"power\": \"NOT measured\",\n"
          "    \"thermal\": \"NOT measured by the probe\"\n"
          "  }\n}\n", m);
    fclose(m);

    if (zerocopy) {
        rknn_destroy_mem(ctx, in_mem);
        rknn_destroy_mem(ctx, out_mem);
    }
    rknn_destroy(ctx);
    printf("{\"rows\": %zu, \"all_correct\": %s, \"io\": \"%s\", \"perf\": %s, \"out\": \"%s\"}\n", nrows,
           all_correct ? "true" : "false", io, perf_on ? "true" : "false", out_path);
    if (!all_correct) {
        fprintf(stderr, "FAIL: some outputs failed the check against %s\n", reference);
        return 3;
    }
    return 0;
}

#!/usr/bin/env python3
"""FNB58 bench-side power logger (issue #55): stream V/I/P samples from the
FNIRSI FNB58 USB power meter over USB HID, from the bench host — never from
the board, so the DUT is unperturbed.

Protocol ported from OpenFNB58's fnb58.py (hidraw, Linux-only); this version
uses hidapi (IOHIDManager on macOS, hidraw/libusb elsewhere). The meter
streams 64-byte packets, each carrying four samples at 100 samples/s total:
bus voltage (10 uV units), current (10 uA units), D+/D- (mV), and the meter's
internal temperature (0.1 C). A keep-alive poll must be written about once a
second or the stream stops.

Output is JSONL: first a `meta` record (meter identity, protocol constants,
start time), then one record per sample, then a closing `meta` record with
packet/CRC counters. Example:

  {"type": "meta", "event": "start", ...}
  {"type": "sample", "packet_ns": ..., "idx": 0, "v": 5.10036, "a": 0.57465,
   "w": 2.93092, "dp": 0.0, "dn": 0.052, "temp_c": 26.8, "crc_ok": true}
  {"type": "meta", "event": "stop", "packets": ..., "crc_bad": 0, ...}

Claims discipline:
- `packet_ns` is the HOST `time.time_ns()` at packet read; the four samples
  in a packet share it. The device's 10 ms sample spacing is nominal, not a
  host-clock measurement. Fine for window averages; a stated uncertainty for
  sub-second alignment.
- The meter reports no energy register. Energy is NOT measured here; any
  host-side integration belongs to the experiment that pre-registers it.
- Meter accuracy is manufacturer specification, not independently
  characterized.
- The per-packet trailing byte is checked as CRC-8 (poly 0x39, init 0x42,
  the OpenFNB58 command checksum); a mismatch marks the samples
  `crc_ok: false` and counts in the stop record — samples are emitted either
  way, so the analyzer decides.

Bench dependency (NOT in requirements.txt, which is container-only):
  hidapi==0.15.0  (pip; binds IOHIDManager on macOS — pyusb cannot claim the
  HID interface there and fails with "Could not detach kernel driver")

Known failure mode: an abrupt close mid-stream — or any session that writes
a command and closes without reading (observed twice on 2026-10-30: a bare
probe write wedged it both times) — wedges the meter's USB stack (HID writes
time out, USB reset times out). Recovery is physical: replug the meter's
data cable (the measured power path is separate and unaffected). This logger
installs SIGINT/SIGTERM handlers to stop cleanly. To check for the meter's
presence, use hid.enumerate() only; never probe with a write.

Usage:
  fnb58_logger.py [--duration SECONDS] [--out FILE] [--poll-interval S]
  Duration 0 (default) runs until SIGINT/SIGTERM.
"""
import argparse
import json
import signal
import struct
import sys
import time

VID, PID = 0x2E3C, 0x5558
SAMPLES_PER_PACKET = 4
NOMINAL_SAMPLE_HZ = 100

CMD_INIT1 = b"\xaa\x81" + b"\x00" * 61 + b"\x8e"   # full (reboot-style) init
CMD_INIT2 = b"\xaa\x82" + b"\x00" * 61 + b"\x96"   # gentle init / resume
CMD_POLL = b"\xaa\x83" + b"\x00" * 61 + b"\x9e"    # ~1 s keep-alive


def crc8(data):
    """CRC-8, poly 0x39, init 0x42 (OpenFNB58). For a 64-byte frame: bytes 1..62."""
    crc = 0x42
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x39) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def decode_packet(data):
    """Decode one 64-byte data packet (0xAA 0x04) into 4 sample dicts, or None.

    Values: v in volts, a in amperes, w derived v*a, dp/dn in volts,
    temp_c in degrees Celsius. `crc_ok` reflects the trailing-byte check.
    """
    if len(data) < 64 or data[0] != 0xAA or data[1] != 0x04:
        return None
    buf = bytes(data)
    ok = crc8(buf[1:63]) == buf[63]
    samples = []
    for i in range(SAMPLES_PER_PACKET):
        off = 2 + 15 * i
        v = struct.unpack_from("<I", buf, off)[0] / 100000.0
        a = struct.unpack_from("<I", buf, off + 4)[0] / 100000.0
        dp = struct.unpack_from("<H", buf, off + 8)[0] / 1000.0
        dn = struct.unpack_from("<H", buf, off + 10)[0] / 1000.0
        temp_c = struct.unpack_from("<H", buf, off + 13)[0] / 10.0
        samples.append({"v": round(v, 5), "a": round(a, 5), "w": round(v * a, 5),
                        "dp": round(dp, 3), "dn": round(dn, 3),
                        "temp_c": round(temp_c, 1), "crc_ok": ok})
    return samples


def meta_record(event, **fields):
    rec = {"type": "meta", "event": event,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "host_ns": time.time_ns()}
    rec.update(fields)
    return rec


def open_meter():
    import hid  # bench-only dependency; container tests never import it
    dev = hid.device()
    dev.open(VID, PID)
    dev.set_nonblocking(True)
    drained = 0
    while dev.read(64) and drained < 1000:
        drained += 1
    dev.set_nonblocking(False)
    return dev, drained


def hid_write(dev, cmd):
    # hidapi prepends the report ID; 0 = unnumbered reports (as on hidraw).
    return dev.write(bytes([0x00]) + cmd) > 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--duration", type=float, default=0.0,
                   help="seconds to log; 0 = until SIGINT/SIGTERM (default)")
    p.add_argument("--out", default="-", help="output JSONL file, '-' = stdout")
    p.add_argument("--poll-interval", type=float, default=1.0,
                   help="keep-alive poll period in seconds (default 1.0)")
    args = p.parse_args()

    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_, sig=sig: stop.append(sig))

    dev, drained = open_meter()
    out = sys.stdout if args.out == "-" else open(args.out, "w")

    def emit(rec):
        out.write(json.dumps(rec) + "\n")

    emit(meta_record(
        "start", vid=VID, pid=PID,
        manufacturer=dev.get_manufacturer_string(),
        product=dev.get_product_string(),
        serial=dev.get_serial_number_string(),
        drained_packets=drained, nominal_sample_hz=NOMINAL_SAMPLE_HZ,
        poll_interval_s=args.poll_interval, duration_s=args.duration,
        timestamping="packet_ns is host time.time_ns() at packet read; "
                     "the 4 samples per packet share it"))

    packets = crc_bad = samples_n = 0

    def handle(data):
        """Decode one incoming report; emit its samples and count it."""
        nonlocal packets, crc_bad, samples_n
        samples = decode_packet(data)
        if samples is None:
            return
        packet_ns = time.time_ns()
        packets += 1
        if not samples[0]["crc_ok"]:
            crc_bad += 1
        for idx, s in enumerate(samples):
            emit({"type": "sample", "packet_ns": packet_ns, "idx": idx, **s})
            samples_n += 1

    # Escalating init, as OpenFNB58: gentle resume first, full init if silent.
    # The liveness-check packet is handled, not discarded — no silent gap
    # between the start record and the first sample.
    first = None
    for attempt in ([CMD_INIT2, CMD_INIT2], [CMD_INIT1, CMD_INIT2, CMD_INIT2]):
        for cmd in attempt:
            if not hid_write(dev, cmd):
                emit(meta_record("stop", error="init write failed (meter wedged? "
                                 "replug its data cable)"))
                sys.exit(1)
        first = dev.read(64, 1500)
        if first:
            break
    if not first:
        emit(meta_record("stop", error="no packets after init"))
        sys.exit(1)

    start = time.time()
    next_poll = start + args.poll_interval
    try:
        handle(first)
        while not stop and (args.duration == 0 or time.time() - start < args.duration):
            if time.time() >= next_poll:
                hid_write(dev, CMD_POLL)
                next_poll = time.time() + args.poll_interval
            data = dev.read(64, 1000)
            if not data:
                continue
            handle(data)
    finally:
        emit(meta_record("stop", packets=packets, samples=samples_n,
                         crc_bad_packets=crc_bad,
                         elapsed_s=round(time.time() - start, 3)))
        if out is not sys.stdout:
            out.close()
        dev.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extended instrumented mark for the #67 power-path session
(docs/preregistration-power-path.md, #82).

Records everything #67's mark records — `drift_mark.mark()`, reused
unchanged: timestamps first, cpufreq/devfreq, thermal zones, network
counters, the wireless link, a residency snapshot — and then, in the same
ssh round trip, the registered power-path state:

1. every regulator under /sys/class/regulator/: name, state, microvolts,
   opmode, num_users;
2. every USB device and controller under /sys/bus/usb/devices/ with readable
   runtime-PM counters: power/control, power/runtime_status,
   power/runtime_active_time and power/runtime_suspended_time (ms);
3. the Wi-Fi device's runtime power control and status.

`snapshot_s` is recomputed after the extension, so P2b bounds the whole
extended mark, not only #67's part. The record schema is the one
scripts/power_path_analyze.py consumes ("regulators", "usb", "wifi_pm").

A USB entry is recorded only when both counters read as integers (USB
interfaces carry no counters), so the analyzer never subtracts a missing
counter. Regulators are keyed by their `name`; a repeated name is keyed
`name@regulator.N` so no entry is silently overwritten.
"""
import argparse
import json
import time
from pathlib import Path

import drift_mark
import residency


def _str(path):
    v = residency.read(path)
    return v.strip() if v is not None else None


def regulators(root):
    out = {}
    for d in sorted(Path(root, "sys/class/regulator").glob("regulator.*")):
        name = _str(d / "name")
        if not name:
            continue
        key = name if name not in out else f"{name}@{d.name}"
        out[key] = {"state": _str(d / "state"),
                    "microvolts": residency.read_int(d / "microvolts"),
                    "opmode": _str(d / "opmode"),
                    "num_users": residency.read_int(d / "num_users")}
    return out


def usb(root):
    out = {}
    for d in sorted(Path(root, "sys/bus/usb/devices").glob("*")):
        p = d / "power"
        act = residency.read_int(p / "runtime_active_time")
        sus = residency.read_int(p / "runtime_suspended_time")
        if isinstance(act, int) and isinstance(sus, int):
            out[d.name] = {"control": _str(p / "control"),
                           "runtime_status": _str(p / "runtime_status"),
                           "active_ms": act, "suspended_ms": sus}
    return out


def wifi_pm(root, iface="wlan0"):
    p = Path(root, "sys/class/net", iface, "device/power")
    control, status = _str(p / "control"), _str(p / "runtime_status")
    if control is None and status is None:
        return None
    return {"control": control, "runtime_status": status}


def mark(label, root="/"):
    rec = drift_mark.mark(label, root)
    rec["regulators"] = regulators(root)
    rec["usb"] = usb(root)
    rec["wifi_pm"] = wifi_pm(root)
    # The mark's timestamps were taken first, inside drift_mark.mark(); the
    # whole extended snapshot is measured from that instant.
    rec["snapshot_s"] = (time.monotonic_ns()
                         - round(rec["monotonic_s"] * 1e9)) / 1e9
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, help="marks JSONL, appended")
    p.add_argument("--root", default="/", help="filesystem root (tests)")
    p.add_argument("label")
    a = p.parse_args()
    rec = mark(a.label, a.root)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({"label": rec["label"], "utc": rec["utc"],
                      "monotonic_s": rec["monotonic_s"],
                      "snapshot_s": round(rec["snapshot_s"], 4),
                      "governors": {k: v.get("governor")
                                    for k, v in rec["cpufreq"].items()},
                      "regulators": len(rec["regulators"]),
                      "usb": len(rec["usb"]),
                      "wifi_pm": rec["wifi_pm"]}))


if __name__ == "__main__":
    main()

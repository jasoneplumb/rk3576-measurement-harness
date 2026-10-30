#!/usr/bin/env python3
"""Host-board clock offset probe (issue #56): measure the board wall clock
minus the host wall clock, bounded by ssh round-trip time.

Each round: t0 = host time, ask the board for `date +%s%N`, t1 = host time.
The board read happened somewhere in [t0, t1], so
  offset = board - (t0 + t1)/2,  uncertainty = (t1 - t0)/2.
The reported record uses the minimum-RTT round (tightest bound). Appends one
JSON record to --out (a JSON list), so the same file collects the before- and
after-window measurements the analyzer requires.

Stdlib only; the subprocess is plain ssh. Runs on the bench host.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path


def pick_round(triples):
    """From (t0_ns, board_ns, t1_ns) triples, the min-RTT offset record."""
    best = min(triples, key=lambda t: t[2] - t[0])
    t0, b, t1 = best
    return {"offset_s": (b - (t0 + t1) / 2) / 1e9,
            "uncertainty_s": (t1 - t0) / 2 / 1e9,
            "rtt_s": (t1 - t0) / 1e9}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="radxa@192.168.1.210")
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--out", required=True,
                   help="JSON list file; the new record is appended")
    a = p.parse_args()

    triples = []
    for _ in range(a.rounds):
        t0 = time.time_ns()
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", a.host,
                              "date +%s%N"], capture_output=True, text=True,
                             check=True, timeout=15)
        t1 = time.time_ns()
        triples.append((t0, int(out.stdout.strip()), t1))

    rec = pick_round(triples)
    rec["rounds"] = a.rounds
    rec["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = Path(a.out)
    records = json.loads(path.read_text()) if path.exists() else []
    records.append(rec)
    path.write_text(json.dumps(records, indent=1) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()

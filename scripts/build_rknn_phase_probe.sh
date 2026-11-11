#!/bin/sh
# Build scripts/rknn_phase_probe.c NATIVELY ON THE BOARD (issue #104). The board
# has gcc and the vendor header /usr/include/rknn_api.h; no C++ is needed. Run
# from the repository root on the board.
#
# Output: artifacts/rknn_phase_probe (aarch64) and
#         artifacts/rknn_phase_probe.provenance.json, recording the gcc version,
#         the exact flags, and the SHA256 of the source, the header, the binary
#         and the librknnrt.so it links against (/usr/lib/librknnrt.so, the
#         library every board run maps; the probe's meta.json records the path
#         it actually mapped, and limits_board.sh hashes it per invocation).
set -eu
SRC=scripts/rknn_phase_probe.c
OUT=artifacts/rknn_phase_probe
HEADER=/usr/include/rknn_api.h
LIB=/usr/lib/librknnrt.so
CFLAGS="-std=gnu11 -O2 -Wall -Wextra -Werror -Wno-unused-parameter"
LDFLAGS="-L/usr/lib -Wl,-rpath,/usr/lib -lrknnrt -lm"

[ "$(uname -m)" = aarch64 ] || { echo "FAIL: build on the board (aarch64), not $(uname -m)" >&2; exit 1; }
[ -f "$HEADER" ] || { echo "FAIL: $HEADER missing" >&2; exit 1; }
[ -f "$LIB" ] || { echo "FAIL: $LIB missing" >&2; exit 1; }
mkdir -p artifacts
# shellcheck disable=SC2086  # flags are word lists by design
gcc $CFLAGS -o "$OUT" "$SRC" $LDFLAGS

h() { sha256sum "$1" | cut -d' ' -f1; }
commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)
if [ -z "$(git status --porcelain 2>/dev/null)" ]; then dirty=false; else dirty=true; fi
cat > "$OUT.provenance.json" <<EOF
{
  "source": "$SRC",
  "source_sha256": "$(h "$SRC")",
  "header": "$HEADER",
  "header_sha256": "$(h "$HEADER")",
  "linked_library": "$LIB",
  "linked_library_sha256": "$(h "$LIB")",
  "binary": "$OUT",
  "binary_sha256": "$(h "$OUT")",
  "compiler": "$(gcc --version | head -1)",
  "cflags": "$CFLAGS",
  "ldflags": "$LDFLAGS",
  "kernel": "$(uname -r)",
  "git_commit": "$commit",
  "git_dirty": $dirty,
  "utc": "$(date -u +%FT%TZ)"
}
EOF
cat "$OUT.provenance.json"

#!/usr/bin/env bash
# Build the UNMODIFIED STREAM benchmark (John D. McCalpin, stream.c v5.10)
# for the board (issue #20). The board has gcc but no sudo; the build runs
# natively in an arm64 Debian bookworm container (same glibc 2.36 / gcc 12 as
# the board image), under QEMU on x86-64 hosts, so the toolchain is pinned and
# recorded. Only STREAM's documented compile-time parameters are set:
#   STREAM_ARRAY_SIZE  elements per array (3 arrays of doubles)
#   NTIMES             timed repetitions of the four kernels
# Threads come from OpenMP (-fopenmp); the run sets OMP_NUM_THREADS and the
# affinity, not the build.
#
# Output: artifacts/stream (aarch64) + artifacts/stream.provenance.json
set -euo pipefail

STREAM_URL=https://www.cs.virginia.edu/stream/FTP/Code/stream.c
STREAM_SHA256=a52bae5e175bea3f7832112af9c085adab47117f7d2ce219165379849231692b   # Revision 5.10
BUILD_IMAGE=debian@sha256:854dd8ab51d62866dbd8f5431d15ce77b12983a2a4a1e1fe43a2395dc7ef9f61  # bookworm, multi-arch index
ARRAY_SIZE=20000000   # 160 MB per array, 480 MB total: >> the 1.5 MB of L2 (A72 1 MB + A53 512 KB)
NTIMES=100           # ~15 s per invocation at ~10 GB/s; registered with #20
CFLAGS="-O2 -fopenmp -DSTREAM_ARRAY_SIZE=$ARRAY_SIZE -DNTIMES=$NTIMES"

root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

curl -fsSL -o "$work/stream.c" "$STREAM_URL"
got="$(shasum -a 256 "$work/stream.c" 2>/dev/null || sha256sum "$work/stream.c")"
got="${got%% *}"
[ "$got" = "$STREAM_SHA256" ] || { echo "FAIL: stream.c SHA256 $got, expected $STREAM_SHA256" >&2; exit 1; }

docker run --rm --platform linux/arm64 -v "$work":/src -e CFLAGS="$CFLAGS" "$BUILD_IMAGE" bash -c '
  set -euo pipefail
  apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev >/dev/null
  cd /src && gcc $CFLAGS stream.c -o stream
  { gcc --version | head -1; dpkg-query -W -f "\${Package}=\${Version}\n" gcc-12 libc6 libgomp1; } > toolchain.txt'

mkdir -p "$root/artifacts"
cp "$work/stream" "$root/artifacts/stream"
python3 - "$root/artifacts" "$work" <<EOF
import hashlib, json, sys
from pathlib import Path
art, work = Path(sys.argv[1]), Path(sys.argv[2])
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(art / 'stream.provenance.json').write_text(json.dumps({
    'source_url': '$STREAM_URL', 'source_revision': '5.10', 'source_sha256': h(work / 'stream.c'),
    'source_modified': False, 'cflags': '$CFLAGS'.split(),
    'stream_array_size': $ARRAY_SIZE, 'ntimes': $NTIMES, 'bytes_per_array': $ARRAY_SIZE * 8,
    'build_image': '$BUILD_IMAGE', 'build_platform': 'linux/arm64',
    'toolchain': (work / 'toolchain.txt').read_text().splitlines(),
    'binary_sha256': h(art / 'stream')}, indent=2) + '\n')
EOF
cat "$root/artifacts/stream.provenance.json"

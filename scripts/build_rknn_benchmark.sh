#!/usr/bin/env bash
# Build the UNMODIFIED vendor rknn_benchmark (airockchip/rknn-toolkit2 v2.3.2,
# rknpu2/examples/rknn_benchmark) for the board (issue #18). The board has gcc
# but no C++ compiler and no sudo, so the binary is built natively in an arm64
# Debian bookworm container (same glibc 2.36 / gcc 12 as the board image),
# using the vendor CMakeLists.txt as-is. Runs under QEMU on x86-64 hosts.
#
# Output: artifacts/rknn_benchmark (aarch64) + artifacts/rknn_benchmark.provenance.json
# The binary links librknnrt.so by soname; on the board it resolves to
# /usr/lib/librknnrt.so, which must match the vendor v2.3.2 runtime (checked
# by sha256 in the provenance file vs the board's loaded library).
set -euo pipefail

VENDOR_REPO=https://github.com/airockchip/rknn-toolkit2
VENDOR_TAG=v2.3.2
VENDOR_COMMIT=42aa1d426c0a9e0869b6374edba009f7208a1926
BUILD_IMAGE=debian@sha256:854dd8ab51d62866dbd8f5431d15ce77b12983a2a4a1e1fe43a2395dc7ef9f61  # bookworm, multi-arch index

root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

git clone -q --depth 1 --branch "$VENDOR_TAG" --filter=blob:none --sparse "$VENDOR_REPO" "$work/src"
git -C "$work/src" sparse-checkout set rknpu2/examples/rknn_benchmark \
    rknpu2/examples/3rdparty/stb rknpu2/examples/3rdparty/cnpy rknpu2/runtime/Linux/librknn_api
got="$(git -C "$work/src" rev-parse HEAD)"
[ "$got" = "$VENDOR_COMMIT" ] || { echo "FAIL: $VENDOR_TAG resolved to $got, expected $VENDOR_COMMIT" >&2; exit 1; }

docker run --rm --platform linux/arm64 -v "$work/src":/src "$BUILD_IMAGE" bash -c '
  set -euo pipefail
  apt-get update -qq && apt-get install -y -qq --no-install-recommends g++ cmake make zlib1g-dev >/dev/null
  cd /src/rknpu2/examples/rknn_benchmark && mkdir -p build && cd build
  # aarch64-prefixed compiler name: the vendor CMakeLists selects the
  # aarch64 librknnrt only when CMAKE_C_COMPILER matches "aarch64"
  cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc \
        -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ >/dev/null
  make -s
  { g++ --version | head -1; dpkg-query -W -f "\${Package}=\${Version}\n" g++ cmake libc6 zlib1g-dev; } > toolchain.txt'

mkdir -p "$root/artifacts"
b="$work/src/rknpu2/examples/rknn_benchmark/build"
cp "$b/rknn_benchmark" "$root/artifacts/rknn_benchmark"
python3 - "$root/artifacts" "$work/src" "$b/toolchain.txt" <<EOF
import hashlib, json, sys
from pathlib import Path
art, src, tc = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ex = src / 'rknpu2/examples/rknn_benchmark/src/rknn_benchmark.cpp'
(art / 'rknn_benchmark.provenance.json').write_text(json.dumps({
    'vendor_repo': '$VENDOR_REPO', 'vendor_tag': '$VENDOR_TAG', 'vendor_commit': '$VENDOR_COMMIT',
    'source_modified': False,
    'source_sha256': h(ex),
    'linked_librknnrt_sha256': h(src / 'rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so'),
    'build_image': '$BUILD_IMAGE', 'build_platform': 'linux/arm64',
    'toolchain': tc.read_text().splitlines(),
    'binary_sha256': h(art / 'rknn_benchmark')}, indent=2) + '\n')
EOF
cat "$root/artifacts/rknn_benchmark.provenance.json"

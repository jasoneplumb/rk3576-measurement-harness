#!/usr/bin/env bash
# Build ea_capture (capture/ea_capture.c; KWS Stage 4b, issue #3) for the
# board. The board has gcc but no CMake and no ALSA headers, and no sudo, so
# the binary is built natively in an arm64 Debian bookworm container (the same
# glibc 2.36 / gcc 12 as the board image, and the image make rknn-benchmark
# uses) against the edge-audio submodule at its pinned commit. The same
# container also builds edge-audio's own CMake project and runs its ctest
# suite, so the pinned revision is shown to pass its tests on this toolchain.
# Runs under QEMU on x86-64 / Apple-silicon hosts.
#
# Output: artifacts/ea_capture (aarch64) + artifacts/ea_capture.provenance.json
# The binary links libasound.so.2 by soname; the board provides it.
set -euo pipefail

BUILD_IMAGE=debian@sha256:854dd8ab51d62866dbd8f5431d15ce77b12983a2a4a1e1fe43a2395dc7ef9f61  # bookworm, multi-arch index

root="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$root/edge-audio/CMakeLists.txt" ] || { echo "FAIL: edge-audio/ is empty: git submodule update --init" >&2; exit 1; }
pinned="$(git -C "$root" ls-files -s edge-audio | awk '{print $2}')"   # the gitlink in the index
commit="$(git -C "$root/edge-audio" rev-parse HEAD)"
[ "$commit" = "$pinned" ] || { echo "FAIL: edge-audio is at $commit, the superproject pins $pinned" >&2; exit 1; }
[ -z "$(git -C "$root/edge-audio" status --porcelain)" ] || { echo "FAIL: edge-audio has local changes" >&2; exit 1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

docker run --rm --platform linux/arm64 -v "$root":/src:ro -v "$work":/out -e COMMIT="$commit" "$BUILD_IMAGE" bash -c '
  set -euo pipefail
  apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev cmake make libasound2-dev >/dev/null
  cmake -S /src/capture -B /tmp/b -DCMAKE_BUILD_TYPE=Release -DEA_SUBMODULE_COMMIT="$COMMIT" >/dev/null
  cmake --build /tmp/b -j 4 >/dev/null
  cp /tmp/b/ea_capture /out/
  cmake -S /src/edge-audio -B /tmp/ea >/dev/null
  cmake --build /tmp/ea -j 4 >/dev/null
  ctest --test-dir /tmp/ea --output-on-failure > /out/ctest.txt 2>&1 || { cat /out/ctest.txt; exit 1; }
  { gcc --version | head -1; cmake --version | head -1;
    dpkg-query -W -f "\${Package}=\${Version}\n" gcc libc6 cmake libasound2-dev; } > /out/toolchain.txt'

mkdir -p "$root/artifacts"
cp "$work/ea_capture" "$root/artifacts/ea_capture"
python3 - "$root" "$work" "$commit" "$BUILD_IMAGE" <<'PY'
import hashlib, json, sys
from pathlib import Path
root, work, commit, image = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ctest = (work / 'ctest.txt').read_text().splitlines()
(root / 'artifacts/ea_capture.provenance.json').write_text(json.dumps({
    'edge_audio_repo': 'https://github.com/jasoneplumb/edge-audio', 'edge_audio_commit': commit,
    'edge_audio_ctest': [l for l in ctest if 'tests passed' in l or 'tests failed' in l],
    'sources_sha256': {p: h(root / p) for p in ('capture/ea_capture.c', 'capture/CMakeLists.txt')},
    'build_image': image, 'build_platform': 'linux/arm64',
    'toolchain': (work / 'toolchain.txt').read_text().splitlines(),
    'binary_sha256': h(root / 'artifacts/ea_capture')}, indent=2) + '\n')
PY
cat "$root/artifacts/ea_capture.provenance.json"

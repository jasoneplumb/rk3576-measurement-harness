#!/usr/bin/env bash
set -euo pipefail
DEST="${1:-device_evidence}"
mkdir -p "$DEST"
{
  date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
  uname -a
  printf '\nDevice model: '; tr '\000' ' ' </proc/device-tree/model 2>/dev/null || true
  printf '\nMemTotal: '; grep MemTotal /proc/meminfo || true
  printf '\nOS: '; cat /etc/os-release || true
  printf '\nPython: '; python3 --version || true
  printf '\nCPU: '; lscpu 2>/dev/null || true
  printf '\nNPU nodes:\n'; ls -la /dev/rknpu* 2>&1 || true
  # Vendor 6.1 kernels expose the NPU as a DRM render node, not /dev/rknpu*
  printf '\nNPU platform devices:\n'; for d in /sys/devices/platform/*npu*; do
    [ -e "$d/uevent" ] && printf '%s\n' "$d" && cat "$d/uevent"
  done 2>/dev/null || true
  printf '\nDRM render nodes:\n'; ls -la /dev/dri 2>&1 || true
  printf '\nNPU devfreq:\n'; find /sys/class/devfreq -maxdepth 2 -type f -name cur_freq -print -exec cat {} \; 2>/dev/null || true
  printf '\nUSB:\n'; lsusb 2>&1 || true
  printf '\nALSA:\n'; arecord -l 2>&1 || true
  printf '\nCameras:\n'; v4l2-ctl --list-devices 2>&1 || true
  printf '\nModules:\n'; lsmod | grep -Ei 'rknpu|rkcif|rkisp|ov5647|imx219' || true
} > "$DEST/probe.txt" 2>&1
{ cat /proc/device-tree/compatible 2>/dev/null || true; } > "$DEST/dt_compatible.bin"
dmesg 2>/dev/null | grep -Ei 'rknpu|npu|camera|rkisp|rkcif' | tail -n 150 > "$DEST/dmesg_excerpt.txt" || true
printf 'Wrote %s (some probes may require sudo or additional utilities)\n' "$DEST"

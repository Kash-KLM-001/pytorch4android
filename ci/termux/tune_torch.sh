#!/usr/bin/env bash
# Adjust the Termux python-torch recipe before building it in CI.
#
#   ./tune_torch.sh /path/to/termux-packages vanilla   # exact Termux recipe
#   ./tune_torch.sh /path/to/termux-packages tuned     # -O3, baseline ARMv8
#   ./tune_torch.sh /path/to/termux-packages v82       # ARMv8.2 + dotprod + fp16
#   ./tune_torch.sh /path/to/termux-packages v86       # ARMv8.6 + i8mm + bf16
#
# The tier builds are ABI-identical to `vanilla`; only the instruction set the
# compiler may use changes, so any of the resulting libtorch_cpu.so files is a
# drop-in replacement for the others. They are packed into one wheel together
# with torch/_cpu_select.py, which keeps the variant the phone actually
# supports and deletes the rest on first import.
set -euo pipefail

repo="${1:?usage: tune_torch.sh <termux-packages> [vanilla|tuned|v82|v86]}"
mode="${2:-vanilla}"
bs="$repo/packages/python-torch/build.sh"
test -f "$bs" || { echo "no $bs" >&2; exit 1; }

if [ "$mode" = "vanilla" ]; then
  echo "vanilla: recipe left untouched"
  exit 0
fi

case "$mode" in
  tuned|v80) march="armv8-a+simd" ;;
  v82)       march="armv8.2-a+dotprod+fp16" ;;
  v86)       march="armv8.6-a+dotprod+fp16+i8mm+bf16" ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac

python3 - "$bs" "$march" <<'PY'
import sys
p, march = sys.argv[1], sys.argv[2]
s = open(p).read()

hook = "termux_step_pre_configure() {"
if hook not in s:
    sys.exit("termux_step_pre_configure() not found; recipe changed upstream")
if "-DMI_NO_OPT_ARCH=ON" not in s:
    sys.exit("MI_NO_OPT_ARCH not found; recipe changed upstream")

# Drop the flag that disables arch-specific code in the mobile interpreter.
s = s.replace("-DMI_NO_OPT_ARCH=ON", "", 1)

# Append the tuned flags to CFLAGS/CXXFLAGS inside pre_configure instead of
# passing -DCMAKE_*_FLAGS_RELEASE through TERMUX_PKG_EXTRA_CONFIGURE_ARGS:
# that variable is expanded unquoted, so a value containing spaces is split,
# and a CMake list keeps the ";" which the shell then runs as a command
# separator ("-march=armv8-a+simd: not found").
inject = (
    hook + "\n"
    "\tCFLAGS+=\" -O3 -march=" + march + "\"\n"
    "\tCXXFLAGS+=\" -O3 -march=" + march + "\""
)
s = s.replace(hook, inject, 1)
open(p, "w").write(s)
print("patched for", march)
PY

grep -nE "CFLAGS\+=" "$bs" | head -3 || true

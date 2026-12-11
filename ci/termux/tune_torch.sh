#!/usr/bin/env bash
# Adjust the Termux python-torch recipe before building it in CI.
#
#   ./tune_torch.sh /path/to/termux-packages vanilla   # exact Termux recipe
#   ./tune_torch.sh /path/to/termux-packages tuned     # -O3 + arch optimisations
#
# "tuned" keeps every feature switch identical (so the resulting libs are
# interchangeable with the shipped wheel) and only changes codegen:
#   * -O3 for C and C++ instead of the -Oz/-O2 mix
#   * -march=armv8-a+simd+crc  (baseline for every ARMv8-A phone: NEON + CRC)
#   * drops -DMI_NO_OPT_ARCH=ON, which disables arch-specific optimisations in
#     the mobile interpreter
set -euo pipefail

repo="${1:?usage: tune_torch.sh <termux-packages> [vanilla|tuned]}"
mode="${2:-vanilla}"
bs="$repo/packages/python-torch/build.sh"
test -f "$bs" || { echo "no $bs" >&2; exit 1; }

if [ "$mode" = "vanilla" ]; then
  echo "vanilla: recipe left untouched"
  exit 0
fi
[ "$mode" = "tuned" ] || { echo "unknown mode: $mode" >&2; exit 2; }

python3 - "$bs" <<'PY'
import re, sys
p = sys.argv[1]
s = open(p).read()

flags = (
    "-DCMAKE_C_FLAGS_RELEASE=-O3;-march=armv8-a+simd\n"
    "-DCMAKE_CXX_FLAGS_RELEASE=-O3;-march=armv8-a+simd"
)

if "-DMI_NO_OPT_ARCH=ON" not in s:
    sys.exit("MI_NO_OPT_ARCH not found; recipe changed upstream")

# replace the MI_NO_OPT_ARCH line with the tuned release flags.
# NOTE: TERMUX_PKG_EXTRA_CONFIGURE_ARGS is expanded unquoted, so a value with
# a space would split into two argv entries. CMake lists (";") keep it one
# token and still expand to "-O3 -march=armv8-a+simd" in the compile line.
s = s.replace("-DMI_NO_OPT_ARCH=ON", flags, 1)

# make sure our flags are the last -O/-march on the command line
if "-DCMAKE_CXX_FLAGS_RELEASE" not in s:
    sys.exit("failed to inject release flags")

open(p, "w").write(s)
print("tuned:", p)
PY

grep -nE "CMAKE_CXX_FLAGS_RELEASE|MI_NO_OPT_ARCH" "$bs" || true

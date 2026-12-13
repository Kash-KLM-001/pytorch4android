#!/usr/bin/env bash
# Smoke-test a torch wheel against the exact CPython ABI on an Android device.
#
#   tools/device_test_abi.sh 3.13 \
#       --wheel torch-2.15.0-cp313-cp313-android_24_arm64_v8a.whl \
#       --python-deb python_3.13.13_aarch64.deb
#
# Both inputs come out of the same torch-rebuild Actions artifact (cp3XX).
# Nothing is installed into the Termux prefix: the interpreter is unpacked into
# a scratch directory and the wheel is used straight from an unpacked folder,
# so this cannot damage the running Termux Python.
set -euo pipefail

py="${1:?usage: device_test_abi.sh <3.11|3.12|3.13> --wheel W --python-deb D}"
shift
wheel= python_deb=
while [ $# -gt 0 ]; do
  case "$1" in
    --wheel) wheel="$2"; shift 2 ;;
    --python-deb) python_deb="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
test -n "$wheel" && test -n "$python_deb"

prefix="${PREFIX:-/data/data/com.termux/files/usr}"
work="$HOME/abitest/$py"
site="$work/site"
pyroot="$work/python$prefix"

rm -rf "$work"
mkdir -p "$work" "$site"
echo "== unpacking interpreter"
dpkg-deb -x "$python_deb" "$work/python"
echo "== unpacking wheel"
python3 -m zipfile -e "$wheel" "$site"

# typing_extensions is pure Python; reuse the device venv copy if present
extra=""
for d in "$HOME"/tv/lib/python*/site-packages "$prefix"/lib/python*/site-packages; do
  [ -f "$d/typing_extensions.py" ] && extra="$d" && break
done
echo "== extra site-packages: ${extra:-none}"

LD_LIBRARY_PATH="$pyroot/lib:$prefix/lib" \
PYTHONHOME="$pyroot" \
PYTHONPATH="$site${extra:+:$extra}" \
"$pyroot/bin/python$py" - "$site" <<'PY'
import os, sys, glob
print("interpreter:", sys.version.split()[0], sys.executable)
import torch
print("torch:", torch.__version__)
print("torch file:", torch.__file__)
a = torch.rand(256, 256)
print("matmul sum:", float((a @ a).sum()))
lib = os.path.join(os.path.dirname(torch.__file__), "lib")
print("libtorch_cpu:", os.path.exists(os.path.join(lib, "libtorch_cpu.so")),
      os.path.getsize(os.path.join(lib, "libtorch_cpu.so")) if os.path.exists(
          os.path.join(lib, "libtorch_cpu.so")) else "-")
tiers = sorted(os.path.basename(p) for p in glob.glob(os.path.join(lib, "tiers", "*")))
print("tier files:", tiers or "none (plain wheel)")
PY

echo "== second import"
LD_LIBRARY_PATH="$pyroot/lib:$prefix/lib" PYTHONHOME="$pyroot" \
PYTHONPATH="$site${extra:+:$extra}" \
"$pyroot/bin/python$py" -c "import torch; print('reimport ok', torch.__version__)"
echo "== PASS"

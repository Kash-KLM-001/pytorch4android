#!/usr/bin/env bash
# Verify that a libopenblas.so built for Android is a safe drop-in for the
# copy inside the torch wheel.
#
#   ./verify_android.sh dist/dynamic/libopenblas.so
set -euo pipefail
so="${1:?usage: verify_android.sh <libopenblas.so>}"
fail=0

hdr() { echo; echo "== $*"; }

hdr "file"
file "$so"

hdr "android note (API level)"
readelf -n "$so" | grep -A3 -i android || { echo "!! no .note.android.ident"; fail=1; }

hdr "dynamic deps (must be bionic only: libc/libm/libdl)"
deps=$(readelf -d "$so" | awk '/NEEDED/{gsub(/[\[\]]/,"",$NF); print $NF}')
echo "$deps"
for d in $deps; do
  case "$d" in
    libc.so|libm.so|libdl.so|liblog.so|libunwind.so|libz.so) ;;
    *) echo "!! unexpected dependency: $d"; fail=1 ;;
  esac
done

hdr "version + cpu dispatch"
strings -a "$so" | grep -E "^OpenBLAS [0-9]" || { echo "!! no OpenBLAS version string"; fail=1; }
for core in ARMV8 CORTEXA53 CORTEXA57 NEOVERSEN1 THUNDERX TSV110; do
  if strings -a "$so" | grep -qx "$core"; then echo "  dispatch: $core"; fi
done
if strings -a "$so" | grep -q "DYNAMIC_ARCH"; then echo "  DYNAMIC_ARCH: yes"; fi

hdr "symbols torch needs from libopenblas"
nm -D --defined-only "$so" > /tmp/ob_syms.txt
for s in sgemm_ dgemm_ cblas_sgemm sgemv_ sgesdd_ sgetrf_ dpotrf_ sgeqrf_ dorgqr_ ssyevd_; do
  if grep -q " $s\$" /tmp/ob_syms.txt; then echo "  ok  $s"; else echo "  MISSING $s"; fail=1; fi
done

hdr "LAPACKE coverage"
n=$(grep -c " LAPACKE_" /tmp/ob_syms.txt || true)
echo "  LAPACKE symbols: $n (bundled Termux build has 2605)"
[ "$n" -ge 2500 ] || { echo "!! LAPACK looks incomplete"; fail=1; }

hdr "size"
ls -l "$so" | awk '{print "  "$5" bytes"}'

echo
if [ "$fail" -ne 0 ]; then echo "VERIFY: FAILED"; exit 1; fi
echo "VERIFY: OK"

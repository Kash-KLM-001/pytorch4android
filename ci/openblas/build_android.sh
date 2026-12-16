#!/usr/bin/env bash
# Build OpenBLAS for aarch64-linux-android (bionic) with the Android NDK.
#
#   ./build_android.sh dynamic   # runtime CPU dispatch: ARMV8, A53, A57,
#                                # NEOVERSEN1, THUNDERX, TSV110, ... (all phones)
#   ./build_android.sh a53       # Cortex-A53 only (smallest binary)
#   ./build_android.sh generic   # plain ARMV8 (baseline, no dispatch)
#
# No Fortran compiler is needed: -DC_LAPACK=ON compiles the f2c-translated C
# LAPACK that OpenBLAS ships, so LAPACK/LAPACKE stay available (libtorch_cpu
# imports sgesdd_/sgetrf_/dpotrf_/dorgqr_/sgeqrf_/ssyevd_/sgemv_/sgemm_/dgemm_).
#
# Env: ANDROID_NDK_HOME (required), API (default 24), OB_SRC (default OpenBLAS-0.3.34)
set -euo pipefail

variant="${1:?usage: build_android.sh <dynamic|a53|generic>}"
ndk="${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to the NDK root}"
src="${OB_SRC:-OpenBLAS-0.3.34}"
api="${API:-24}"
jobs="${JOBS:-$(nproc)}"
bdir="build/$variant"
out="dist/$variant"

case "$variant" in
  dynamic) target=ARMV8;     dyn=ON;  ;;
  a53)     target=CORTEXA53; dyn=OFF; ;;
  generic) target=ARMV8;     dyn=OFF; ;;
  *) echo "unknown variant: $variant" >&2; exit 2 ;;
esac

test -f "$ndk/build/cmake/android.toolchain.cmake" || {
  echo "NDK toolchain not found under $ndk" >&2; exit 1; }

f="$src/cmake/arch.cmake"
grep -q "pytorch4android: phone cores only" "$f" || cat >> "$f" <<'EOF'

# pytorch4android: phone cores only. arch.cmake adds ARMV8SVE/A64FX/ARMV9SME
# for new compilers; those are server/Fugaku kernels, no phone ships SVE/SME,
# and the v0.3.34 tarball is missing the .S includes ARMV9SME needs.
if (DYNAMIC_ARCH AND ARM64)
  set(DYNAMIC_CORE ARMV8 CORTEXA53 CORTEXA57 THUNDERX THUNDERX2T99 TSV110 EMAG8180 NEOVERSEN1 THUNDERX3T110)
endif()
EOF

# Keep the LAPACK part fast but small-phone friendly:
#  -O3 for the C/f2c code, no semantic interposition so internal BLAS calls
#  bind locally instead of through the PLT.
cflags="-O3 -fPIC -fno-semantic-interposition "

cmake -S "$src" -B "$bdir" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM="android-$api" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="$cflags" \
  -DTARGET="$target" \
  -DDYNAMIC_ARCH="$dyn" \
  -DC_LAPACK=ON \
  -DBUILD_WITHOUT_LAPACK=OFF \
  -DBUILD_SHARED_LIBS=ON \
  -DBUILD_STATIC_LIBS=OFF \
  -DUSE_LOCKING=ON \
  -DNO_AFFINITY=1 \
  -DUSE_OPENMP=OFF \
  -DBUILD_TESTING=OFF \
  -DBUILD_DOCS=OFF \
  -DCMAKE_SHARED_LINKER_FLAGS="-lz"

cmake --build "$bdir" -j "$jobs"

so="$bdir/lib/libopenblas.so"
test -s "$so" || { echo "build produced no $so" >&2; exit 1; }

mkdir -p "$out"
cp -f "$so" "$out/libopenblas.so"

# Termux ships stripped libraries; 41 MB of symtab is dead weight on a phone.
strip_bin="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
if [ -x "$strip_bin" ]; then
  "$strip_bin" --strip-unneeded "$out/libopenblas.so"
fi
echo "built $out/libopenblas.so ($(stat -c%s "$out/libopenblas.so") bytes)"

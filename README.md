# torch 2.15.0 for Android — self-contained wheel

[![native](https://github.com/Kash-KLM-001/pytorch4android/actions/workflows/native.yml/badge.svg)](https://github.com/Kash-KLM-001/pytorch4android/actions/workflows/native.yml)

> **Safety warning (I caused a device restart learning this):** this phone has
> ~1.1 GB RAM free and ONE shared GPU memory pool that SurfaceFlinger also
> draws the UI from. A benchmark at n=2048 with repeated iterations drove the
> device into swap thrash (load average ~30) and restarted it.
> **Never run GPU work above n=1024 on this device, and prefer n<=512.**
> Use `safe_bench.py` (RLIMIT_AS 4 GB, 1500 MB RSS abort, MemAvailable gate,
> hard n cap, pauses between sizes). If the screen stutters, stop immediately.

Repacked from Termux's `python-torch 2.15.0` (aarch64, bionic) into a
relocatable wheel. No source build.

**Files:** `dist/torch-2.15.0[-1|-2|-3]-cp3XX-cp3XX-android_24_arm64_v8a.whl`
for CPython 3.11, 3.12, 3.13 and 3.14.

## Releases

Sixteen wheels are published at
[`torch-2.15.0-android`](https://github.com/Kash-KLM-001/pytorch4android/releases/tag/torch-2.15.0-android)
— four variants for each supported CPython ABI:

| variant | download (cp314) | installed | content |
|---|---|---|---|
| `torch-2.15.0-cp3XX-...whl` | 63.4 MB | 300 MB | vanilla, one generic ARMv8 library |
| `torch-2.15.0-1-cp3XX-...whl` | 59.0 MB | 254 MB | lite (no `_inductor`/`_dynamo`/`onnx`) |
| `torch-2.15.0-2-cp3XX-...whl` | 129.9 MB | 298 MB after first import | tiered full, self-selects v80/v82/v86 |
| `torch-2.15.0-3-cp3XX-...whl` | 125.5 MB | ~254 MB after first import | tiered lite |

Replace `cp3XX` with the interpreter's ABI tag: `cp311`, `cp312`, `cp313` or
`cp314`. New-ABI wheels differ only in the ABI-specific files, so sizes are
within ~1 MB of the cp314 numbers.

**No cp310 wheel exists:** PyTorch 2.15's `pyproject.toml` says
`requires-python = ">=3.11"`, so 3.10 cannot be supported.

`SHA256SUMS` covers all sixteen assets. The wheels are assembled and uploaded by
[`.github/workflows/publish-release.yml`](.github/workflows/publish-release.yml)
(cp314) and [`.github/workflows/publish-abi.yml`](.github/workflows/publish-abi.yml)
(cp311–cp313), because a 60-130 MB upload from the phone dies at
`uploads.github.com`.

## Install

```bash
python -m venv ~/torch-venv
source ~/torch-venv/bin/activate
pip install dist/torch-2.15.0-cp314-cp314-android_24_arm64_v8a.whl
python -c "import torch; print(torch.__version__, torch.rand(3,3).sum())"
python -m torch_android                # threads, RAM, RSS, recommendation
```

## GPU as an option (default: CPU)

The wheel ships `torch_android.gpu`, an explicit opt-in switch. CPU is always
the default; nothing touches the GPU until you ask.

```python
import torch
from torch_android import gpu

gpu.available()     # True -> this build has the Vulkan backend
gpu.status()        # device, mode, min_n, free RAM, fail counter

gpu.enable()        # opt in  -> device "vulkan"
gpu.disable()       # opt out -> device "cpu" (also wins over the env var)

x = torch.randn(512, 512)
y = gpu.mm(x, x)    # CPU for small k; Vulkan for k >= min_n; CPU on any error
y = gpu.run(lambda t: t.relu(), x)   # pure op, CPU fallback, result on CPU
print(y.device, y.shape)

gpu.benchmark((128, 256, 512))       # one shot per size, refuses n > 1024
```

Environment form (no code change):

```bash
TORCH_ANDROID_GPU=1 python app.py                 # opt in
TORCH_ANDROID_GPU_MIN_N=512 python app.py         # GPU only above k=512
```

Rules built into the module: results always come back on CPU, two consecutive
GPU errors trip a circuit breaker back to CPU, `n` is capped at 1024, and
`disable()` overrides `TORCH_ANDROID_GPU=1`. `benchmark()` requires
`enable()` (or `force=True`).

**Honest performance:** on this device (PowerVR GE8320, 8×A53) the CPU still
wins — measured n=512: CPU 62.7 ms vs Vulkan 89.5 ms. Use the GPU switch for
offloading or for ops where it helps, not on the assumption it is faster here.

## Faster + lighter (2 GB phones, Oppo A3s class)

`torch_android.perf` does the tuning that actually moves numbers on bionic.
Measured on an 8×A53 device (import floor: **203 MB RSS**, **~2.8 GB VmPeak**):

| threads | n=128 | n=256 | n=512 | RSS |
|---:|---:|---:|---:|---:|
| 1 | 1.41 ms | 9.27 ms | 46.30 ms | 207 MB |
| 2 | 2.00 ms | 10.55 ms | 45.63 ms | 207 MB |
| 4 | 1.07 ms | 6.58 ms | 46.90 ms | 207 MB |
| 8 | 0.80 ms | 7.05 ms | 46.28 ms | 207 MB |

Thread count barely changes RSS (and `malloc_trim`/`MALLOC_*` do not exist on
bionic). It changes *speed* by ~15–20% and changes how hard the OS is hit.

`import torch_android` already applies the cheap part (`perf.light()`: threads
by RAM, interop threads 1). The full profile stays explicit:

```python
import torch
from torch_android import perf

perf.setup()       # threads by RAM, no_grad, GPU off  (recommended default)
perf.light()       # only threads + interop (already run by `import`)
perf.lowmem()      # aggressive: 2 threads, no grad, GPU off
perf.info()        # RSS / VmPeak / free RAM / recommended threads
perf.autotune()    # measure 1/2/4/8 threads, keep the fastest (capped on 2 GB)
perf.budget_ok(extra_mb=200)   # is there room for 200 MB more?

with perf.inference():         # inference_mode + freed temporaries
    y = model(x)

w = perf.load("model.pt")      # mmap + weights_only: no duplicate weight copy
```

CLI:

```bash
python -m torch_android               # diagnose
python -m torch_android --lowmem      # apply the 2 GB profile
python -m torch_android --lowmem --tune
```

Environment: `TORCH_ANDROID_THREADS=2`, `TORCH_ANDROID_LOWMEM=1`.

### What this does and does not fix

| Helps | Why |
|---|---|
| `perf.setup()` / `lowmem()` | caps threads, disables autograd bookkeeping, turns GPU off |
| `perf.inference()` | no graph/version counters, temporaries freed |
| `perf.load(..., mmap=True)` | weights page from disk; one copy instead of two |
| float32 + `.contiguous()` | A53 has no fast fp16/fp64; packed BLAS wants contiguous |
| `perf.budget_ok()` | refuse work that would push the OS into LMK |

| Cannot fix by packaging | Reality |
|---|---|
| 203 MB import floor | `libtorch_cpu` is 124 MB; needs a custom minimal build |
| `MALLOC_ARENA_MAX`, `malloc_trim` | glibc-only; bionic uses Scudo/jemalloc, no tuneable |
| GPU on a 2 GB phone | shared with the compositor; keep it off |
| 3 GB virtual reservation | address space only; Android overcommit makes it fine |

### Oppo A3s checklist (2 GB, Android 8.1)

1. **Architecture first:** `getprop ro.product.cpu.abilist` must contain
   `arm64-v8a`, and `uname -m` must be `aarch64`. Some A3s units run a 32-bit
   userspace; an aarch64 wheel cannot load there and nothing can fix that.
2. Android 8.1 = API 27 ≥ the wheel's API 24 floor, so it is allowed; the
   runtime still has to be Termux's bionic **CPython 3.14**.
3. Budget: ~**215 MB** installed (headers stripped from the wheel), ~**205 MB**
   RSS just to import. With ColorOS leaving ~700–900 MB, keep model weights
   under ~50 MB, use `perf.load()` (mmap), and never hold two copies. For
   anything bigger, export to ExecuTorch/ONNX and run it outside CPython.
4. Storage: the wheel is **64.5 MB** (down from 74.7 MB) because `torch/include`
   (57 MB of C++ headers) is dropped by default. `SLIM=0 python3 build.py`
   keeps it.

## What makes it portable

The Termux deb expects `$PREFIX/lib` to exist (`/data/data/com.termux/...`).
This wheel does not:

* every non-system shared library is bundled in `torch/lib/`
  (`libc++_shared`, `libopenblas`, `libprotobuf`, all ~80 `libabsl_*`,
  `libutf8_validity`, `libandroid-execinfo`);
* every ELF has `RUNPATH` rewritten —
  `torch/lib/*.so` → `$ORIGIN`, `torch/_C*.so` → `$ORIGIN/lib`;
* Termux paths inside Python sources are stripped.

Left to the OS on purpose: `libc`, `libm`, `libdl`, `liblog`,
`libvulkan`, `libz`, `libpython3.14` (already loaded by the host
interpreter, so `NEEDED` is satisfied by the running process).

## Backends: what is really in this binary

| Backend | Status | Notes |
|---|---|---|
| CPU | works | OpenBLAS, ARMv8 |
| **Vulkan** | **compiled in** | `torch.is_vulkan_available()`, `device="vulkan"` |
| CUDA / ROCm / XPU / MPS | absent | no GPU libs on Android |
| OpenCL | **does not exist** in torch | never an upstream ATen backend |
| OpenGL / OpenGL ES | **does not exist** in torch | no compute path |

The Vulkan backend is the mobile one (`aten/src/ATen/native/vulkan`):
`libtorch_cpu.so` links `libvulkan.so` and exposes the `Vulkan`
dispatch key. Use it directly, or through the opt-in `torch_android.gpu`
wrapper above:

```python
import torch
print(torch.is_vulkan_available())
x = torch.rand(1024, 1024, device="vulkan")
y = x @ x                      # supported ops only
z = y.to("cpu")                # bring back before numpy()
```

Constraints (real, not fixable by packaging):

* Needs a working Vulkan 1.0/1.1 driver. Android 7.0+ ships the loader
  (`/system/lib64/libvulkan.so`) but the vendor driver quality on old
  Mali/Adreno/PowerVR parts is hit-or-miss.
* Only a subset of ops have Vulkan kernels. Anything unsupported either
  falls back to CPU or raises.
* Device-to-host copies are slow; keep tensors on the GPU between ops.
* `VULKAN_AUTOMATIC_GPU_TRANSFER=1` lets it move inputs automatically.

For general GPU inference on Android, ExecuTorch
(`org.pytorch:executorch-android` + Vulkan delegate) is the supported
path; this wheel is for *Python* on the phone.

## "Any Android IDE" — the honest limit

A wheel is a Python artifact, not an IDE feature. It installs where a
**bionic CPython** with the matching version runs `pip`:

| Runtime | Works? | Why |
|---|---|---|
| Termux / Termux-based editors (Acode, Squircle, any editor that shells out to `python`) | yes | bionic CPython 3.14 → `cp314` wheels |
| Pydroid 3 | cp313 wheel only | its embedded Python 3.13, if it exports/ships `libpython3.13.so` |
| QPython | depends on its Python version | check `sys.version_info[:2]` in its console, then use that ABI |
| Chaquopy (Android Studio plugin) | no | its own CPython + its own wheel repo |
| UserLAnd / Debian PRoot | no | glibc, not bionic |

There is no single binary that satisfies all of them: each runtime embeds
a different CPython build with a different ABI and symbol set. That is why
cp311/cp312/cp313/cp314 wheels are published instead of one. Also, a genuine
`abi3` (cp38+) torch wheel is impossible because PyTorch 2.15 needs Python
≥3.11, uses no `Py_LIMITED_API`, and `torch_python` is pybind11 bound to
non-stable CPython C++ APIs.

## Rebuilt in GitHub Actions (nothing is compiled on the phone)

### `libopenblas.so` — one binary for every ARMv8 phone

[`.github/workflows/openblas.yml`](.github/workflows/openblas.yml) builds
OpenBLAS 0.3.34 for `aarch64-linux-android24` with the NDK:

- `-DDYNAMIC_ARCH=ON`: kernels for ARMV8, Cortex-A53, Cortex-A57, Neoverse-N1,
  ThunderX/ThunderX2T99/ThunderX3T110, TSV110 and EMAG8180 in one `.so`,
  selected at runtime. On the A3s `openblas_get_corename()` reports
  `cortexa53`; on a Cortex-A76 phone it picks the Neoverse kernel.
- `-DC_LAPACK=ON`: LAPACK/LAPACKE from OpenBLAS' f2c-translated **C**
  sources, so no Fortran cross compiler is required. The result exports 2605
  `LAPACKE_` symbols — the same count as the bundled library — including the
  `sgesdd_`, `sgetrf_`, `dpotrf_`, `dorgqr_`, `sgeqrf_`, `ssyevd_`, `sgemm_`,
  `dgemm_` and `sgemv_` entries `libtorch_cpu.so` imports.
- `-O3 -fno-semantic-interposition`, `NO_AFFINITY`, `USE_LOCKING`, then
  `llvm-strip`.

Measured on the Oppo A3s (MT6765, 4 threads, best of 7, `torch.float32`):

| matmul | bundled (generic ARMV8) | a53-only build | dynamic build |
|---|---|---|---|
| 128² | 1.24 ms | 0.82 ms | 0.65 ms |
| 256² | 6.15 ms | 4.16 ms | 4.19 ms |
| 512² | 44.7 ms | 29.8 ms | 29.7 ms |
| 1024² | 346 ms | 229 ms | 226 ms |

About **1.5× faster** on this SoC, with Cholesky/SVD/QR still correct. The
a53-only build is 10.1 MB (the bundled one is 10.3 MB); the dynamic build is
17.9 MB and matches it on this phone while staying tuned on other cores.

```bash
# download the artifact "openblas-android-arm64-dynamic" from the Actions run
python tools/install_openblas.py ~/Download/libopenblas.so
python tools/bench_openblas.py          # compare
python tools/install_openblas.py --restore
```

The old file is kept as `libopenblas.so.orig`. The SONAME and symbol set are
unchanged, so `libtorch_cpu.so` is not rebuilt for the swap.

### PyTorch itself

[`.github/workflows/torch-rebuild.yml`](.github/workflows/torch-rebuild.yml)
(`workflow_dispatch`) compiles all of PyTorch 2.15.0 for Android inside
Termux's package-builder container — the same NDK r30 + Termux sysroot +
`ANDROID_NO_TERMUX` patches that produced the shipped wheel — and repacks the
result into a wheel:

| input | meaning |
|---|---|
| `py=3.14` | CPython ABI to build against (3.14, 3.13, 3.12, 3.11) |
| `tune=vanilla` | exact Termux flags (reproducible rebuild of the wheel) |
| `tune=tuned` | `-O3`, `-march=armv8-a+simd` (v8.0 baseline, faster than `-Oz`) |
| `tune=v82` | `-O3 -march=armv8.2-a+dotprod+fp16` |
| `tune=v86` | `-O3 -march=armv8.6-a+dotprod+fp16+i8mm+bf16` |
| `openblas=dynamic` | bundle the all-phones libopenblas above |

For `py≠3.14` the workflow first swaps in the matching historical
`packages/python` recipe (and builds it plus numpy for the target), so the whole
Termux crossenv — host Python, `TERMUX_PYTHON_HOME`, wheel postinstall — is
retargeted at that ABI. numpy is pinned to 2.3.5 for 3.11 because 2.5.5 requires
Python ≥3.12.

The three tune variants are ABI-identical: same source, same feature switches,
only `-march` differs, so their `libtorch_cpu.so` files are interchangeable.

They are also CPython-independent: the libraries list `libpython3.14.so` as
`NEEDED` but resolve **zero** CPython symbols (`nm -D -u` and the relocation
table only show C++ names containing "Py"). So the three 3.14 tier libraries
are reused for every ABI after `patchelf --remove-needed libpython3.14.so`,
which is why each new ABI needs one torch build, not four.

It uploads `torch-2.15.0-*.whl`, `libtorch_cpu.so` and `libopenblas.so`.

### One wheel, three CPU tiers (self-selecting)

`pip` has no CPU-feature tag: a wheel can be tagged `android_24_arm64_v8a`
but not "armv8.2 with dotprod". So per-tier wheels cannot be picked by pip.
Instead, one wheel carries one compressed zip per tier and no unpacked
library:

```
torch/lib/tiers/v80.zip            ARMv8.0 baseline (A53/A57/A72/A73)
torch/lib/tiers/v82.zip            ARMv8.2 +dotprod +fp16
torch/lib/tiers/v86.zip            ARMv8.6 +dotprod +fp16 +i8mm +bf16
torch/lib/tiers/index.json         sha256 of each tier
torch/_cpu_select.py               first-import selector
```

There is no unpacked `libtorch_cpu.so` in the wheel: one of the three zips is
extracted to `torch/lib/libtorch_cpu.so` on first import, so the download and
the final install only ever hold one built library.

On the first `import torch`, `_cpu_select.activate()` intersects the
`Features:` lines of every core in `/proc/cpuinfo` (so a big-core-only
instruction can never SIGILL on a little core), picks the highest supported
tier, streams that zip to `torch/lib/libtorch_cpu.so`, verifies its sha256,
and records the choice in `torch/lib/.cpu_tier`. After `torch._C` has loaded,
`prune()` deletes all three zips. Site-packages must be writable; if it is
read-only the import fails with a clear message instead of loading the wrong
instruction set.

The vendor name is irrelevant: Qualcomm, MediaTek/Helio, Exynos and Tensor all
use ARM cores, and the split is by instruction set, not by brand.

| wheel | download | installed, first import | after prune |
|---|---|---|---|
| full, single tier | 63.4 MB | 300 MB | 300 MB |
| full, 3 tiers | 130.9 MB | 283 MB, ~402 MB while extracting | 300 MB |
| lite, 3 tiers | 126.7 MB | 237 MB, ~356 MB while extracting | ~254 MB |

Lite drops `torch/_inductor`, `torch/_dynamo` and `torch/onnx`
(`torch.compile` and ONNX export stop working). Add `--no-cache-dir` to pip to
avoid also keeping the 131 MB wheel in `~/.cache/pip`.

```bash
# assemble from three CI artifacts, then install normally
python tools/make_tiered_wheel.py torch-...-vanilla.whl \
    --tier v82=libtorch_cpu-v82.so --tier v86=libtorch_cpu-v86.so \
    -o torch-2.15.0-tiered.whl
python tools/slim_wheel.py torch-2.15.0-tiered.whl   # optional lite
```

Caveat: the wheel is `cp314` and needs `libpython3.14.so`. Termux ships 3.14,
so it works on any arm64 Android 7+ phone there. Pydroid 3 and QPython ship
older CPython (3.11/3.12) and their sandboxes do not load native libraries
from app storage, so they cannot use this wheel until they ship 3.14.

## Repo layout and native builds

```
build.py                  repack the Termux torch deb -> pip wheel
extra/torch_android/      Python add-ons shipped in the wheel (gpu, perf, CLI)
c/glesmm.c                OpenGL ES 3.1 compute matmul, CPython extension
c/gpu_math.py             safe Python wrapper (resident buffers, budget, chunking)
c/Makefile                host + Android NDK builds
ci/fetch_termux_python.sh fetch Termux CPython 3.14 headers + libpython for the NDK build
ci/openblas/              OpenBLAS 0.3.34 for Android (DYNAMIC_ARCH + C LAPACK)
ci/termux/                recipe tuning for the full torch rebuild
tools/                    benchmarks, libopenblas installer, memory probes
.github/workflows/        native module, openblas, full torch rebuild
```

Build the native module:

```bash
make -C c host        # _gles.so for the current machine
./ci/fetch_termux_python.sh
ANDROID_NDK_HOME=/path/to/ndk make -C c android
```

The Android artifact is
`c/_gles.cpython-314-aarch64-linux-android.so` (API 24+). It needs
`libpython3.14.so` at link time because the Android linker does not export
CPython's symbols to a dlopen'd extension; at runtime the host interpreter
already provides it, so it is not bundled.

The **wheel** itself is not built in CI: `build.py` needs the Termux
`python-torch` payload (266 MB) plus the Termux dependency debs, so it is run
locally with `REUSE=1 python3 build.py`. CI compiles and tests the native
code and the Python package.

Licensing: this repo's scripts are MIT (see `LICENSE`). The repacked wheel
contains PyTorch (BSD-3-Clause) and Termux-built dependencies under their own
licenses; nothing is recompiled, only repackaged.

## License & Attribution

The wheel redistributes binaries built from Termux's `python-torch` package
(PyTorch 2.15.0, aarch64 Android bionic API 24+). Those binaries are licensed
under PyTorch's **BSD 3-Clause License** (see `LICENSE` Section B and
`THIRD-PARTY-NOTICES.txt`). The packaging scripts, CI workflows, tools, and
documentation in this repository are licensed under the **MIT License**
(see `LICENSE` Section A).

Bundled shared libraries and their licenses:

| Library | License |
|---------|---------|
| PyTorch (`libtorch_cpu.so`, `libc10.so`, `libtorch_python.so`, …) | BSD 3-Clause |
| OpenBLAS (`libopenblas.so`) | BSD-style |
| LLVM libc++ (`libc++_shared.so`) | Apache-2.0 WITH LLVM-exception |
| Protocol Buffers (`libprotobuf.so`) | BSD 3-Clause |
| Abseil C++ (`libabsl_*.so`) | Apache-2.0 |
| libandroid-execinfo (`libandroid-execinfo.so`) | BSD 3-Clause |

**Disclaimer:** This project is **not affiliated with or endorsed by Meta,
Platform Technologies, Inc., PyTorch, or Termux**. PyTorch is a trademark of
Meta Platforms, Inc. Termux is maintained by the Termux project. This project
merely repackages Termux's `python-torch` binaries into a pip-installable
wheel for Android aarch64.

See `LICENSE` for full license texts and `THIRD-PARTY-NOTICES.txt` for
complete third-party copyright and attribution notices.

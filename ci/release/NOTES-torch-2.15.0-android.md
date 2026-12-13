PyTorch **2.15.0** compiled from source for **aarch64 Android (bionic, API 24+)**, built entirely in GitHub Actions. No compilation on the phone.

Wheels are published for **CPython 3.11, 3.12, 3.13 and 3.14**. Install the one
that matches the interpreter you run:

```bash
python -c "import sys; print(sys.version_info[:2])"
```

Termux currently ships CPython 3.14 (`pkg install python`), so Termux users want
the `cp314` wheels. Pydroid 3 / QPython embed older CPython; match their console
output (`cp311`, `cp312` or `cp313`).

> **CPython 3.10 is not supported and no cp310 wheel exists.** PyTorch 2.15
> declares `requires-python = ">=3.11"` upstream
> ([`pyproject.toml`](https://github.com/pytorch/pytorch/blob/v2.15.0/pyproject.toml)),
> so 3.10 was already dropped before this release. The oldest possible wheel is
> `cp311`.

## Assets

All wheels share one naming scheme; only the ABI tag and the leading build tag
differ:

```
torch-2.15.0-[-1-|-2-|-3-]cp3XX-cp3XX-android_24_arm64_v8a.whl
               ^^  ^^  ^^
               |   |   +-- 3: tiered lite
               |   +------ 2: tiered full
               +---------- 1: lite (none: plain full)
```

| variant | cp311 | cp312 | cp313 | cp314 | installed |
|---|---|---|---|---|---|
| full | ✔ | ✔ | ✔ | 63.4 MB | 300 MB |
| lite | ✔ | ✔ | ✔ | 59.0 MB | 254 MB |
| tiered full | ✔ | ✔ | ✔ | 129.9 MB | 300 MB after first import |
| tiered lite | ✔ | ✔ | ✔ | 125.5 MB | ~254 MB after first import |

cp314's plain wheel uses the exact Termux flags; the cp311–cp313 plain wheels
use the tuned v8.0 build (`-O3`, slightly faster).

The new-ABI wheels are the same files except for the ABI-specific
`torch/_C*.so`, `libtorch_python.so` and `torch/lib/libpython*` reference, so
their sizes are within about 1 MB of the cp314 numbers above. `SHA256SUMS`
covers all sixteen assets.

Lite disables `torch.compile` and ONNX export only; `import torch`, training,
JIT, autograd, `torch.distributed` and `torch.testing` keep working.

## Install

```bash
pkg install python ninja cmake
python -m pip install --no-deps --no-cache-dir ./torch-2.15.0....whl
python -m pip install typing_extensions
python -c "import torch; print(torch.__version__)"
```

`--no-deps` is required because no Android wheels exist for the dependencies;
`typing_extensions` is a pure-Python wheel and installs normally. Use
`--no-cache-dir` so pip does not keep a second copy of the wheel.

## CPU tiers (tiered wheels)

The tiered wheels contain one zip per ARM ISA level and **no** unpacked
`libtorch_cpu.so`:

```
torch/lib/tiers/v80.zip   ARMv8.0                     Cortex-A53/A57/A72/A73
torch/lib/tiers/v82.zip   ARMv8.2 +dotprod +fp16      A55/A75/A76/A77/A78, Kryo 385+
torch/lib/tiers/v86.zip   ARMv8.6 +dotprod +fp16 +i8mm +bf16   X1+/A710+, Snapdragon 8 Gen 1+
torch/lib/tiers/index.json  sha256 of each tier
torch/_cpu_select.py        first-import selector
```

On the first `import torch`, `torch/_cpu_select.py` intersects the `Features:`
lines of **every** core (so a big-core-only instruction can never SIGILL on a
little core), extracts the matching zip to `torch/lib/libtorch_cpu.so`,
verifies its sha256, then deletes all three zips. Site-packages must be
writable. `TORCH_CPU_TIER=v80|v82|v86` overrides the detection;
`TORCH_KEEP_TIERS=1` keeps the zips.

Storage, tiered full wheel: ~131 MB download, 281 MB before first import,
~400 MB peak while extracting, 298 MB after prune.

Vendor (Qualcomm, MediaTek/Helio, Exynos, Tensor) does not matter: they all use
ARM cores, so the split is by instruction set, not brand. The v8.2/v8.6
libraries could not be benchmarked on real v8.2/v8.6 hardware, but they are
only selected when the CPU reports every required feature on every core.

## BLAS

The bundled `libopenblas.so` is OpenBLAS 0.3.34 built with `DYNAMIC_ARCH=1`
(ARMV8, CORTEXA53, CORTEXA57, NEOVERSEN1, THUNDERX, TSV110, ...) and picks the
kernel at runtime: ~1.5x faster matmul than the generic build on a Cortex-A53
(512²: 44.7 -> 29.7 ms, 1024²: 346 -> 226 ms). LAPACK is the C implementation
(`-DC_LAPACK=ON`), no Fortran runtime is needed.

All bundled libraries have 16 KB-aligned LOAD segments, so they also work on
Android 15+ devices with 16 KB pages.

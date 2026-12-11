# ExecuTorch on Android — what actually works

## Why it cannot be added to the torch wheel

Evidence from the real artifacts (`org.pytorch:executorch-android:1.5.1`):

```
libexecutorch.so: ELF aarch64, for Android 26, NDK r28c, STRIPPED
exported dynamic symbols: 12
  JNI_OnLoad
  Java_org_pytorch_executorch_extension_asr_AsrModule_native*
  Java_org_pytorch_executorch_extension_image_ImageProcessor_native*
exported C++ symbols: 0
NEEDED: libfbjni.so, libjnigraphics.so, liblog.so, libm.so, libdl.so, libc.so
```

* **0 callable C/C++ symbols.** Everything useful is inside a stripped
  binary and reached through JNI entry points. `ctypes` cannot call it.
  You need a JVM (Java/Kotlin), because `NEEDED libfbjni.so` means the
  runtime is bound to Android's Java Native Interface.
* **It is a separate runtime, not a torch backend.** It executes `.pte`
  programs with its own tensor type. There is no `torch.device("executorch")`.
* **The pip package is the export side**, and it ships only
  `manylinux_2_28` (glibc) cp311–cp313 wheels. No bionic Android build, no
  cp314. `pip install executorch` fails on Termux.
* **API level:** the `.so` is marked `for Android 26` (AAR manifest says
  minSdk 23). Treat Android 8.0+ as the safe floor.

## Part 1 — export the model (desktop or GitHub Codespace, NOT the phone)

```bash
pip install torch executorch
```

```python
# export_pte.py
import torch
from torch.export import export
from executorch.exir import to_edge
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(16, 8)
    def forward(self, x):
        return torch.relu(self.fc(x))

m = M().eval()
ep = export(m, (torch.randn(1, 16),))
edge = to_edge(ep).to_backend(XnnpackPartitioner())      # CPU/XNNPACK
# Vulkan flavor: swap in VulkanPartitioner (needs the -vulkan runtime)
pte = edge.to_executorch()
open("model.pte", "wb").write(pte.buffer)
print("wrote model.pte", len(pte.buffer))
```

## Part 2 — run it on the phone (Android app, Kotlin)

`app/build.gradle.kts`:

```kotlin
android {
    defaultConfig { minSdk = 26 }        // NOT 24
}
dependencies {
    implementation("org.pytorch:executorch-android:1.5.1")
    // GPU path instead:
    // implementation("org.pytorch:executorch-android-vulkan:1.5.1")
}
```

`MainActivity.kt`:

```kotlin
import org.pytorch.executorch.Module
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Tensor

val module = Module.load(assets.open("model.pte").readBytes())
val out = module.forward(EValue.from(Tensor.fromBlob(floatArrayOf(/* 16 floats */), longArrayOf(1, 16))))
val y = out[0].toTensor().dataAsFloatArray
module.close()
```

Copy `model.pte` into `app/src/main/assets/`.

## Part 3 — is there any Python route on the phone?

No, for this artifact. The only Python-side option would be building
ExecuTorch yourself from source with a custom C++ shim + ctypes binding,
targeting API 24, using the `executorch` repo headers at the matching tag.
That is a multi-day native build on a phone, produces an unstable ABI, and
still would not be part of `torch`.

## Practical decision

| Goal | Path |
|---|---|
| Python + numpy/torch on device, CPU | this wheel (works) |
| Python + GPU ops that exist | this wheel, `device="vulkan"` (works, slower than CPU here) |
| NPU/GPU delegates, best mobile perf | ExecuTorch AAR in an Android app, minSdk 26 |
| Android 7.0 (API 24) + delegates | build ExecuTorch from source yourself, or ONNX Runtime Mobile (minSdk 21) |

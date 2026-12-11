"""
torch_android — small add-ons shipped alongside the repacked torch wheel.

    import torch
    from torch_android import perf, gpu

    perf.setup()      # CPU profile: threads by RAM, no grad, GPU off
    perf.info()
    perf.autotune()   # measure 1/2/4/8 threads, keep the fastest

    gpu.enable()      # opt in to Vulkan; CPU is the default
    gpu.status()

CLI:  python -m torch_android [--lowmem] [--tune] [--json]
"""
from . import gpu, perf

# Cheap, safe tuning on import: thread count by RAM + interop=1.  Full profile
# (no_grad, GPU off) stays explicit in perf.setup()/_lowmem.
try:
    _light = perf.light()
except Exception:                             # noqa: BLE001  (never break import)
    _light = {}

__all__ = ["gpu", "perf"]
__version__ = "0.2.0"

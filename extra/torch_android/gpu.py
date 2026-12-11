"""
torch_android — optional GPU (Vulkan) switch for this repacked torch wheel.

Default is CPU. Nothing touches the GPU unless you explicitly opt in:

    import torch
    from torch_android import gpu

    gpu.available()       # True if this torch build has a Vulkan backend
    gpu.enable()          # opt in   -> gpu.device() == "vulkan"
    gpu.disable()         # opt out  -> gpu.device() == "cpu"  (wins over env)

    x = gpu.to(torch.randn(512, 512))    # honours the switch, falls back
    y = gpu.mm(x, x)                     # CPU for small k, GPU otherwise
    y = gpu.run(lambda t: t.relu(), x)   # any pure op, CPU fallback
    gpu.status()

Environment:
    TORCH_ANDROID_GPU=1        opt in without calling enable()
    TORCH_ANDROID_GPU_MIN_N=512  smallest reduction dim sent to the GPU

Design rules, learned from crashing this phone:
  * The GPU shares memory + bandwidth with the display compositor, so this is
    opt-in, sized, and every path falls back to CPU.
  * GPU results are always brought back with .cpu(); nothing leaks a Vulkan
    tensor into code that assumes CPU.
  * Repeated GPU failures trip a circuit breaker and switch us back to CPU
    instead of paying a failed GPU attempt on every call.
"""
from __future__ import annotations

import os
import threading
import time

import torch

__all__ = [
    "available", "enable", "disable", "auto", "enabled", "device",
    "to", "cpu", "mm", "run", "status", "benchmark",
]

_DEFAULT_MIN_N = 256          # below this the CPU wins on this class of device
_MAX_MIN_N = 1024             # nothing above this is safe to dispatch here

_lock = threading.RLock()
# mode: None -> follow TORCH_ANDROID_GPU, True -> forced on, False -> forced off
_state = {"mode": None, "reason": None, "fails": 0, "checked": False,
          "avail": None}


def _flag_from_env() -> bool:
    return os.environ.get("TORCH_ANDROID_GPU", "").strip().lower() in (
        "1", "true", "yes", "on")


def available(refresh: bool = False) -> bool:
    """True if this torch build can actually use a Vulkan device.

    The answer is cached after the first successful probe; pass refresh=True
    to re-probe (e.g. after the driver recovered).
    """
    with _lock:
        if _state["avail"] is not None and not refresh:
            return bool(_state["avail"])
        ok = False
        reason = None
        try:
            probe = getattr(torch, "is_vulkan_available", None)
            if probe is None:
                reason = "this torch build has no Vulkan backend"
            else:
                ok = bool(probe())
                if not ok:
                    reason = "torch.is_vulkan_available() is False"
        except Exception as e:                      # noqa: BLE001
            reason = f"Vulkan probe failed: {type(e).__name__}: {e}"
        _state["avail"] = ok
        _state["checked"] = True
        if reason:
            _state["reason"] = reason
        return ok


def enable() -> bool:
    """Force the GPU on. Returns True if a Vulkan device is usable."""
    with _lock:
        ok = available()
        _state["mode"] = True if ok else False
        _state["fails"] = 0
        if not ok and not _state["reason"]:
            _state["reason"] = "Vulkan not available"
        return ok


def disable() -> None:
    """Force the GPU off. This also overrides TORCH_ANDROID_GPU=1."""
    with _lock:
        _state["mode"] = False
        _state["fails"] = 0


def auto() -> None:
    """Clear the manual override; follow TORCH_ANDROID_GPU again."""
    with _lock:
        _state["mode"] = None
        _state["fails"] = 0


def enabled() -> bool:
    with _lock:
        mode = _state["mode"]
        if mode is False:
            return False
        if mode is None and not _flag_from_env():
            return False
        return available()


def device() -> str:
    """The device string to use right now: 'vulkan' or 'cpu'."""
    return "vulkan" if enabled() else "cpu"


def _min_n() -> int:
    try:
        n = int(os.environ.get("TORCH_ANDROID_GPU_MIN_N", _DEFAULT_MIN_N))
    except (TypeError, ValueError):
        return _DEFAULT_MIN_N
    return max(1, min(n, _MAX_MIN_N))


def _trip(reason: str) -> None:
    """Circuit breaker: after repeated GPU errors, stop trying."""
    with _lock:
        _state["fails"] += 1
        _state["reason"] = reason
        if _state["fails"] >= 2:
            _state["mode"] = False


def _ok() -> None:
    with _lock:
        _state["fails"] = 0


def cpu(x):
    """Bring anything back to CPU (safe on already-CPU tensors)."""
    return x.cpu() if isinstance(x, torch.Tensor) else x


def _as_tensor(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def to(x, dtype=None):
    """Move a tensor to the selected device, falling back to CPU quietly.

    Note: a silent CPU fallback is intentional here — on a phone a wrong
    device choice must not kill the process. Check .device if you care.
    """
    t = _as_tensor(x)
    if dtype is not None:
        t = t.to(dtype)
    if not enabled():
        return t.cpu()
    try:
        out = t.to("vulkan")
        _ok()
        return out
    except Exception as e:                          # noqa: BLE001
        _trip(f"to('vulkan') failed: {type(e).__name__}: {e}")
        return t.cpu()


def _matmul_shape_ok(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dim() == 0 or b.dim() == 0:
        return False
    return a.shape[-1] == b.shape[-2] if b.dim() > 1 else a.shape[-1] == b.shape[0]


def mm(a, b):
    """Matmul that picks the backend by reduction size and falls back on error.

    Returns a CPU tensor in every case.
    """
    a = _as_tensor(a)
    b = _as_tensor(b)
    if not enabled() or not _matmul_shape_ok(a, b):
        return a.cpu() @ b.cpu()
    k = a.shape[-1]
    if k < _min_n():
        return a.cpu() @ b.cpu()
    try:
        out = (a.to("vulkan") @ b.to("vulkan")).cpu()   # readback = sync
        _ok()
        return out
    except Exception as e:                              # noqa: BLE001
        _trip(f"matmul on vulkan failed: {type(e).__name__}: {e}")
        return a.cpu() @ b.cpu()


def _map_tensors(obj, fn):
    """Apply fn to tensors in args/kwargs (shallow: tuple/list/dict supported)."""
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_map_tensors(v, fn) for v in obj)
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    return obj


def run(fn, *args, **kwargs):
    """Run a *pure* op under the current device, retrying once on CPU.

    Tensors inside args/kwargs (including nested dicts/lists) are moved. The
    result is returned on CPU. fn must not mutate its inputs: on GPU failure it
    is re-run on the original CPU copies, so side effects are not replayed
    twice for a pure function.
    """
    if not enabled():
        return cpu(fn(*args, **kwargs))

    cpu_args = tuple(_map_tensors(a, cpu) for a in args)
    cpu_kwargs = {k: _map_tensors(v, cpu) for k, v in kwargs.items()}
    try:
        out = fn(*[_map_tensors(a, to) for a in args],
                 **{k: _map_tensors(v, to) for k, v in kwargs.items()})
        _ok()
        return cpu(out)
    except Exception as e:                              # noqa: BLE001
        _trip(f"op failed on vulkan: {type(e).__name__}: {e}")
        return cpu(fn(*cpu_args, **cpu_kwargs))         # retry from clean copies


def _meminfo() -> dict:
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key, _, rest = line.partition(":")
                out[key] = int(rest.split()[0]) * 1024
    except OSError:
        pass
    return out


def status() -> dict:
    """Read-only snapshot of the switch. Does NOT allocate or enable anything."""
    with _lock:
        return {
            "enabled": enabled(),
            "mode": {None: "env", True: "on", False: "off"}[_state["mode"]],
            "device": "vulkan" if enabled() else "cpu",
            "available": bool(_state["avail"]),
            "reason": _state["reason"],
            "min_n": _min_n(),
            "gpu_failures": _state["fails"],
            "mem_available_mb": _meminfo().get("MemAvailable", 0) // 1024 or None,
            "mem_total_mb": _meminfo().get("MemTotal", 0) // 1024 or None,
        }


def benchmark(sizes=(128, 256, 512), iters: int = 1, force: bool = False):
    """Compare CPU vs Vulkan. Refuses n > 1024 (compositor/OOM risk).

    Only runs when the GPU is enabled (or force=True). One iteration per size,
    with a real GPU warm-up first so init cost is not counted.
    """
    if not force and not enabled():
        raise RuntimeError("GPU is off; call gpu.enable() first (or force=True)")
    for n in sizes:
        if n > _MAX_MIN_N:
            raise ValueError(f"refusing n={n} > {_MAX_MIN_N} on a phone "
                             "(GPU memory is shared with the UI)")
    rows = []
    for n in sizes:
        a = torch.rand(n, n)
        b = torch.rand(n, n)
        a @ b                                            # CPU warm-up
        t = time.perf_counter(); a @ b; cpu_ms = (time.perf_counter() - t) * 1e3
        gpu_ms = None
        if available():
            try:
                av, bv = a.to("vulkan"), b.to("vulkan")
                (av @ bv).cpu()                          # compile pipelines
                best = None
                for _ in range(max(1, iters)):
                    t = time.perf_counter()
                    (av @ bv).cpu()                      # includes sync+readback
                    dt = (time.perf_counter() - t) * 1e3
                    best = dt if best is None else min(best, dt)
                gpu_ms = best
                del av, bv
            except Exception:                            # noqa: BLE001
                gpu_ms = None
        rows.append({"n": n, "cpu_ms": round(cpu_ms, 2),
                     "vulkan_ms": round(gpu_ms, 2) if gpu_ms else None})
        del a, b
        time.sleep(0.2)                                  # let the UI breathe
    return rows

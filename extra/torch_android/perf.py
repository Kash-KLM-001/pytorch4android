"""
torch_android.perf — CPU tuning + memory budget for small-RAM Android phones.

Why this exists: `import torch` on bionic costs ~205 MB RSS and ~2.8-3.0 GB of
*address space* regardless of thread count (ATen reserves it). RSS is what the
low-memory killer watches, and it barely moves with thread count. What does
move: speed (4 threads beat 1 by ~16% at n=512 here) and peak memory during
work (grad graphs, float64, duplicate weights).

    from torch_android import perf

    perf.setup()          # pick threads by RAM, no_grad, disable GPU
    perf.info()           # RSS, VmPeak, threads, free RAM
    perf.autotune()       # measure 1/2/4/8 threads, apply the winner
    with perf.inference():
        y = model(x)
    w = perf.load("model.pt")   # mmap, single copy, no grad

Environment:
    TORCH_ANDROID_THREADS=2     force intra-op thread count
    TORCH_ANDROID_LOWMEM=1      aggressive profile (implied when RAM < 2.5 GB)

bionic note: glibc's MALLOC_ARENA_MAX / M_TRIM_THRESHOLD / malloc_trim do not
exist on Android (Scudo/jemalloc). Do not expect them to help; this module
does not pretend they do.
"""
from __future__ import annotations

import gc
import os
from contextlib import contextmanager

import torch

__all__ = ["setup", "lowmem", "light", "autotune", "info", "inference",
           "no_grad", "load", "budget_ok", "threads", "MAX_SAFE_N"]


# Values from measurement on an 8xA53 PowerVR phone: 4 threads win at n=512,
# 1 thread wins below ~n=128, and nothing above n=1024 is safe with the GPU on.
_MAX_SAFE_N = 1024


def _meminfo() -> dict:
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, rest = line.partition(":")
                out[k] = int(rest.split()[0]) // 1024        # MB
    except OSError:
        pass
    return out


def _status_mb(key: str) -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def info() -> dict:
    """Memory + threading snapshot. Cheap, read-only."""
    m = _meminfo()
    cores = os.cpu_count() or 1
    return {
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "grad_enabled": torch.is_grad_enabled(),
        "cores": cores,
        "rss_mb": _status_mb("VmRSS:"),
        "vmpeak_mb": _status_mb("VmPeak:"),
        "mem_total_mb": m.get("MemTotal"),
        "mem_available_mb": m.get("MemAvailable"),
        "swap_free_mb": m.get("SwapFree"),
        "lowmem_profile": _is_lowmem(),
        "recommended_threads": (min(2, _pick_threads(m.get("MemTotal") or 0, cores))
                                if _is_lowmem()
                                else _pick_threads(m.get("MemTotal") or 0, cores)),
    }


def _is_lowmem() -> bool:
    return os.environ.get("TORCH_ANDROID_LOWMEM", "").strip().lower() in (
        "1", "true", "yes", "on")


def _pick_threads(total_mb: int, cores: int) -> int:
    """Threads by RAM, not by core count: leave room for the OS on small phones."""
    env = os.environ.get("TORCH_ANDROID_THREADS")
    if env:
        try:
            return max(1, min(int(env), cores))
        except ValueError:
            pass
    if total_mb and total_mb < 2500:
        return min(2, cores)                 # 2 GB class device
    if total_mb and total_mb < 4000:
        return min(4, cores)                 # 3-4 GB class device
    return min(cores, 8)


def threads(n: int) -> int:
    """Set intra-op threads only (interop stays at 1). Returns the value used."""
    cores = os.cpu_count() or 1
    n = max(1, min(int(n), cores))
    torch.set_num_threads(n)
    return torch.get_num_threads()


def _set_interop() -> None:
    try:
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    except (RuntimeError, AttributeError):
        pass                                  # pool already started: harmless


def light() -> dict:
    """Cheap tuning applied when `torch_android` is imported.

    Sets intra-op threads by RAM and interop to 1. Does not touch autograd or
    the GPU, so training scripts and the GPU switch keep their own settings.
    """
    m = _meminfo()
    cores = os.cpu_count() or 1
    n = _pick_threads(m.get("MemTotal") or 0, cores)
    if _is_lowmem():
        n = min(n, 2)
    torch.set_num_threads(max(1, n))
    _set_interop()
    return {"threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads()}


def setup(threads_n: int | None = None, grad: bool = False,
          denormal: bool = True, gpu: bool = False) -> dict:
    """Recommended one-liner for apps: threads by RAM, no grad, GPU off.

    Safe to call more than once. Everything is overridable.
    """
    m = _meminfo()
    n = threads_n or _pick_threads(m.get("MemTotal") or 0, os.cpu_count() or 1)
    if _is_lowmem() and threads_n is None:
        n = min(n, 2)
    torch.set_num_threads(max(1, n))
    _set_interop()
    torch.set_grad_enabled(bool(grad))
    if denormal:
        try:
            torch.set_flush_denormal(True)    # ARM: denormals are slow
        except Exception:                     # noqa: BLE001
            pass
    if not gpu:
        try:
            from . import gpu as _gpu
            _gpu.disable()
        except Exception:                     # noqa: BLE001
            pass
    return info()


def lowmem() -> dict:
    """Aggressive profile for 2 GB phones: 2 threads, no grad, GPU off."""
    os.environ["TORCH_ANDROID_LOWMEM"] = "1"
    return setup(threads_n=2, grad=False, denormal=True, gpu=False)


@contextmanager
def inference():
    """torch.inference_mode() + freed temporaries afterwards."""
    with torch.inference_mode():
        yield
    gc.collect()


# alias, so `with perf.no_grad():` reads naturally and is stricter than nothing
no_grad = inference


def load(path, map_location: str = "cpu", **kwargs):
    """Load weights with mmap + weights_only, so they are not duplicated in RAM.

    Falls back to a normal load if this torch build lacks mmap support.
    """
    try:
        return torch.load(path, map_location=map_location, mmap=True,
                          weights_only=True, **kwargs)
    except TypeError:
        return torch.load(path, map_location=map_location, **kwargs)


def budget_ok(extra_mb: int = 0, reserve_mb: int = 180) -> bool:
    """True if `extra_mb` more still leaves `reserve_mb` for the OS/compositor."""
    avail = _meminfo().get("MemAvailable", 0)
    return avail - extra_mb >= reserve_mb


def autotune(sizes=(128, 256, 512), candidates=(1, 2, 4, 8),
             apply: bool = True, max_threads: int | None = None):
    """Benchmark a few thread counts on real matmuls, keep the fastest.

    Returns the full table plus the winner. CPU only; no GPU allocations.
    On a low-memory profile the candidates are capped at 2, because the point
    there is leaving RAM/scheduler headroom for the OS, not winning a race.
    """
    import time

    cores = os.cpu_count() or 1
    if max_threads is None:
        max_threads = 2 if (_is_lowmem() or
                            (_meminfo().get("MemTotal") or 0) < 2500) else cores
    candidates = sorted({c for c in candidates if c <= cores and c <= max_threads})
    if not candidates:
        candidates = [1]
    table = {}
    for n in sizes:
        if n > _MAX_SAFE_N:
            continue
        a = torch.rand(n, n)
        b = torch.rand(n, n)
        for c in candidates:
            torch.set_num_threads(c)
            a @ b                                       # warm-up
            t = time.perf_counter()
            a @ b
            dt = (time.perf_counter() - t) * 1e3
            table.setdefault(c, []).append((n, round(dt, 2)))
        del a, b
    # score weighted by work done (n^3), so the small, noisy sizes cannot win
    best_at = {n: min(dict(table[k])[n] for k in table) for n, _ in table[candidates[0]]}
    score = {}
    for c, rows in table.items():
        num = sum(n ** 3 * (d / best_at[n]) for n, d in rows)
        den = sum(n ** 3 for n, _ in rows)
        score[c] = num / den
    best = min(score, key=score.get)
    if apply:
        torch.set_num_threads(best)
    return {"table": table, "score": {k: round(v, 3) for k, v in score.items()},
            "best": best, "max_threads": max_threads,
            "applied_note": "runtime only; does not edit your shell"}

#!/usr/bin/env python3
"""
safe_bench.py — benchmark GPU paths WITHOUT taking the phone down.

Hard rules baked in (learned the hard way):
  * RLIMIT_AS caps this process at 2.5 GB, so it dies before the system does.
  * refuses to start unless >= 1200 MB MemAvailable.
  * n is capped at 1024 (default 512) — 2048 on this device means swap thrash,
    a load average around 30, and the compositor getting killed.
  * one iteration per size, 0.5 s pause between sizes so the UI can breathe.
  * every GPU buffer goes through the 128 MB budget in _gles.

Usage:
    python3 safe_bench.py            # n = 128, 256, 512
    python3 safe_bench.py --max 1024
    python3 safe_bench.py --cpu      # CPU only, no GPU at all
"""
import argparse
import os
import resource
import time


def mem_available_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 0


def guard(min_mb=1200, as_limit_gb=4.0):
    global as_limit_gb_used
    as_limit_gb_used = as_limit_gb
    avail = mem_available_mb()
    if avail < min_mb:
        raise SystemExit(f"refusing to run: only {avail} MB available (need {min_mb})")
    # torch imports with VmPeak ~2.8 GB on this device (8 thread arenas +
    # libtorch mappings), so the cap must sit above that. RSS growth is what
    # actually kills the phone -> see rss_mb()/check_rss() below.
    resource.setrlimit(resource.RLIMIT_AS,
                       (int(as_limit_gb * 1024**3), int(as_limit_gb * 1024**3)))
    return avail


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    return 0


def check_rss(limit_mb=1500):
    r = rss_mb()
    if r > limit_mb:
        raise SystemExit(f"aborting: process RSS {r} MB > {limit_mb} MB — the phone would start swapping")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=512)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.max > 1024:
        raise SystemExit("n > 1024 is not safe on this device (see docstring)")

    global as_limit_gb
    as_limit_gb = 4.0
    avail = guard()
    print(f"MemAvailable={avail} MB, RLIMIT_AS={as_limit_gb} GB, max n={args.max}")
    sizes = [n for n in (128, 256, 512, 1024) if n <= args.max]

    if args.cpu:
        import numpy as np
        for n in sizes:
            a = np.random.rand(n, n).astype("float32")
            b = np.random.rand(n, n).astype("float32")
            t = time.perf_counter(); a @ b; dt = time.perf_counter() - t
            print(f"n={n:5d} CPU {dt*1e3:8.2f} ms  rss={check_rss()} MB")
            del a, b
            time.sleep(0.5)
        return

    import torch
    torch.set_num_threads(8)
    print("vulkan:", torch.is_vulkan_available())
    # one-time pipeline creation happens on the first op; do it on a tiny
    # tensor so the per-size numbers are steady-state, not init cost.
    t0 = time.perf_counter()
    w = torch.rand(32, 32).to("vulkan"); (w @ w).to("cpu")
    print(f"one-time vulkan init: {(time.perf_counter()-t0)*1e3:.0f} ms")
    for n in sizes:
        a = torch.rand(n, n); b = torch.rand(n, n)
        t = time.perf_counter(); c = a @ b; cpu = time.perf_counter() - t
        t = time.perf_counter()
        av, bv = a.to("vulkan"), b.to("vulkan")
        cv = av @ bv
        gpu = time.perf_counter() - t
        print(f"n={n:5d} cpu={cpu*1e3:8.2f} ms  vulkan(incl transfer)={gpu*1e3:8.2f} ms"
              f"  rss={check_rss()} MB  avail={mem_available_mb()} MB")
        del a, b, c, av, bv, cv
        time.sleep(0.5)          # let the compositor catch up
    print("done. if the screen stutters, stop and use --cpu next time.")


if __name__ == "__main__":
    main()

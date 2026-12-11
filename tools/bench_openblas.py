#!/usr/bin/env python3
"""Benchmark the CPU matmul path, so a replacement libopenblas.so can be
compared against the bundled one on the same phone.

    python tools/bench_openblas.py            # human readable
    python tools/bench_openblas.py --json     # machine readable

It also exercises LAPACK (cholesky, svd) because libtorch_cpu imports
sgesdd_/sgetrf_/dpotrf_/orgqr_/geqrf_/syevd_ from libopenblas.
"""
import json
import os
import statistics
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("BENCH_THREADS", "4")))
torch.set_grad_enabled(False)


def best(fn, warm=3, iters=7):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts) * 1e3, statistics.median(ts) * 1e3


def main():
    results = {"threads": torch.get_num_threads()}
    for n in (128, 256, 512, 1024):
        a = torch.randn(n, n)
        b = torch.randn(n, n)
        out = torch.empty(n, n)
        mn, md = best(lambda: a @ b)
        results[f"mm{n}"] = round(mn, 3)
        results[f"mm{n}_median"] = round(md, 3)
        results[f"mmout{n}"] = round(best(lambda: torch.mm(a, b, out=out))[0], 3)
        del a, b, out

    x = torch.randn(1, 512)
    w = torch.randn(512, 512)
    results["linear512"] = round(best(lambda: x @ w.T)[0], 4)

    # LAPACK paths
    k = torch.randn(64, 64)
    k = k @ k.T + torch.eye(64) * 64.0
    results["cholesky_err"] = round(float((torch.linalg.cholesky(k) @
                                           torch.linalg.cholesky(k).T - k).abs().max()), 6)
    s = torch.linalg.svd(torch.randn(48, 48), full_matrices=False)[1]
    results["svd_sum"] = round(float(s.sum()), 4)
    results["qr_r"] = round(float(torch.linalg.qr(torch.randn(40, 40))[1].abs().sum()), 2)

    if "--json" in sys.argv:
        print(json.dumps(results))
    else:
        for k2, v in results.items():
            print(f"{k2:>16}  {v}")


if __name__ == "__main__":
    main()

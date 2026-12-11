"""python -m torch_android — diagnose and tune this device."""
import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m torch_android")
    ap.add_argument("--lowmem", action="store_true",
                    help="apply the 2 GB profile (2 threads, no grad, GPU off)")
    ap.add_argument("--tune", action="store_true",
                    help="benchmark thread counts and apply the fastest")
    ap.add_argument("--max-n", type=int, default=512,
                    help="largest matmul used by --tune (default 512, cap 1024)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    from . import perf

    if args.lowmem:
        perf.lowmem()
    if args.tune:
        sizes = tuple(n for n in (128, 256, 512) if n <= args.max_n)
        res = perf.autotune(sizes=sizes, apply=True)
        if not args.json:
            print("threads table (ms per n):")
            for c, rows in sorted(res["table"].items()):
                print("  %d threads: %s   score=%.2f" %
                      (c, ", ".join("n=%d %.2f" % r for r in rows), res["score"][c]))
            print("best:", res["best"])

    st = perf.info()
    if args.json:
        print(json.dumps(st, indent=2))
        return 0

    print("torch %s" % st["torch"])
    print("threads %d (interop %d), grad %s" %
          (st["threads"], st["interop_threads"], "on" if st["grad_enabled"] else "off"))
    print("RAM total %s MB, available %s MB, swap free %s MB" %
          (st["mem_total_mb"], st["mem_available_mb"], st["swap_free_mb"]))
    print("this process: RSS %d MB, VmPeak %d MB" % (st["rss_mb"], st["vmpeak_mb"]))
    print("recommended threads: %d" % st["recommended_threads"])
    if (st["mem_total_mb"] or 0) < 2500:
        print("2 GB class device: keep models small, use perf.load() (mmap), "
              "and stay in float32.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

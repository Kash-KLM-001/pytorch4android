#!/usr/bin/env python3
"""Swap libopenblas.so inside an installed Android torch wheel.

The wheel bundles a generic ARMV8 OpenBLAS. A build from
.github/workflows/openblas.yml replaces it without touching torch itself:
same SONAME, same symbols, so libtorch_cpu.so keeps working.

    # install the CPU-dispatch build downloaded from Actions
    python tools/install_openblas.py ~/Download/libopenblas.so

    # compare, then keep or roll back
    python -c "import torch; print(torch.__version__)"
    python tools/install_openblas.py --restore

The original file is kept next to it as libopenblas.so.orig.
"""
import argparse
import os
import shutil
import sys


def torch_libdir():
    try:
        import torch  # noqa: F401
    except Exception as exc:  # pragma: no cover - device only
        sys.exit(f"cannot import torch: {exc}")
    return os.path.join(os.path.dirname(torch.__file__), "lib")


def describe(path):
    size = os.path.getsize(path)
    try:
        with open(path, "rb") as fh:
            blob = fh.read()
        i = blob.find(b"OpenBLAS ")
        ver = blob[i:i + 48].split(b"\x00")[0].decode("ascii", "replace") if i >= 0 else "?"
    except OSError:
        ver = "?"
    return f"{size} bytes, {ver}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="new libopenblas.so")
    ap.add_argument("--restore", action="store_true", help="put the original back")
    ap.add_argument("--libdir", help="override torch/lib path")
    args = ap.parse_args()

    libdir = args.libdir or torch_libdir()
    target = os.path.join(libdir, "libopenblas.so")
    backup = target + ".orig"
    if not os.path.isdir(libdir):
        sys.exit(f"no such directory: {libdir}")

    if args.restore:
        if not os.path.exists(backup):
            sys.exit("no backup found")
        shutil.copy2(backup, target)
        print("restored:", describe(target))
        return

    if not args.source:
        sys.exit("give the path to a libopenblas.so, or use --restore")
    if not os.path.isfile(args.source):
        sys.exit(f"no such file: {args.source}")

    if not os.path.exists(backup):
        shutil.copy2(target, backup)
        print("backup:", backup)
    shutil.copy2(args.source, target)
    print("installed:", describe(target))
    print("rollback: python tools/install_openblas.py --restore")


if __name__ == "__main__":
    main()

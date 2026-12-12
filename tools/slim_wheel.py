#!/usr/bin/env python3
"""Make an existing torch wheel lighter by dropping optional Python packages.

The full wheel ships training/compiler code that a 2 GB phone never uses.
`import torch` does not touch these, so they can be removed without a rebuild:

    torch/_inductor   29 MB   torch.compile backend (needs torch._dynamo)
    torch/_dynamo     13 MB   torch.compile frontend
    torch/onnx         4 MB   ONNX export

Everything else stays (torch.testing, torch.distributed, torch.jit, torch.fx,
torch.ao and torch.profiler are imported eagerly by torch/__init__.py).

    python tools/slim_wheel.py torch-...whl            # writes torch-...-slim.whl
    python tools/slim_wheel.py in.whl -o out.whl --stubs

Hashes in RECORD are kept: the files that remain are byte-identical, so pip
still verifies them.
"""
import argparse
import os
import sys
import zipfile

DEFAULT_DROP = ("torch/_inductor/", "torch/_dynamo/", "torch/onnx/")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wheel")
    ap.add_argument("-o", "--out")
    ap.add_argument("--stubs", action="store_true",
                    help="also drop .pyi type stubs (IDE only)")
    ap.add_argument("--drop", action="append", default=None,
                    help="extra prefix to drop (repeatable)")
    args = ap.parse_args()

    drops = list(DEFAULT_DROP if args.drop is None else args.drop)
    if args.stubs:
        drops.append(".pyi")

    src = args.wheel
    out = args.out or src[:-4] + "-slim.whl" if src.endswith(".whl") else src + "-slim.whl"
    zin = zipfile.ZipFile(src)
    names = zin.namelist()

    def dropped(name):
        for p in drops:
            if p == ".pyi":
                if name.endswith(".pyi"):
                    return True
            elif name.startswith(p) or "/" + p in name:
                return True
        return False

    keep = [n for n in names if not dropped(n)]
    gone = len(names) - len(keep)
    saved = sum(i.file_size for i in zin.infolist() if dropped(i.filename))

    record = [n for n in keep if n.endswith(".dist-info/RECORD")][0]
    rec = zin.read(record).decode().splitlines()
    keep_set = set(keep)
    rec = [line for line in rec if not line or line.split(",", 1)[0] in keep_set]

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            if info.filename in keep_set:
                data = zin.read(info.filename)
                if info.filename == record:
                    data = ("\n".join(rec) + "\n").encode()
                zout.writestr(info, data)

    print(f"dropped {gone} files, {saved / 1048576:.1f} MB uncompressed")
    print(f"{src}: {os.path.getsize(src) / 1048576:.1f} MB")
    print(f"{out}: {os.path.getsize(out) / 1048576:.1f} MB")


if __name__ == "__main__":
    main()

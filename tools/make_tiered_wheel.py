#!/usr/bin/env python3
"""Pack per-CPU arm64 builds of libtorch_cpu.so into one installable wheel.

The input wheel is a normal torch wheel.  This script removes its unpacked
`torch/lib/libtorch_cpu.so` and replaces it with one zip per tier:

    torch/_cpu_select.py          first-import tier picker (see ci/android/)
    torch/lib/tiers/v80.zip       ARMv8.0 baseline (A53/A57/A72/A73)
    torch/lib/tiers/v82.zip       ARMv8.2 +dotprod +fp16
    torch/lib/tiers/v86.zip       ARMv8.6 +i8mm +bf16
    torch/lib/tiers/index.json    sha256 of each tier

Tier zips are STORED (not recompressed) inside the wheel: they are already
deflated, so the download is the sum of the parts.  On the first `import torch`
the phone's /proc/cpuinfo is checked; if a tier above baseline is supported it
is extracted to libtorch_cpu.so and every tier zip is deleted.  The install
directory must be writable (Termux and app-private site-packages are).

    python tools/make_tiered_wheel.py base.whl \
        --tier v82=libtorch_cpu-v82.so --tier v86=libtorch_cpu-v86.so \
        -o torch-2.15.0-tiered.whl
"""
import argparse
import base64
import hashlib
import io
import json
import os
import sys
import zipfile

HOOK = "from . import _cpu_select as _cpu_select\n_cpu_select.activate()\n"
ANCHOR = "import typing_extensions\nimport warnings\n"
TAIL = "\ntry:\n    _cpu_select.prune()\nexcept Exception:\n    pass\n"


def sha256(data):
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def tier_zip(path):
    """Deflate one libtorch_cpu.so into a nested zip."""
    buf = io.BytesIO()
    h = hashlib.sha256()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        with z.open("libtorch_cpu.so", "w") as out, open(path, "rb") as src:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                h.update(chunk)
                out.write(chunk)
    return buf.getvalue(), h.hexdigest()


def patch_init(text):
    if ANCHOR not in text:
        sys.exit("torch/__init__.py anchor not found; upstream layout changed")
    if "from torch._C import *" not in text:
        sys.exit("torch/__init__.py does not import torch._C")
    return text.replace(ANCHOR, ANCHOR + HOOK, 1) + TAIL


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wheel")
    ap.add_argument("--tier", action="append", required=True,
                    metavar="NAME=libtorch_cpu.so")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--lite", action="store_true",
                    help="also drop torch/_inductor, torch/_dynamo, torch/onnx")
    args = ap.parse_args()

    tiers = {}
    for spec in args.tier:
        name, _, path = spec.partition("=")
        if name not in ("v80", "v82", "v86"):
            sys.exit("unknown tier %r (expected v80, v82 or v86)" % name)
        tiers[name] = path
    if "v80" not in tiers:
        sys.exit("--tier v80=... is required: there is no unpacked baseline")

    zin = zipfile.ZipFile(args.wheel)
    entries = {i.filename: i for i in zin.infolist()}
    init_name = "torch/__init__.py"
    record_name = [n for n in entries if n.endswith(".dist-info/RECORD")]
    if init_name not in entries or not record_name:
        sys.exit("not a torch wheel: %s" % args.wheel)
    record_name = record_name[0]

    drop = ("torch/_inductor/", "torch/_dynamo/", "torch/onnx/") if args.lite else ()
    # every tier is shipped as a zip, so the unpacked baseline is removed and
    # extracted again by torch/_cpu_select.py on first import
    keep = [n for n in entries if n != record_name
            and n != "torch/lib/libtorch_cpu.so"
            and not n.startswith("torch/lib/tiers/")
            and not any(n.startswith(p) for p in drop)]

    new_init = patch_init(zin.read(init_name).decode()).encode()
    selector = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "ci", "android", "cpu_select.py"), "rb").read()

    # hashes/sizes for every entry we will write, RECORD excluded
    payload = {}
    for name in keep:
        data = zin.read(name)
        if name == init_name:
            data = new_init
        payload[name] = data
    payload["torch/_cpu_select.py"] = selector

    index = {}
    for name, path in sorted(tiers.items()):
        blob, digest = tier_zip(path)
        payload["torch/lib/tiers/%s.zip" % name] = blob
        index[name] = {"sha256": digest, "lib_bytes": os.path.getsize(path)}
        print("%s: raw %.1f MB -> zip %.1f MB" %
              (name, os.path.getsize(path) / 1048576, len(blob) / 1048576))
    payload["torch/lib/tiers/index.json"] = json.dumps(
        index, indent=1, sort_keys=True).encode()

    # RECORD: keep untouched paths byte-for-byte, rewrite patched/new ones
    old = zin.read(record_name).decode().splitlines()
    lines, seen = [], set()
    for line in old:
        if not line:
            continue
        path = line.split(",", 1)[0]
        if path == record_name:
            continue
        if path in payload:
            data = payload[path]
            lines.append("%s,sha256=%s,%d" % (path, sha256(data), len(data)))
            seen.add(path)
    for path in sorted(set(payload) - seen):
        data = payload[path]
        lines.append("%s,sha256=%s,%d" % (path, sha256(data), len(data)))
    lines.append("%s,," % record_name)
    record = ("\n".join(lines) + "\n").encode()

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zout:
        for name, data in payload.items():
            info = entries.get(name)
            if info is not None and name in entries and not name.startswith("torch/lib/tiers/"):
                zout.writestr(info, data)
            else:
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_STORED if name.endswith(".zip") \
                    else zipfile.ZIP_DEFLATED
                zout.writestr(info, data)
        zout.writestr(record_name, record)

    print("wrote %s: %.1f MB" % (args.out, os.path.getsize(args.out) / 1048576))


if __name__ == "__main__":
    main()

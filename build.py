#!/usr/bin/env python3
"""
Rebuild the Termux python-torch 2.15.0 deb into a self-contained,
relocatable Android wheel.

Strategy
--------
* Copy the installed site-packages tree (torch/, functorch/, torchgen/).
* Every non-system shared library that libtorch needs is bundled inside
  torch/lib/ so the wheel does not depend on $PREFIX.
* Every ELF gets RUNPATH rewritten:
      torch/lib/*.so   -> $ORIGIN
      torch/_C*.so     -> $ORIGIN/lib
  so the loader resolves the bundled copies no matter where pip puts them.
* System libs (libc, libm, libdl, libvulkan, liblog, libandroid, libz)
  are left to the device; libpython is left to the host interpreter.
"""
import base64, hashlib, io, lzma, os, shutil, struct, subprocess, sys, tarfile, zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
# CPython the wheel is built for.  CI sets PYVER=3.13/3.12/3.11 for the other
# ABIs; the extension suffix and wheel tag follow from it.
PYVER = os.environ.get("PYVER", "3.14")
PYTAG = PYVER.replace(".", "")
# The directories below MUST be provided by the caller via environment
# variables — this repacker is intentionally not tied to any one runtime
# (Termux, a custom Android Python, a chroot, ...).  Point them at wherever
# the extracted python-torch deb and its dependency libs live.
P = os.environ.get("TORCH_SITE_PACKAGES")  # site-packages containing torch/
TERMUX_LIB = os.environ.get("TERMUX_LIB")   # dir hosting libtorch_cpu.so etc.
if not P:
    raise SystemExit("set TORCH_SITE_PACKAGES to the torch site-packages directory")
if not TERMUX_LIB:
    raise SystemExit("set TERMUX_LIB to the directory hosting the shared libraries")
STAGE = os.environ.get("STAGE") or os.path.join(ROOT, "stage")
DEPS = os.environ.get("DEPS") or os.path.join(ROOT, "deps")
OUT = os.environ.get("OUT") or os.path.join(ROOT, "dist")
VER = "2.15.0"
TAG_PLAT = "android_24_arm64_v8a"
WHEEL_NAME = f"torch-{VER}-cp{PYTAG}-cp{PYTAG}-{TAG_PLAT}.whl"

# Libraries that must come from the OS / host interpreter, never bundled.
SYSTEM = {
    "libc.so", "libm.so", "libdl.so", "liblog.so", "libandroid.so",
    "libstdc++.so", "libGLESv2.so", "libEGL.so", "libvulkan.so",
    "libz.so", "libz.so.1", f"libpython{PYVER}.so", "libpython3.so",
    "libOpenSLES.so", "libjnigraphics.so", "libcamera2ndk.so",
}


def sh(*cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def needed_and_rpath(path):
    out = subprocess.run(["readelf", "-d", path], capture_output=True, text=True).stdout
    needed, rpath = [], None
    for line in out.splitlines():
        if "(NEEDED)" in line:
            needed.append(line.split("[")[1].rstrip("]"))
        if "(RUNPATH)" in line or "(RPATH)" in line:
            rpath = line.split("[")[1].rstrip("]")
    return needed, rpath


def ar_members(deb):
    data = open(deb, "rb").read()
    assert data[:8] == b"!<arch>\n", deb
    i, members = 8, {}
    while i + 60 <= len(data):
        hdr = data[i:i + 60]; i += 60
        name = hdr[0:16].decode("utf-8", "replace").strip().rstrip("/")
        size = int(hdr[48:58].decode().strip())
        members[name] = data[i:i + size]
        i += size + (size % 2)
    return members


def unpack_deb(deb, dest):
    """Extract a .deb data tarball into dest using Python tarfile (no BusyBox)."""
    m = ar_members(deb)
    for name, blob in m.items():
        if not name.startswith("data.tar"):
            continue
        if name.endswith(".xz"):
            blob = lzma.decompress(blob)
            mode = "r:"
        elif name.endswith(".gz"):
            import gzip
            blob = gzip.decompress(blob)
            mode = "r:"
        elif name.endswith(".zst"):
            raise SystemExit("zstd data.tar not supported")
        else:
            mode = "r:"
        with tarfile.open(fileobj=io.BytesIO(blob), mode=mode) as tf:
            tf.extractall(dest)
        return name
    raise SystemExit(f"no data.tar in {deb}")


def index_dir(root, providers):
    """Index every ELF shared object under root by its SONAME."""
    for dirpath, _dirs, files in os.walk(root):
        if "/site-packages/" in dirpath:
            continue
        for fn in files:
            fp = os.path.join(dirpath, fn)
            if not fn.endswith(".so") and ".so." not in fn:
                continue
            if os.path.islink(fp):
                continue
            try:
                out = subprocess.run(["readelf", "-d", fp], capture_output=True, text=True).stdout
            except Exception:
                continue
            for line in out.splitlines():
                if "(SONAME)" in line:
                    soname = line.split("[")[1].rstrip("]")
                    providers.setdefault(soname, fp)


def collect_providers():
    """SONAME -> real file path for every library we can supply."""
    providers = {}
    if os.path.isdir(DEPS):
        for f in sorted(os.listdir(DEPS)):
            if not f.endswith(".deb"):
                continue
            d = os.path.join(DEPS, f[:-4])
            if not os.path.isdir(d):
                print("unpack:", f)
                unpack_deb(os.path.join(DEPS, f), d)
            index_dir(d, providers)
    index_dir(TERMUX_LIB, providers)
    return providers


def main():
    if os.environ.get("REUSE") != "1":
        shutil.rmtree(STAGE, ignore_errors=True)
        os.makedirs(STAGE, exist_ok=True)
        os.makedirs(OUT, exist_ok=True)
        for pkg in ("torch", "functorch", "torchgen"):
            src = os.path.join(P, pkg)
            if os.path.isdir(src):
                print("copy", pkg)
                shutil.copytree(src, os.path.join(STAGE, pkg), symlinks=True)

    # ---- Pydroid compatibility symlink ---------------------------------------
    # Pydroid 3 looks for `torch/_c.cpython-313.so` instead of the standard
    # `torch/_C.cpython-313-aarch64-linux-android.so`.  Create a symlink so
    # `import torch` works on Pydroid without renaming the real extension.
    real_c = os.path.join(STAGE, "torch", f"_C.cpython-{PYTAG}-aarch64-linux-android.so")
    link_c = os.path.join(STAGE, "torch", f"_c.cpython-{PYTAG}.so")
    if os.path.isfile(real_c) and not os.path.exists(link_c):
        os.symlink(os.path.basename(real_c), link_c)
        print("symlink", os.path.basename(link_c), "->", os.path.basename(real_c))

    # ---- extra top-level packages written for this repack ----------------
    # (torch_android/gpu.py etc.); refreshed on every build, including REUSE=1.
    extra = os.path.join(ROOT, "extra")
    if os.path.isdir(extra):
        for pkg in sorted(os.listdir(extra)):
            src = os.path.join(extra, pkg)
            if not os.path.isdir(src):
                continue
            print("copy", "extra/" + pkg)
            shutil.copytree(
                src, os.path.join(STAGE, pkg), symlinks=True, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

    providers = collect_providers()
    libdir = os.path.join(STAGE, "torch/lib")
    os.makedirs(libdir, exist_ok=True)
    index_dir(libdir, providers)  # libs already shipped inside torch/lib

    # ---- resolve the dependency closure -----------------------------------
    queue = []
    for dirpath, _d, files in os.walk(STAGE):
        for fn in files:
            if fn.endswith(".so") or ".so." in fn:
                queue.append(os.path.join(dirpath, fn))
    seen, bundled = set(), {}
    while queue:
        so = queue.pop()
        if so in seen:
            continue
        seen.add(so)
        needed, _ = needed_and_rpath(so)
        for n in needed:
            if n in SYSTEM or n in bundled:
                continue
            src = providers.get(n)
            if src is None:
                print("  !! unresolved:", n, "needed by", os.path.basename(so))
                continue
            dst = os.path.join(libdir, os.path.basename(src))
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                bundled[n] = dst
                print("  bundle:", n, "<-", src)
                queue.append(dst)

    # ---- rewrite RUNPATH --------------------------------------------------
    for dirpath, _d, files in os.walk(os.path.join(STAGE, "torch")):
        for fn in files:
            if not (fn.endswith(".so") or ".so." in fn):
                continue
            fp = os.path.join(dirpath, fn)
            rp = "$ORIGIN" if os.path.dirname(fp) == libdir else "$ORIGIN/lib"
            sh("patchelf", "--set-rpath", rp, fp)
            sh("patchelf", "--remove-rpath", fp) if False else None

    # ---- strip any Termux prefix left in python sources -------------------
    for dirpath, _d, files in os.walk(os.path.join(STAGE, "torch")):
        for fn in files:
            if not fn.endswith((".py", ".pyi", ".json", ".txt")):
                continue
            fp = os.path.join(dirpath, fn)
            with open(fp, "r", errors="ignore") as fh:
                txt = fh.read()
            if TERMUX_LIB in txt:
                new = txt.replace(TERMUX_LIB + "/", "").replace(TERMUX_LIB, ".")
                with open(fp, "w") as fh:
                    fh.write(new)
                print("  de-prefix:", os.path.relpath(fp, STAGE))

    # ---- slim the payload (default on): a phone has no compiler ----------
    # torch/include is 57 MB of C++ headers used only by cpp_extension at
    # build time. It is not imported by `import torch`. Set SLIM=0 to keep it.
    # NOTE: torch/testing MUST stay — torch/_jit_internal.py imports it at
    # import time (via torch.distributed.rpc -> autograd.gradcheck).
    if os.environ.get("SLIM", "1") != "0":
        for rel in ("include", "test"):
            p = os.path.join(STAGE, "torch", rel)
            if os.path.isdir(p):
                print("  slim: drop torch/" + rel)
                shutil.rmtree(p, ignore_errors=True)

    # ---- strip CUDA (phone has no GPU, saves ~20 MB) ------------------------
    if os.environ.get("KEEP_CUDA", "0") != "1":
        cuda_dirs = [
            "torch/cuda",
            "torch/backends/cuda",
            "torch/backends/cudnn",
            "torch/backends/cusparselt",
            "torch/_inductor/codegen/cuda",
            "torch/distributed/_nccl4py",
        ]
        cuda_files = [
            "torch/_inductor/cudagraph_trees.py",
            "torch/_inductor/cudagraph_utils.py",
            "torch/distributed/_symmetric_memory/_nccl.py",
            "torch/distributed/_transport/_cuda_stream.py",
            "torch/fx/passes/backends/cudagraphs.py",
            "torch/testing/_internal/common_cuda.py",
            "torch/_dynamo/backends/cudagraphs.py",
            "torch/_higher_order_ops/cudagraph_conditional_nodes.py",
            "torch/_C/_cudnn.pyi",
            "torch/_C/_cusparselt.pyi",
            "torch/utils/_cuda_debug.py",
        ]
        for rel in cuda_dirs:
            p = os.path.join(STAGE, rel)
            if os.path.isdir(p):
                print("  strip-cuda: drop", rel)
                shutil.rmtree(p, ignore_errors=True)
        for rel in cuda_files:
            p = os.path.join(STAGE, rel)
            if os.path.isfile(p):
                print("  strip-cuda: drop", rel)
                os.remove(p)

    # ---- build the wheel --------------------------------------------------
    dist = os.path.join(STAGE, f"torch-{VER}.dist-info")
    shutil.rmtree(dist, ignore_errors=True)
    os.makedirs(dist)
    meta_src = os.path.join(P, f"torch-{VER}.dist-info")
    shutil.copy2(os.path.join(meta_src, "METADATA"), os.path.join(dist, "METADATA"))
    shutil.copy2(os.path.join(meta_src, "entry_points.txt"), os.path.join(dist, "entry_points.txt"))
    shutil.copy2(os.path.join(meta_src, "top_level.txt"), os.path.join(dist, "top_level.txt"))
    if os.path.isdir(os.path.join(meta_src, "licenses")):
        shutil.copytree(os.path.join(meta_src, "licenses"), os.path.join(dist, "licenses"))

    # Bundle our own license and third-party notices inside .dist-info so
    # downstream tools (pip, importlib.metadata) can surface them.
    for fname in ("LICENSE", "THIRD-PARTY-NOTICES.txt"):
        src = os.path.join(ROOT, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dist, fname))

    with open(os.path.join(dist, "WHEEL"), "w") as fh:
        fh.write(
            "Wheel-Version: 1.0\n"
            "Generator: pytorch4android-repack\n"
            "Root-Is-Purelib: false\n"
            f"Tag: cp{PYTAG}-cp{PYTAG}-{TAG_PLAT}\n"
            f"Tag: cp{PYTAG}-cp{PYTAG}-android_aarch64\n"
        )

    records = []
    files = []
    for dirpath, dirs, fns in os.walk(STAGE):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fn in fns:
            if fn.endswith(".pyc"):
                continue
            fp = os.path.join(dirpath, fn)
            files.append(fp)
    files.sort()

    whl = os.path.join(OUT, WHEEL_NAME)
    with zipfile.ZipFile(whl, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for fp in files:
            arc = os.path.relpath(fp, STAGE).replace(os.sep, "/")
            if os.path.islink(fp):
                # Store symlink as a symlink zip entry (Pydroid compatibility)
                import stat, time
                zinfo = zipfile.ZipInfo(arc, date_time=time.localtime(time.time())[:6])
                zinfo.external_attr = (stat.S_IFLNK | 0o777) << 16
                target = os.readlink(fp)
                z.writestr(zinfo, target)
                h = hashlib.sha256(target.encode()).digest()
                digest = base64.urlsafe_b64encode(h).rstrip(b"=").decode()
                records.append(f"{arc},sha256={digest},{len(target)}")
            else:
                z.write(fp, arc)
                h = hashlib.sha256(open(fp, "rb").read()).digest()
                digest = base64.urlsafe_b64encode(h).rstrip(b"=").decode()
                records.append(f"{arc},sha256={digest},{os.path.getsize(fp)}")
        rec = f"torch-{VER}.dist-info/RECORD"
        records.append(f"{rec},,")
        z.writestr(rec, "\n".join(records) + "\n")

    print("\nWHEEL:", whl, os.path.getsize(whl))
    print("bundled libs:", len(bundled))
    return whl


if __name__ == "__main__":
    main()

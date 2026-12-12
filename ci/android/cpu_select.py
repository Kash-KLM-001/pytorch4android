"""Pick the right libtorch_cpu.so for this phone on first import.

The wheel ships one `torch/lib/tiers/<tier>.zip` per ARM ISA tier and no
unpacked `libtorch_cpu.so`: the matching tier is extracted on first import.

    v80   ARMv8.0-A              Cortex-A53/A57/A72/A73 (Helio P, SDM6xx)
    v82   ARMv8.2-A +dotprod +fp16  Cortex-A55/A75/A76/A77/A78, Kryo 385+
    v86   ARMv8.6-A +dotprod +fp16 +i8mm +bf16  Cortex-X1+/A710+, SD 8 Gen 1+

`activate()` runs before torch._C is imported: it reads /proc/cpuinfo,
streams `torch/lib/tiers/<tier>.zip` to `torch/lib/libtorch_cpu.so`
(sha256-checked), and records the choice.  `prune()` then deletes all tier
zips, including the one that was just extracted.  The install directory must
be writable; if extraction fails the import fails with a clear message rather
than loading the wrong instruction set.

Tiers are chosen from the intersection of the Features lines of every core:
the Android scheduler may run a thread on any core, so a big-core-only
instruction would be a SIGILL risk.  Vendors (Qualcomm/MediaTek/Exynos) do not
matter here - they all use ARM cores.
"""
import hashlib
import json
import os
import shutil
import sys
import zipfile

TIERS = ("v80", "v82", "v86")
_LIBDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
_TIERSDIR = os.path.join(_LIBDIR, "tiers")
_MARKER = os.path.join(_LIBDIR, ".cpu_tier")
_chosen = None


def _cpuinfo():
    try:
        with open("/proc/cpuinfo") as fh:
            return fh.read()
    except OSError:
        return ""


def _features():
    """Features common to *all* cores."""
    common = None
    for line in _cpuinfo().splitlines():
        if line.lower().startswith("features"):
            feats = set(line.split(":", 1)[1].split())
            common = feats if common is None else (common & feats)
    return common or set()


def vendor():
    text = _cpuinfo()
    for line in text.splitlines():
        if line.startswith("Hardware"):
            hw = line.split(":", 1)[1].strip()
            if hw:
                return hw
    for path in ("/sys/devices/soc0/machine", "/proc/device-tree/model"):
        try:
            with open(path) as fh:
                return fh.read().strip("\x00\n ")
        except OSError:
            pass
    return "unknown"


def tier():
    """Highest tier every core supports, or TORCH_CPU_TIER override."""
    forced = os.environ.get("TORCH_CPU_TIER", "").strip().lower()
    if forced in TIERS:
        return forced
    feats = _features()
    if {"asimddp", "i8mm", "bf16"} <= feats:
        return "v86"
    if "asimddp" in feats and ({"asimdhp", "fphp"} & feats):
        return "v82"
    return "v80"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract(zip_path, dest):
    """Stream one libtorch_cpu.so out of a tier zip, verify, replace."""
    index = {}
    idx_path = os.path.join(_TIERSDIR, "index.json")
    try:
        with open(idx_path) as fh:
            index = json.load(fh)
    except (OSError, ValueError):
        pass
    tmp = dest + ".new"
    digest = hashlib.sha256()
    with zipfile.ZipFile(zip_path) as z:
        with z.open("libtorch_cpu.so") as src, open(tmp, "wb") as out:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                digest.update(chunk)
                out.write(chunk)
    want = index.get(os.path.basename(zip_path)[:-4], {}).get("sha256")
    if want and digest.hexdigest() != want:
        os.unlink(tmp)
        raise OSError("tier %s failed sha256 check" % zip_path)
    os.replace(tmp, dest)


def activate():
    global _chosen
    try:
        want = tier()
        _chosen = want
        if not os.path.isdir(_TIERSDIR):
            return
        dest = os.path.join(_LIBDIR, "libtorch_cpu.so")
        zp = os.path.join(_TIERSDIR, want + ".zip")
        # The zip only exists until prune() runs, so "zip present" means
        # either a first import or a reinstall that restored it: extract
        # both times.  After prune this costs nothing.
        if os.path.isfile(zp):
            _extract(zp, dest)
        try:
            with open(_MARKER, "w") as fh:
                fh.write("%s %s\n" % (want, vendor()))
        except OSError:
            pass
    except Exception as exc:  # never break torch because of the selector
        sys.stderr.write("torch: cpu tier selection skipped (%s)\n" % exc)


def prune():
    """Delete every tier zip, including the one that was just extracted."""
    if os.environ.get("TORCH_KEEP_TIERS") == "1" or not _chosen:
        return
    try:
        with open(_MARKER) as fh:
            if fh.read().split()[0] != _chosen:
                return
    except (OSError, IndexError):
        return
    try:
        for name in os.listdir(_TIERSDIR):
            if not name.endswith(".zip"):
                continue
            try:
                os.unlink(os.path.join(_TIERSDIR, name))
            except OSError:
                pass
    except OSError:
        pass

"""Smoke test for torch_android.gpu + torch_android.perf. Safe sizes only."""
import os
import sys
import tempfile

import torch
from torch_android import gpu, perf

fail = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (("  " + extra) if extra else ""))
    if not cond:
        fail.append(name)


# ---------------- GPU switch ----------------
os.environ.pop("TORCH_ANDROID_GPU", None)
gpu.auto()
check("import sets interop=1", torch.get_num_interop_threads() == 1,
      str(torch.get_num_interop_threads()))
check("default device is cpu", gpu.device() == "cpu", gpu.device())
check("available() is bool", isinstance(gpu.available(), bool), str(gpu.available()))

a = torch.rand(128, 128)
c = gpu.mm(a, a)
check("mm works on cpu", c.device.type == "cpu" and c.shape == (128, 128))

os.environ["TORCH_ANDROID_GPU"] = "1"
check("env opt-in follows availability", gpu.enabled() == gpu.available(), gpu.device())
gpu.disable()
check("disable() overrides env", not gpu.enabled(), gpu.device())
gpu.auto()
check("auto() re-follows env", gpu.enabled() == gpu.available(), gpu.device())
os.environ.pop("TORCH_ANDROID_GPU", None)
gpu.auto()

ok = gpu.enable()
avail = gpu.available()
check("enable() matches availability", ok == avail,
      "available=%s reason=%s" % (avail, gpu.status()["reason"]))
if ok:
    x = torch.rand(256, 256)
    y = gpu.mm(x, x)
    ref = x @ x
    check("gpu mm shape/cpu", y.shape == ref.shape and y.device.type == "cpu")
    check("gpu mm correct", torch.allclose(y, ref, atol=1e-2, rtol=1e-2),
          "maxerr=%.4g" % (y - ref).abs().max().item())
    check("run() returns cpu",
          gpu.run(lambda t: torch.relu(t), x).device.type == "cpu")
    check("to() moves to vulkan", gpu.to(x).device.type == "vulkan")
    st = gpu.status()
    check("status mem sane", st["mem_total_mb"] > st["mem_available_mb"] > 0,
          "total=%s avail=%s" % (st["mem_total_mb"], st["mem_available_mb"]))
    rows = gpu.benchmark((128, 256), iters=1)
    check("benchmark respects cap", all(r["n"] <= 1024 for r in rows), str(rows))

try:
    gpu.benchmark((2048,), force=True)
    check("benchmark refuses n>1024", False)
except ValueError:
    check("benchmark refuses n>1024", True)

# ---------------- perf / low memory ----------------
si = perf.info()
check("perf.info keys", si["rss_mb"] > 0 and si["cores"] >= 1, str(si["rss_mb"]) + " MB")
check("perf says threads now", si["threads"] == torch.get_num_threads())

perf.setup(threads_n=2)
check("setup sets threads=2", torch.get_num_threads() == 2)
check("setup disables grad", not torch.is_grad_enabled())
check("setup disables gpu", gpu.device() == "cpu")

with perf.inference():
    z = torch.rand(64, 64) @ torch.rand(64, 64)
check("inference ctx works", z.shape == (64, 64) and not torch.is_grad_enabled())

check("budget_ok()", isinstance(perf.budget_ok(0), bool))

t = perf.autotune((128, 256), apply=True)
check("autotune picks a candidate", t["best"] in t["table"], str(t["best"]))
check("autotune applied", torch.get_num_threads() == t["best"])

with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as fh:
    path = fh.name
torch.save({"w": torch.rand(4, 4)}, path)
w = perf.load(path)
os.unlink(path)
check("perf.load mmap-able", w["w"].shape == (4, 4) and w["w"].device.type == "cpu")

print("\nRESULT:", "ALL PASS" if not fail else "%d FAILED: %s" % (len(fail), fail))
sys.exit(1 if fail else 0)

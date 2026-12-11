import os, sys, time, json
n = int(sys.argv[1])
import torch
torch.set_num_threads(n)
torch.set_num_interop_threads(1)
def st(k):
    for l in open("/proc/self/status"):
        if l.startswith(k): return int(l.split()[1])//1024
a = torch.rand(512, 512); b = torch.rand(512, 512)
a @ b
t = time.perf_counter(); a @ b; dt = (time.perf_counter()-t)*1e3
print(json.dumps({"threads": n, "cpu_ms": round(dt,2), "rss_mb": st("VmRSS:"), "vmpeak_mb": st("VmPeak:"), "threads_actual": torch.get_num_threads()}))

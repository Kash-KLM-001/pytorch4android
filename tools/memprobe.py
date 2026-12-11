import ctypes, gc, json, torch
torch.set_num_threads(4); torch.set_num_interop_threads(1)
def st(k):
    for l in open("/proc/self/status"):
        if l.startswith(k): return int(l.split()[1])//1024
def trim():
    try:
        libc = ctypes.CDLL("libc.so")
        f = getattr(libc, "malloc_trim", None)
        if f is None: return "no malloc_trim"
        r = f(0); return f"malloc_trim -> {r}"
    except Exception as e:
        return f"err {e}"
print(json.dumps({"phase":"import", "rss":st("VmRSS:"), "vmpeak":st("VmPeak:"), "trim":trim()}))

a = torch.rand(256,256, requires_grad=True); b = torch.rand(256,256, requires_grad=True)
for _ in range(30): a = a @ b
print(json.dumps({"phase":"grad-on chain30", "rss":st("VmRSS:")}))
del a, b; gc.collect()
print(json.dumps({"phase":"after del+gc", "rss":st("VmRSS:"), "trim":trim()}))

with torch.inference_mode():
    x = torch.rand(256,256); y = torch.rand(256,256)
    for _ in range(30): x = x @ y
print(json.dumps({"phase":"inference chain30", "rss":st("VmRSS:")}))
del x, y; gc.collect()
print(json.dumps({"phase":"end", "rss":st("VmRSS:"), "trim":trim()}))

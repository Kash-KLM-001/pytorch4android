import gc, json, os, time
import torch

def sroll():
    out = {}
    try:
        for l in open("/proc/self/smaps_rollup"):
            k, _, v = l.partition(":")
            if k in ("Rss","Pss","Private_Dirty","Private_Clean","Shared_Clean","Shared_Dirty","Swap"):
                out[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return out

def rss():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS:"): return int(l.split()[1])//1024
    return 0

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
print(json.dumps({"phase":"import", "rss":rss(), **sroll()}))

print("quant engines:", torch.backends.quantized.supported_engines)

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, 3, stride=2, padding=1), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
            torch.nn.Linear(32, 10))
    def forward(self, x): return self.c(x)

m = Net().eval()
n_params = sum(p.numel() for p in m.parameters())
x = torch.rand(1, 3, 96, 96)
with torch.inference_mode():
    m(x)                      # warm
    t = time.perf_counter()
    for _ in range(10): m(x)
    ms = (time.perf_counter()-t)*1e3/10
print(json.dumps({"phase":"small cnn", "params":n_params, "ms_per_infer":round(ms,2),
                  "rss":rss(), **sroll()}))
del m, x
gc.collect()

lin = torch.nn.Linear(1024, 1024)
n_fp32 = sum(p.numel()*p.element_size() for p in lin.parameters())
with torch.inference_mode():
    y = torch.rand(1,1024); lin(y)
    t=time.perf_counter()
    for _ in range(20): lin(y)
    fp32 = (time.perf_counter()-t)*1e3/20
try:
    q = torch.quantization.quantize_dynamic(lin, {torch.nn.Linear}, dtype=torch.qint8)
    n_int8 = sum(p.numel()*p.element_size() for p in q.parameters())
    # quantized weights live in packed params, not .parameters()
    n_int8 = sum(v.numel()*v.element_size() for k,v in q.state_dict().items() if v.is_floating_point()) + \
             sum(getattr(v,'_packed_params',None) and 0 for k,v in q.state_dict().items())
    with torch.inference_mode():
        q(y)
        t=time.perf_counter()
        for _ in range(20): q(y)
        int8 = (time.perf_counter()-t)*1e3/20
    print(json.dumps({"phase":"quant", "fp32_bytes":n_fp32, "fp32_ms":round(fp32,2),
                      "int8_ms":round(int8,2), "state_bytes": sum(v.numel()*v.element_size() for v in q.state_dict().values())}))
except Exception as e:
    print(json.dumps({"phase":"quant", "error":f"{type(e).__name__}: {e}"}))
print(json.dumps({"phase":"end", "rss":rss(), **sroll()}))

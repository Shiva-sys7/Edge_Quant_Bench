"""Edge compression pipeline: train -> structured prune -> ONNX export -> INT8 quantize -> benchmark.
One command: python run_all.py   (CPU only, seeded, writes results.json and results.md)"""
import json, os, time, platform, statistics
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import onnx, onnxruntime as ort
from onnxruntime.quantization import (quantize_dynamic, quantize_static, QuantType,
                                      QuantFormat, CalibrationDataReader)
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import psutil

SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(1)
OUT = "artifacts"; os.makedirs(OUT, exist_ok=True)

# ---------- data (bundled with scikit-learn, no download) ----------
d = load_digits()
X = torch.tensor(d.images / 16.0, dtype=torch.float32).unsqueeze(1)
X = F.interpolate(X, size=32, mode="bilinear", align_corners=False)
y = torch.tensor(d.target)
Xtr, Xte, ytr, yte = train_test_split(X.numpy(), y.numpy(), test_size=0.3, random_state=SEED, stratify=y.numpy())
Xtr, Xte, ytr, yte = map(torch.tensor, (Xtr, Xte, ytr, yte))

class Net(nn.Module):
    def __init__(s, hidden=512):
        super().__init__()
        s.c1 = nn.Conv2d(1, 32, 3, padding=1); s.c2 = nn.Conv2d(32, 64, 3, padding=1)
        s.c3 = nn.Conv2d(64, 128, 3, padding=1)
        s.fc1 = nn.Linear(128 * 4 * 4, hidden); s.fc2 = nn.Linear(hidden, 10)
    def forward(s, x):
        x = F.max_pool2d(F.relu(s.c1(x)), 2); x = F.max_pool2d(F.relu(s.c2(x)), 2)
        x = F.max_pool2d(F.relu(s.c3(x)), 2)
        return s.fc2(F.relu(s.fc1(x.flatten(1))))

def train(m, epochs, lr):
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 64):
            b = perm[i:i+64]; opt.zero_grad()
            F.cross_entropy(m(Xtr[b] + 0.02*torch.randn_like(Xtr[b])), ytr[b]).backward(); opt.step()
    return m

def acc_torch(m):
    m.eval()
    with torch.no_grad(): return (m(Xte).argmax(1) == yte).float().mean().item()

def prune_hidden(m, keep_frac):
    """Structured pruning: drop the lowest-L1 hidden units of fc1 and rebuild a smaller dense layer."""
    w = m.fc1.weight.detach(); k = int(w.shape[0] * keep_frac)
    idx = torch.topk(w.abs().sum(1), k).indices.sort().values
    n = Net(hidden=k); n.load_state_dict({**m.state_dict(),
        "fc1.weight": m.fc1.weight[idx].detach().clone(), "fc1.bias": m.fc1.bias[idx].detach().clone(),
        "fc2.weight": m.fc2.weight[:, idx].detach().clone()}, strict=True)
    return n

def export(m, path):
    m.eval()
    torch.onnx.export(m, torch.zeros(1, 1, 32, 32), path, input_names=["x"], output_names=["logits"],
                      opset_version=17, dynamo=False)

class Calib(CalibrationDataReader):
    def __init__(s, n=100):
        s.it = iter([{"x": Xtr[i:i+1].numpy()} for i in range(n)])
    def get_next(s): return next(s.it, None)

def acc_ort(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    xs = Xte.numpy()
    p = np.array([sess.run(None, {"x": xs[i:i+1]})[0].argmax() for i in range(len(xs))])
    return float((p == yte.numpy()).mean())

def bench(path, runs=2000, warm=200):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    proc = psutil.Process(); before = proc.memory_info().rss
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = Xte[:1].numpy()
    for _ in range(warm): sess.run(None, {"x": x})
    t = []
    for _ in range(runs):
        s = time.perf_counter(); sess.run(None, {"x": x}); t.append((time.perf_counter() - s) * 1e3)
    t.sort()
    return {"p50_ms": round(t[len(t)//2], 4), "p95_ms": round(t[int(len(t)*.95)], 4),
            "rss_delta_mb": round((proc.memory_info().rss - before) / 2**20, 1)}

# ---------- pipeline ----------
base = train(Net(512), 25, 1e-3); base_acc = acc_torch(base)
pruned = train(prune_hidden(base, 0.25), 8, 5e-4)   # fine-tune after pruning
variants = {}
export(base, f"{OUT}/base_fp32.onnx"); export(pruned, f"{OUT}/pruned_fp32.onnx")
for tag in ("base", "pruned"):
    src = f"{OUT}/{tag}_fp32.onnx"
    quantize_static(src, f"{OUT}/{tag}_int8_static.onnx", Calib(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    quantize_dynamic(src, f"{OUT}/{tag}_int8_dynamic.onnx", weight_type=QuantType.QInt8)
for f in sorted(os.listdir(OUT)):
    if not f.endswith(".onnx"): continue
    p = f"{OUT}/{f}"; onnx.checker.check_model(onnx.load(p))
    r = {"size_kb": round(os.path.getsize(p) / 1024, 1), "accuracy": round(acc_ort(p), 4)}
    r.update(bench(p)); variants[f[:-5]] = r
res = {"env": {"cpu": platform.processor() or platform.machine(), "threads": 1, "onnxruntime": ort.__version__,
               "torch": torch.__version__, "test_samples": len(yte), "dataset": "scikit-learn digits, 32x32"},
       "variants": variants}
json.dump(res, open("results.json", "w"), indent=2)
b = variants["base_fp32"]
lines = ["| variant | size KB | size vs base | accuracy | p50 ms | p95 ms | speedup (p50) |", "|---|---|---|---|---|---|---|"]
for k, v in variants.items():
    lines.append(f"| {k} | {v['size_kb']} | {b['size_kb']/v['size_kb']:.2f}x smaller | {v['accuracy']*100:.2f}% | {v['p50_ms']} | {v['p95_ms']} | {b['p50_ms']/v['p50_ms']:.2f}x |")
open("results.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

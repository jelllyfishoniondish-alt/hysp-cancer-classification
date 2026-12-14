# Test rapide : version de torch, MPS, et temps d'inférence sur le sous-ensemble (sans Jupyter)
import platform, sys, time, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, numpy as np
print("python", sys.version.split()[0], platform.machine(), "| torch", torch.__version__,
      "| MPS", torch.backends.mps.is_available())
sys.path.insert(0, ".")
from src.net.gcn.st_gcn import Model as STGCN
torch.set_grad_enabled(False)

enc = STGCN(in_channels=3, hidden_channels=64, out_channels=1024,
            graph_args={"layout": "ntu-rgb+d", "strategy": "spatial"},
            edge_importance_weighting=True, dropout=0.5)
fc = nn.Linear(1024, 60)
ck = torch.load("ntu60_xview_linear_top1_65.77.ckpt", map_location="cpu", weights_only=False)["state_dict"]
enc.load_state_dict({k.split("model.")[-1][len("online_encoder."):]: v for k, v in ck.items()
                     if k.split("model.")[-1].startswith("online_encoder.")})
fc.load_state_dict({k.split("model.")[-1][len("online_projector.net.0."):]: v for k, v in ck.items()
                    if k.split("model.")[-1].startswith("online_projector.net.0.")})
sub = np.load("demo_subset_xview_500.npz")
X, Y = torch.from_numpy(sub["data"]).float(), torch.from_numpy(sub["label"]).long()

for dev in (["mps"] if torch.backends.mps.is_available() else []) + ["cpu"]:
    e, f = enc.to(dev).eval(), fc.to(dev).eval()
    e(X[:4].to(dev))                                   # échauffement
    t0 = time.time()
    pred = torch.cat([f(e(xb.to(dev))).argmax(1).cpu() for xb in torch.split(X, 50)])
    dt = time.time() - t0
    print(f"{dev.upper():4s}: {dt:6.1f} s pour 500 séquences | top-1 = {(pred == Y).float().mean()*100:.1f} %")

try:
    import ipykernel; print("ipykernel", ipykernel.__version__)
except Exception as ex:
    print("ipykernel import error:", repr(ex))

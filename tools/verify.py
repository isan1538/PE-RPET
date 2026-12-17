"""Verify this repository without retraining anything.

    python tools/verify.py                 # checksums + read a saved result (numpy only)
    python tools/verify.py --reevaluate    # also reload a checkpoint and recompute metrics (torch)
    python tools/verify.py --reevaluate results/inverse/PE_Res130/rpet_ns_130.pt

--reevaluate evaluates snapshot t=100 twice:
  full   : the protocol of the original scripts. The encoder context is EVERY point of
           the snapshot with its TRUE u,v, so u,v errors are not sparse reconstruction.
  sparse : diagnostic added at migration. The context is only the run's own training points.
"""
import argparse
import csv
import hashlib
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RUN = "results/inverse/PE_delta0_init110/rpet_ns_delta0_11w0.pt"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checksums():
    with open(os.path.join(ROOT, "provenance", "migration_manifest.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = [r["new"] for r in rows
           if not os.path.exists(os.path.join(ROOT, r["new"]))
           or sha(os.path.join(ROOT, r["new"])) != r["sha256"]]
    print(f"checksums: {len(rows) - len(bad)}/{len(rows)} files match the migration manifest")
    for p in bad:
        print("  MISSING OR CHANGED:", p)
    return not bad


def read_saved_result():
    m = np.load(os.path.join(ROOT, DEFAULT_RUN.replace(".pt", "_metrics.npy")),
                allow_pickle=True).item()
    print(f"saved result {DEFAULT_RUN}: Re_est={m['Re_est_final']:.4f} "
          f"(error {abs(m['Re_est_final'] - 100):.3f}%), nu_est={m['nu_est_final']:.8f}, "
          f"rel_l2_avg={m['rel_l2_avg']:.5f}")


def reevaluate(run, device):
    import torch

    sys.path.insert(0, os.path.join(ROOT, "code"))
    from rpet_model import RPETConfig, RPETModelNS
    from utils import CylinderWakeData

    path = os.path.join(ROOT, run)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    args, saved = ck["args"], ck["cfg"]
    cfg = RPETConfig()
    for k, v in saved.items():
        setattr(cfg, k, v)
    model = RPETModelNS(cfg, out_dim=3, mode=args["mode"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    data = CylinderWakeData(os.path.join(ROOT, "data", "cylinder_nektar_wake.mat"),
                            seed=args["seed"])
    xyt_train, uvp_train = data.get_fixed_training_set(args["n_train"])
    xyt, uvp = data.snapshot(100)

    def tensor(a):
        return torch.tensor(a, dtype=torch.float32, device=device).unsqueeze(0)

    def error(context_pos, context_uvp):
        with torch.no_grad():
            C, g = model.encode_context(tensor(context_uvp[:, :2]), tensor(context_pos))
            q = tensor(xyt)
            pred = torch.cat([model.decode_from_context(C, g, q[:, i:i + 1000])
                              for i in range(0, q.shape[1], 1000)], dim=1)[0].cpu().numpy()
        return [float(np.linalg.norm(pred[:, i] - uvp[:, i]) / np.linalg.norm(uvp[:, i]))
                for i in range(3)]

    saved_metrics = np.load(path.replace(".pt", "_metrics.npy"), allow_pickle=True).item()
    full = error(xyt, uvp)
    sparse = error(xyt_train, uvp_train)
    print(f"re-evaluation of {run} on {device}")
    print("  saved rel L2 u/v/p : " + " / ".join(f"{saved_metrics['rel_l2_' + k]:.5f}" for k in "uvp"))
    print("  full  (original)   : " + " / ".join(f"{e:.5f}" for e in full))
    print("  sparse (diagnostic): " + " / ".join(f"{e:.5f}" for e in sparse))
    gap = max(abs(a - saved_metrics["rel_l2_" + k]) for a, k in zip(full, "uvp"))
    print(f"  largest difference from saved metrics: {gap:.2e}")
    return gap < 2e-3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reevaluate", nargs="?", const=DEFAULT_RUN)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    ok = checksums()
    read_saved_result()
    if a.reevaluate:
        import torch
        ok = reevaluate(a.reevaluate, a.device or ("cuda" if torch.cuda.is_available() else "cpu")) and ok
    print("VERIFY:", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)

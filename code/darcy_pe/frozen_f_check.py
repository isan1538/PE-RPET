#!/usr/bin/env python3
"""Step 3 of the "find only f" check: freeze a trained PET / R-PET network and read f from it.

For a frozen network the best f needs no training: min_f mean((L_h u_hat - f)^2) gives
f = mean(L_h u_hat). This script computes that number for each checkpoint, next to the same
number for the TRUE fields (the oracle, ~0.994), and explains the gap:

  * f_closed         pooled mean of L_h u_hat over all interior cells (and away from jumps)
  * f_true_fields    same for the true fields
  * side fluxes      the pooled mean equals the total flux through the four edges of the
                     square (the stencil telescopes). f is split into its four edge parts,
                     for the prediction and for the truth, so you see which edge loses flux
  * edge_band_rel_l2 relative L2 error of u_hat within `--band` pixels of the boundary, versus
                     the rest of the domain (both relative to the whole field's norm)
  * rel_l2           ordinary relative L2 error

Checkpoints are given as METHOD:LABEL=PATH, e.g.
  pet:pet_data_s0=~/RPET/RPET/code/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt
  pet:pet_final_f2.0_s0=../../runs_new/darcy_pe/main/pet_f2.0_s0/final.pt
Data-stage checkpoints never saw the equation; final.pt are the trained-f models.
No training, no changes to the checkpoints. Without --ckpt, --random_init METHOD runs a smoke test.

Usage (GPU host, from this folder):
  python frozen_f_check.py --data_path <darcy_clean.npz> --out_dir ../../runs_new/darcy_pe/frozen \
      --ckpt pet:pet_data_s0=<path> --ckpt rpet:rpet_data_s0=<path> ...
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402  (also puts rpet_darcy on sys.path)
from data_utils import SparseDarcyDataset, boundary_indices, compute_train_u_scale  # noqa: E402


def face(c: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    return 2 * c * n / (c + n)


def side_fluxes(u: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """[B, 4] contributions to mean(L_h u) from the four edges (sum = mean over cells of L_h u)."""
    h = 1.0 / (u.shape[-1] - 1)
    cells = (u.shape[-1] - 2) ** 2
    parts = [
        (face(a[:, 1, 1:-1], a[:, 0, 1:-1]) * (u[:, 1, 1:-1] - u[:, 0, 1:-1])).sum(-1),
        -(face(a[:, -2, 1:-1], a[:, -1, 1:-1]) * (u[:, -1, 1:-1] - u[:, -2, 1:-1])).sum(-1),
        (face(a[:, 1:-1, 1], a[:, 1:-1, 0]) * (u[:, 1:-1, 1] - u[:, 1:-1, 0])).sum(-1),
        -(face(a[:, 1:-1, -2], a[:, 1:-1, -1]) * (u[:, 1:-1, -1] - u[:, 1:-1, -2])).sum(-1),
    ]
    return torch.stack(parts, dim=-1) / (h * h * cells)


def make_args(method: str, data_path: str, ckpt: str, resolution: int, n_obs: int,
              device: str, gpu: int, chunk: int) -> argparse.Namespace:
    argv = ["--method", method, "--data_path", data_path, "--output_dir", "unused",
            "--resolution", str(resolution), "--n_obs", str(n_obs), "--device", device,
            "--gpu", str(gpu), "--query_chunk_size", str(chunk)]
    if ckpt:
        argv += ["--init_checkpoint", ckpt]
    return dp.make_parser().parse_args(argv)


@torch.no_grad()
def check_one(label: str, method: str, ckpt: str, data_path: str, splits: list[str],
              resolution: int, n_obs: int, device: torch.device, gpu: int, chunk: int,
              batch: int, band: int, limit: int) -> list[dict]:
    args = make_args(method, data_path, ckpt, resolution, n_obs, device.type, gpu, chunk)
    saved = dp.adopt_checkpoint_architecture(args)
    u_scale = compute_train_u_scale(data_path, resolution)
    if saved is not None and saved.get("u_scale") is not None:
        u_scale = float(saved["u_scale"]) if abs(float(saved["u_scale"]) - u_scale) < 1e-6 * u_scale \
            else u_scale
    model = dp.build_model(args).to(device)
    info = dp.load_weights(model, saved) if saved is not None else {"epoch": None}
    model.eval()
    rows = []
    for split in splits:
        ds = SparseDarcyDataset(data_path, split, resolution, n_obs, 123, u_scale)
        coords = torch.from_numpy(ds.coords).to(device)
        n = len(ds) if limit <= 0 else min(limit, len(ds))
        tot = {"all": 0.0, "smooth": 0.0, "true_all": 0.0, "true_smooth": 0.0}
        cnt = {"all": 0, "smooth": 0}
        side_p = torch.zeros(4, dtype=torch.float64)
        side_t = torch.zeros(4, dtype=torch.float64)
        rel, edge_err, core_err = [], [], []
        for s in range(0, n, batch):
            items = [ds[i] for i in range(s, min(s + batch, n))]
            b = {k: torch.stack([it[k] for it in items]).to(device) for k in items[0]}
            full = dp.predict_points(model, b, coords, chunk).reshape(len(items), resolution, resolution)
            u_hat = (full.double() * u_scale)
            u_true = (b["u"].double() * u_scale).reshape_as(u_hat)
            a = b["a"].double().reshape_as(u_hat)
            for key, u in (("", u_hat), ("true_", u_true)):
                Lu = dp.operator(u, a)
                sm = ~dp.jump_mask(a)
                tot[key + "all"] += float(Lu.sum()); tot[key + "smooth"] += float((Lu * sm).sum())
                if key == "":
                    cnt["all"] += Lu.numel(); cnt["smooth"] += int(sm.sum())
            side_p += side_fluxes(u_hat, a).sum(0).cpu()
            side_t += side_fluxes(u_true, a).sum(0).cpu()
            err = (u_hat - u_true)
            norm = u_true.flatten(1).norm(dim=1)
            rel.append((err.flatten(1).norm(dim=1) / norm).cpu())
            mask = torch.zeros(resolution, resolution, dtype=torch.bool, device=device)
            mask[:band, :] = mask[-band:, :] = mask[:, :band] = mask[:, -band:] = True
            edge_err.append((err[:, mask].norm(dim=1) / norm).cpu())
            core_err.append((err[:, ~mask].norm(dim=1) / norm).cpu())
        sp, st = (side_p / n).tolist(), (side_t / n).tolist()
        rows.append({
            "label": label, "method": method, "split": split, "n_fields": n,
            "epoch": info.get("epoch"),
            "f_closed": tot["all"] / cnt["all"], "f_closed_smooth": tot["smooth"] / cnt["smooth"],
            "f_true_fields": tot["true_all"] / cnt["all"],
            "f_true_fields_smooth": tot["true_smooth"] / cnt["smooth"],
            "rel_l2": float(torch.cat(rel).mean()),
            "edge_band_rel_l2": float(torch.cat(edge_err).mean()),
            "core_rel_l2": float(torch.cat(core_err).mean()),
            "side_pred": sp, "side_true": st,
            "side_pred_sum_check": sum(sp),
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ckpt", action="append", default=[], help="METHOD:LABEL=PATH (repeatable)")
    p.add_argument("--random_init", choices=["pet", "rpet"], help="smoke test with random weights")
    p.add_argument("--splits", default="val,train")
    p.add_argument("--resolution", type=int, default=141)
    p.add_argument("--n_obs", type=int, default=1000)
    p.add_argument("--limit", type=int, default=0, help="fields per split (0 = all)")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--band", type=int, default=5, help="boundary band width in pixels")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(a.gpu)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    jobs = []
    for spec in a.ckpt:
        head, path = spec.split("=", 1)
        method, label = head.split(":", 1)
        jobs.append((label, method, str(Path(path).expanduser())))
    if a.random_init:
        jobs.append((f"{a.random_init}_random_init", a.random_init, ""))
    if not jobs:
        p.error("give at least one --ckpt or --random_init")

    rows = []
    for label, method, path in jobs:
        print(f"checking {label} ({method}) {path or 'random init'}", flush=True)
        rows += check_one(label, method, path, a.data_path, a.splits.split(","), a.resolution,
                          a.n_obs, device, a.gpu, a.chunk, a.batch, a.band, a.limit)
        r = rows[-1]
        print(f"  {r['split']}: f_closed {r['f_closed']:.4f} (true fields {r['f_true_fields']:.4f}), "
              f"rel L2 {r['rel_l2']:.4f}", flush=True)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["label", "method", "split", "n_fields", "epoch", "f_closed", "f_closed_smooth",
            "f_true_fields", "rel_l2", "edge_band_rel_l2", "core_rel_l2"]
    side_names = ["x_low", "x_high", "y_low", "y_high"]
    with open(out / "frozen_f_check.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys + [f"pred_{s}" for s in side_names] + [f"true_{s}" for s in side_names])
        for r in rows:
            w.writerow([r[k] for k in keys] + r["side_pred"] + r["side_true"])
    (out / "frozen_f_check.json").write_text(json.dumps({"args": vars(a), "rows": rows}, indent=2))

    lines = ["# Frozen-network f check (Step 3)", "",
             "f_closed = mean(L_h u_hat) over interior cells, the best f for the frozen network; "
             "f_true = the same for the true fields. Edge flux parts are listed as predicted / true "
             "(x_low, x_high, y_low, y_high); they add up to f.", "",
             "| checkpoint | split | n | f_closed | f_true | rel L2 | edge-band rel L2 | core rel L2 | edge flux pred / true |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fl = " ; ".join(f"{p_:.3f}/{t_:.3f}" for p_, t_ in zip(r["side_pred"], r["side_true"]))
        lines.append(f"| {r['label']} | {r['split']} | {r['n_fields']} | {r['f_closed']:.4f} | "
                     f"{r['f_true_fields']:.4f} | {r['rel_l2']:.4f} | {r['edge_band_rel_l2']:.4f} | "
                     f"{r['core_rel_l2']:.4f} | {fl} |")
    (out / "frozen_f_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Steps 1 and 2 of the "find only f" check (no model, no training).

Step 1 (oracle): plug the TRUE pressure fields into the discrete Darcy operator
    L_h u = -div(a grad u)   (same finite-volume stencil as darcy_pe.py)
and read f* = mean(L_h u). This is the best any method could do with this stencil.

Step 2 (damaged oracle): damage the true fields by a known amount and recompute f_hat =
mean(L_h u_damaged). It shows how accurate a reconstructed field must be before f_hat stays
near f*. Damage types (all keep u = 0 on the boundary):
  scale   u * (1 + eps)                       uniform amplitude error
  blur    Gaussian blur of u, sigma in pixels  smoothing error (what a network tends to do)
  smooth  eps * rms(u) * (random smooth field)  smooth error, zero mean
  noise   eps * rms(u) * white noise           pixel noise, zero mean
The achieved relative L2 error ||u_d - u|| / ||u|| (mean over fields) is reported next to
each f_hat, so the table can be compared with the models' test error (about 0.159).

Usage (from this folder; torch, numpy, scipy, matplotlib needed):
  python oracle_f_check.py --data_path <darcy_clean.npz> --out_dir ../../runs_new/darcy_pe/oracle
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "rpet_darcy"))  # unchanged R-PET copies, see SOURCE.md

from data_utils import SparseDarcyDataset, conservative_residual  # noqa: E402


def operator(u: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """L_h u = -div(a grad u) at interior cells, [B, H-2, W-2] (same as darcy_pe.operator)."""
    return conservative_residual(u, a) + 1.0


def jump_mask(a: torch.Tensor) -> torch.Tensor:
    c = a[:, 1:-1, 1:-1]
    return ((a[:, 2:, 1:-1] != c) | (a[:, :-2, 1:-1] != c)
            | (a[:, 1:-1, 2:] != c) | (a[:, 1:-1, :-2] != c))


def taper(n: int) -> np.ndarray:
    x = np.linspace(0.0, 1.0, n)
    return np.outer(np.sin(np.pi * x), np.sin(np.pi * x))


def damage(u: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    n = u.shape[-1]
    rms = np.sqrt((u ** 2).mean(axis=(1, 2), keepdims=True))
    if kind == "scale":
        return u * (1.0 + level)
    if kind == "blur":
        return np.stack([gaussian_filter(f, sigma=level, mode="constant") for f in u])
    if kind in ("smooth", "noise"):
        e = rng.standard_normal(u.shape)
        if kind == "smooth":
            e = np.stack([gaussian_filter(f, sigma=8.0, mode="constant") for f in e])
        e = e * taper(n)
        e = e / np.sqrt((e ** 2).mean(axis=(1, 2), keepdims=True))
        return u + level * rms * e
    raise ValueError(kind)


def estimate(u: np.ndarray, a: np.ndarray, u_true: np.ndarray, chunk: int = 64) -> dict:
    """f_hat from fields u: pooled mean of L_h u (all cells and smooth cells), per-field spread."""
    tot = cnt = stot = scnt = 0.0
    per = []
    for s in range(0, len(u), chunk):
        uu = torch.from_numpy(u[s:s + chunk])
        aa = torch.from_numpy(a[s:s + chunk])
        Lu = operator(uu, aa)
        sm = ~jump_mask(aa)
        tot += float(Lu.sum()); cnt += Lu.numel()
        stot += float((Lu * sm).sum()); scnt += int(sm.sum())
        per.append(Lu.mean(dim=(1, 2)))
    per = torch.cat(per).numpy()
    num = np.sqrt(((u - u_true) ** 2).sum(axis=(1, 2)))
    den = np.sqrt((u_true ** 2).sum(axis=(1, 2)))
    return {"f_all": tot / cnt, "f_smooth": stot / scnt,
            "f_field_median": float(np.median(per)), "f_field_sd": float(per.std()),
            "rel_l2": float((num / den).mean())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--resolution", type=int, default=141)
    p.add_argument("--max_fields", type=int, default=0, help="0 = all fields of the split")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    ds = SparseDarcyDataset(args.data_path, args.split, args.resolution, 1000, 123)
    u = np.ascontiguousarray(ds.u_phys, dtype=np.float64)
    a = np.ascontiguousarray(ds.a, dtype=np.float64)
    if args.max_fields:
        u, a = u[:args.max_fields], a[:args.max_fields]
    print(f"{args.split}: {len(u)} fields, resolution {u.shape[-1]}")

    rng = np.random.default_rng(args.seed)
    base = estimate(u, a, u)
    fstar = base["f_all"]
    rows = [{"kind": "oracle", "level": 0.0, **base}]
    grid = {"scale": [-0.16, -0.05, -0.01, 0.01, 0.05, 0.16],
            "blur": [0.5, 1.0, 2.0, 3.0, 5.0, 8.0],
            "smooth": [0.01, 0.05, 0.16, 0.5],
            "noise": [0.001, 0.01, 0.05, 0.16]}
    for kind, levels in grid.items():
        for lv in levels:
            rows.append({"kind": kind, "level": lv, **estimate(damage(u, kind, lv, rng), a, u)})
    for r in rows:
        r["f_err_pct_vs_oracle"] = 100.0 * abs(r["f_all"] - fstar) / fstar
        r["f_err_pct_vs_1"] = 100.0 * abs(r["f_all"] - 1.0)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["kind", "level", "rel_l2", "f_all", "f_smooth", "f_field_median", "f_field_sd",
            "f_err_pct_vs_oracle", "f_err_pct_vs_1"]
    with open(out / "oracle_f_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    (out / "oracle_f_check.json").write_text(json.dumps(
        {"args": vars(args), "n_fields": len(u), "f_star_all": base["f_all"],
         "f_star_smooth": base["f_smooth"], "rows": rows}, indent=2))

    lines = ["# Oracle f check (no model)", "",
             f"Split {args.split}, {len(u)} fields, resolution {u.shape[-1]}. Nominal f = 1.", "",
             f"**Step 1.** True fields give f* = {base['f_all']:.4f} (all cells), "
             f"{base['f_smooth']:.4f} (cells away from permeability jumps); per-field sd "
             f"{base['f_field_sd']:.4f}.", "",
             "**Step 2.** f_hat from damaged true fields (pooled mean of L_h u).", "",
             "| damage | level | rel L2 of field | f_hat (all cells) | f_hat (smooth cells) | per-field sd | err % vs 1 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows[1:]:
        lines.append(f"| {r['kind']} | {r['level']:g} | {r['rel_l2']:.4f} | {r['f_all']:.4f} | "
                     f"{r['f_smooth']:.4f} | {r['f_field_sd']:.3g} | {r['f_err_pct_vs_1']:.1f} |")
    (out / "oracle_f_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for kind in grid:
            sub = sorted([r for r in rows if r["kind"] == kind], key=lambda r: r["rel_l2"])
            ax.plot([r["rel_l2"] for r in sub], [r["f_all"] for r in sub], "o-", label=kind)
        ax.axvline(0.159, color="gray", ls="--", lw=1)
        ax.text(0.162, ax.get_ylim()[1], "models' test error 0.159", fontsize=7, va="top")
        ax.axhline(1.0, color="k", lw=0.8)
        ax.axhline(0.506, color="r", ls=":", lw=1)
        ax.text(0.002, 0.52, "PET result 0.506", color="r", fontsize=7)
        ax.set_xscale("symlog", linthresh=1e-3)
        ax.set_xlabel("relative L2 error of the field"); ax.set_ylabel("f_hat = mean(L_h u_damaged)")
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "oracle_f_check.png", dpi=150)
    except Exception as exc:  # plotting is optional
        print("plot skipped:", exc)


if __name__ == "__main__":
    main()

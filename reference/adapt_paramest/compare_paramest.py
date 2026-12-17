#!/usr/bin/env python3
"""
PET vs ADAPT — Parameter Estimation Comparison
==============================================

Treats ν (viscosity) as an unknown parameter and runs both variants:

  • PET   : --delta_off   (no Δ;  ν̂ must absorb any misspecification)
  • ADAPT : --delta_on    (Δ + orthogonality regularizer;
                            ν̂ ⊥ Δ, so ν̂ recovers ν_true)

Optionally injects a known, model-unknown forcing  f(x,y,t)  to create the
identifiability problem ADAPT is designed to solve  (use --miss_strength > 0).

Saves
-----
  out_dir/pet_eval.npz       full-snapshot prediction + Δ (zeros) + ν̂
  out_dir/adapt_eval.npz     full-snapshot prediction + Δ + ν̂
  out_dir/pet_history.npz    training curves incl. ν̂ trajectory
  out_dir/adapt_history.npz  training curves incl. ν̂ trajectory
  out_dir/summary.json       headline metrics including ν̂ recovery

Then calls plot_paramest.py for the visual comparison.

Examples
--------
Clean (no injected misspecification) — ADAPT and PET should both recover ν:
  python compare_paramest.py --steps 2000 --nu_init 0.005 --device cuda

Misspecified physics (the headline experiment):
  python compare_paramest.py --steps 5000 --nu_init 0.005 \\
      --miss_strength 0.1 --device cuda
"""
import os
import json
import argparse
import time

import numpy as np
import torch

from utils import CylinderWakeData, to_device, set_seed, ensure_dir
from train_paramest import (
    train, eval_full_snapshot, PATDiscrepancyNS,
    ns_derivatives, ns_residuals_from_derivs, injected_forcing,
)
from model import PATConfig


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(
        description="PET vs ADAPT parameter-estimation driver")

    # Shared
    ap.add_argument("--data_path", type=str, default="../cylinder_nektar_wake.mat")
    ap.add_argument("--device",    type=str, default="cuda")
    ap.add_argument("--seed",      type=int, default=0)
    ap.add_argument("--out_dir",   type=str, default="./paramest_out")

    # Physics & truth
    ap.add_argument("--Re",    type=float, default=100.0,
                    help="True Reynolds number (defines ν_true = 1/Re).")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--mode",  type=str,   default="physics",
                    choices=["physics", "pure"])

    # Parameter estimation
    ap.add_argument("--nu_init",  type=float, default=0.005,
                    help="Initial ν̂.  Default 0.005 (Re=200) is 50%% below "
                         "ν_true(Re=100)=0.01 — a meaningful starting bias.")
    ap.add_argument("--nu_lr",    type=float, default=1e-3)
    ap.add_argument("--miss_strength", type=float, default=0.0,
                    help="Injected misspecification strength (default 0).")

    # Training data
    ap.add_argument("--n_train",  type=int, default=2500)
    ap.add_argument("--n_colloc", type=int, default=5000)

    # Backbone loss weights
    ap.add_argument("--w_data", type=float, default=0.1)
    ap.add_argument("--w_p",    type=float, default=1.0)
    ap.add_argument("--w_pde",  type=float, default=1.0)
    ap.add_argument("--w_cont", type=float, default=1.0)

    # Δ network (used for ADAPT only)
    ap.add_argument("--disc_hidden",   type=int,   default=64)
    ap.add_argument("--disc_depth",    type=int,   default=3)
    ap.add_argument("--disc_sigma",    type=float, default=0.3)
    ap.add_argument("--disc_lr_ratio", type=float, default=0.1)

    # Structured regularizer weights (ADAPT only)
    ap.add_argument("--lam_s",     type=float, default=0.01)
    ap.add_argument("--lam_l",     type=float, default=0.01)
    ap.add_argument("--lam_o_max", type=float, default=1.0)
    ap.add_argument("--k_warm",        type=int,   default=500)
    ap.add_argument("--k_ramp",        type=int,   default=1000)
    ap.add_argument("--tighten_every", type=int,   default=500)
    ap.add_argument("--tighten_beta",  type=float, default=1.5)
    ap.add_argument("--orth_tol",      type=float, default=1e-4)

    # Backbone arch (shared)
    ap.add_argument("--n_layer",          type=int,  default=6)
    ap.add_argument("--n_head",           type=int,  default=8)
    ap.add_argument("--n_embd",           type=int,  default=256)
    ap.add_argument("--dropout",          type=float, default=0.1)
    ap.add_argument("--use_checkpointing", action="store_true")

    # Optimizer (shared)
    ap.add_argument("--steps",        type=int,   default=3000)
    ap.add_argument("--lr",           type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup",       type=int,   default=200)
    ap.add_argument("--grad_clip",    type=float, default=1.0)

    # Logging / saving
    ap.add_argument("--print_every",        type=int, default=50)
    ap.add_argument("--eval_every",         type=int, default=200)
    ap.add_argument("--eval_t_index",       type=int, default=100)
    ap.add_argument("--residual_batch_size",type=int, default=1000)
    ap.add_argument("--save_every",         type=int, default=1000000)

    # Plotting
    ap.add_argument("--skip_plot", action="store_true")

    return ap.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Build a train_paramest.train()-compatible args namespace
# ─────────────────────────────────────────────────────────────────────────────
def build_train_args(cli, delta_off: bool, tag: str, out_dir: str):
    ns = argparse.Namespace(**vars(cli))
    ns.delta_off = delta_off
    ns.save_path = os.path.join(out_dir, f"{tag}_ckpt.pt")
    return ns


# ─────────────────────────────────────────────────────────────────────────────
# Snapshot evaluation: full grids of truth/pred/Δ + the residual diagnostics
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_for_plot(model, data, device, t_index: int, nu_true: float,
                      batch_query: int = 8192, residual_batch_size: int = 1000):
    model.eval()
    nu_hat = float(model.nu_hat.item())
    xyt_all, uvp_all = data.snapshot(t_index)
    N = xyt_all.shape[0]

    ctx_pos  = to_device(xyt_all, device).unsqueeze(0)
    ctx_feat = to_device(uvp_all[:, 0:2], device).unsqueeze(0)
    xyt_q    = to_device(xyt_all, device).unsqueeze(0)

    preds, deltas = [], []
    with torch.no_grad():
        for i in range(0, N, batch_query):
            uvp_i, d_i, _ = model(ctx_feat, ctx_pos, xyt_q[:, i:i+batch_query])
            preds.append(uvp_i)
            deltas.append(d_i)
    uvp_pred   = torch.cat(preds,  dim=1).squeeze(0).cpu().numpy()
    delta_pred = torch.cat(deltas, dim=1).squeeze(0).cpu().numpy()
    uvp_true   = uvp_all

    err = uvp_pred - uvp_true
    mse_u = float(np.mean(err[:, 0] ** 2))
    mse_v = float(np.mean(err[:, 1] ** 2))
    mse_p = float(np.mean(err[:, 2] ** 2))
    mse_total = (mse_u + mse_v + mse_p) / 3.0

    def rel_l2(p, t):
        return float(np.linalg.norm(p - t) / max(np.linalg.norm(t), 1e-12))
    rel_u = rel_l2(uvp_pred[:, 0], uvp_true[:, 0])
    rel_v = rel_l2(uvp_pred[:, 1], uvp_true[:, 1])
    rel_p = rel_l2(uvp_pred[:, 2], uvp_true[:, 2])

    # Residuals.  Two flavors:
    #   • clean : F(u; ν̂) only  ←  the physics-fidelity diagnostic
    #   • aug   : F(u; ν̂) + Δ   ←  the training objective
    nu_hat_t = model.nu_hat.detach()
    residual_clean, residual_aug = [], []
    with torch.enable_grad():
        for i in range(0, N, residual_batch_size):
            xb = xyt_q[:, i:i+residual_batch_size].clone().requires_grad_(True)
            uvp_b, d_b, _ = model(ctx_feat, ctx_pos, xb)
            derivs = ns_derivatives(uvp_b, xb)
            r_u_c, r_v_c, r_c = ns_residuals_from_derivs(derivs, nu_hat_t, delta=None)
            r_u_a, r_v_a, _   = ns_residuals_from_derivs(derivs, nu_hat_t, delta=d_b)
            residual_clean.append(
                (r_u_c.square().mean() + r_v_c.square().mean()
                 + r_c.square().mean()).item())
            residual_aug.append(
                (r_u_a.square().mean() + r_v_a.square().mean()
                 + r_c.square().mean()).item())
            del xb, uvp_b, d_b, derivs

    return {
        "x":           xyt_all[:, 0],
        "y":           xyt_all[:, 1],
        "t":           xyt_all[0, 2],
        "uvp_true":    uvp_true,
        "uvp_pred":    uvp_pred,
        "delta_pred":  delta_pred,
        "abs_err":     np.abs(err),
        "mse_u":       mse_u,
        "mse_v":       mse_v,
        "mse_p":       mse_p,
        "mse_total":   mse_total,
        "rel_l2_u":    rel_u,
        "rel_l2_v":    rel_v,
        "rel_l2_p":    rel_p,
        "pde_clean":   float(np.mean(residual_clean)),
        "pde_aug":     float(np.mean(residual_aug)),
        "delta_norm":  float(np.mean(np.abs(delta_pred))),
        "nu_hat":      nu_hat,
        "nu_true":     float(nu_true),
        "nu_abs_err":  abs(nu_hat - float(nu_true)),
        "nu_rel_err":  abs(nu_hat - float(nu_true)) / max(float(nu_true), 1e-12),
    }


def history_to_npz(history: dict, path: str):
    arrs = {k: np.array(v, dtype=np.float64) for k, v in history.items() if len(v) > 0}
    np.savez(path, **arrs)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    cli = parse_args()
    os.makedirs(cli.out_dir, exist_ok=True)
    device  = torch.device(cli.device)
    nu_true = 1.0 / cli.Re

    summary = {"settings": vars(cli), "nu_true": nu_true, "runs": {}}

    print(f"\nGround-truth ν_true = {nu_true:.6f}  (Re={cli.Re})")
    print(f"Starting from   ν_init = {cli.nu_init:.6f}   "
          f"(rel.err = {abs(cli.nu_init - nu_true) / nu_true:.2%})")
    print(f"Misspec. strength = {cli.miss_strength}")

    # ──────────────────────────────────────────────────────────────────
    # 1. PET
    # ──────────────────────────────────────────────────────────────────
    print("\n" + "#" * 72)
    print("#  Run 1/2  :  PET  (--delta_off)")
    print("#" * 72)
    pet_args = build_train_args(cli, delta_off=True, tag="pet", out_dir=cli.out_dir)
    t0 = time.time()
    pet_model, pet_history, data, _ = train(pet_args)
    pet_train_time = time.time() - t0

    pet_eval = evaluate_for_plot(
        pet_model, data, device,
        t_index=cli.eval_t_index, nu_true=nu_true,
        residual_batch_size=cli.residual_batch_size)

    np.savez(os.path.join(cli.out_dir, "pet_eval.npz"), **{
        k: v for k, v in pet_eval.items() if isinstance(v, np.ndarray) or np.isscalar(v)
    })
    history_to_npz(pet_history, os.path.join(cli.out_dir, "pet_history.npz"))

    summary["runs"]["PET"] = {
        "train_time_s": pet_train_time,
        **{k: pet_eval[k] for k in [
            "mse_u", "mse_v", "mse_p", "mse_total",
            "rel_l2_u", "rel_l2_v", "rel_l2_p",
            "pde_clean", "pde_aug",
            "nu_hat", "nu_abs_err", "nu_rel_err",
            "delta_norm",
        ]},
    }

    del pet_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ──────────────────────────────────────────────────────────────────
    # 2. ADAPT
    # ──────────────────────────────────────────────────────────────────
    print("\n" + "#" * 72)
    print("#  Run 2/2  :  ADAPT  (Δ + R_s + R_l + R_o)")
    print("#" * 72)
    adapt_args = build_train_args(cli, delta_off=False, tag="adapt", out_dir=cli.out_dir)
    t0 = time.time()
    adapt_model, adapt_history, _, _ = train(adapt_args)
    adapt_train_time = time.time() - t0

    adapt_eval = evaluate_for_plot(
        adapt_model, data, device,
        t_index=cli.eval_t_index, nu_true=nu_true,
        residual_batch_size=cli.residual_batch_size)

    np.savez(os.path.join(cli.out_dir, "adapt_eval.npz"), **{
        k: v for k, v in adapt_eval.items() if isinstance(v, np.ndarray) or np.isscalar(v)
    })
    history_to_npz(adapt_history, os.path.join(cli.out_dir, "adapt_history.npz"))

    summary["runs"]["ADAPT"] = {
        "train_time_s": adapt_train_time,
        **{k: adapt_eval[k] for k in [
            "mse_u", "mse_v", "mse_p", "mse_total",
            "rel_l2_u", "rel_l2_v", "rel_l2_p",
            "pde_clean", "pde_aug",
            "nu_hat", "nu_abs_err", "nu_rel_err",
            "delta_norm",
        ]},
    }

    # ──────────────────────────────────────────────────────────────────
    # 3. Summary
    # ──────────────────────────────────────────────────────────────────
    with open(os.path.join(cli.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 76)
    print(f"  ν_true = {nu_true:.6f}   ν_init = {cli.nu_init:.6f}   "
          f"miss_strength = {cli.miss_strength}")
    print("=" * 76)
    print(f"{'Metric':<18}{'PET':>20}{'ADAPT':>20}{'ADAPT−PET':>18}")
    print("-" * 76)
    keys = [("nu_hat",     "%.6f"),
            ("nu_abs_err", "%.3e"),
            ("nu_rel_err", "%.2%"),
            ("mse_total",  "%.3e"),
            ("pde_clean",  "%.3e"),
            ("delta_norm", "%.3e")]
    for k, fmt in keys:
        p, a = summary["runs"]["PET"][k], summary["runs"]["ADAPT"][k]
        if fmt.endswith("%"):
            pstr, astr, dstr = f"{p:.2%}", f"{a:.2%}", f"{a-p:+.2%}"
        else:
            pstr, astr, dstr = fmt % p, fmt % a, fmt % (a - p)
        print(f"{k:<18}{pstr:>20}{astr:>20}{dstr:>18}")
    print("=" * 76)
    print(f"\nResults written to: {os.path.abspath(cli.out_dir)}")

    # ──────────────────────────────────────────────────────────────────
    # 4. Plot
    # ──────────────────────────────────────────────────────────────────
    if not cli.skip_plot:
        try:
            from plot_paramest import make_all_plots
            make_all_plots(cli.out_dir)
        except Exception as e:
            print(f"[warn] plot_paramest failed: {e}")


if __name__ == "__main__":
    main()

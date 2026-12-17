#!/usr/bin/env python3
"""
plot_paramest.py — visual comparison of PET vs ADAPT under parameter estimation.

Reads:
    {out_dir}/pet_eval.npz
    {out_dir}/adapt_eval.npz
    {out_dir}/pet_history.npz
    {out_dir}/adapt_history.npz
    {out_dir}/summary.json

Writes (to {out_dir}/figures/):
    01_nu_trajectory.png       ν̂ vs step + |ν̂ − ν_true| vs step  (★ headline)
    02_reconstruction.png      truth | PET | ADAPT  predictions and errors
    03_delta_field.png         ADAPT's Δ field overlaid on the injected
                               forcing template (sanity check that Δ ≈ −f)
    04_training_curves.png     loss, eval MSE, clean PDE residual, |Δ|
    05_metrics_bar.png         headline scalar comparison
"""
import os
import json
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────
def points_to_grid(x, y, vals):
    xr, yr = np.round(x, 10), np.round(y, 10)
    xu, yu = np.unique(xr), np.unique(yr)
    nx, ny = len(xu), len(yu)
    x2i = {v: i for i, v in enumerate(xu)}
    y2j = {v: j for j, v in enumerate(yu)}
    grid = np.full((ny, nx), np.nan, dtype=np.float64)
    for xi, yi, val in zip(xr, yr, vals):
        grid[y2j[yi], x2i[xi]] = val
    extent = [float(xu.min()), float(xu.max()),
              float(yu.min()), float(yu.max())]
    return grid, extent


def _imshow(ax, grid, extent, cmap, title,
            vmin=None, vmax=None, divergent=False, center=0.0):
    if divergent:
        a = max(abs(np.nanmin(grid) - center), abs(np.nanmax(grid) - center))
        a = max(a, 1e-12)
        norm = TwoSlopeNorm(vcenter=center, vmin=center - a, vmax=center + a)
        im = ax.imshow(grid, origin="lower", aspect="auto", extent=extent,
                       cmap=cmap, norm=norm, interpolation="bilinear")
    else:
        im = ax.imshow(grid, origin="lower", aspect="auto", extent=extent,
                       cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _load(out_dir):
    pet     = dict(np.load(os.path.join(out_dir, "pet_eval.npz")))
    adapt   = dict(np.load(os.path.join(out_dir, "adapt_eval.npz")))
    pet_h   = dict(np.load(os.path.join(out_dir, "pet_history.npz")))
    adapt_h = dict(np.load(os.path.join(out_dir, "adapt_history.npz")))
    with open(os.path.join(out_dir, "summary.json")) as f:
        summary = json.load(f)
    return pet, adapt, pet_h, adapt_h, summary


# ─────────────────────────────────────────────────────────────────────────────
# ★ Figure 1 — ν̂ recovery trajectory (the headline figure)
# ─────────────────────────────────────────────────────────────────────────────
def fig_nu_trajectory(pet_h, adapt_h, summary, save_path):
    """
    Top row    : ν̂(step) with ν_true horizontal line, overlaid PET vs ADAPT
    Bottom row : |ν̂ − ν_true| / ν_true vs step  (log scale)

    Shows how the unknown parameter approaches the true value during training,
    side-by-side for PET and ADAPT.
    """
    nu_true = float(summary["nu_true"])
    nu_init = float(summary["settings"]["nu_init"])
    miss    = float(summary["settings"]["miss_strength"])

    pet_steps,   pet_nu   = pet_h["step"],   pet_h["nu_hat"]
    adapt_steps, adapt_nu = adapt_h["step"], adapt_h["nu_hat"]
    pet_relerr   = pet_h["nu_rel_err"]
    adapt_relerr = adapt_h["nu_rel_err"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    # ─── ν̂ trajectory
    ax = axes[0]
    ax.axhline(nu_true, ls="--", color="black", lw=1.6,
               label=f"ν_true = {nu_true:.5f}")
    ax.axhline(nu_init, ls=":",  color="gray",  lw=1.0,
               label=f"ν_init = {nu_init:.5f}")
    ax.plot(pet_steps,   pet_nu,   "-",  lw=2.0, color="#1f77b4", label="PET")
    ax.plot(adapt_steps, adapt_nu, "-",  lw=2.0, color="#d62728", label="ADAPT")

    # Mark final ν̂
    pet_nu_f, adapt_nu_f = float(pet_nu[-1]), float(adapt_nu[-1])
    ax.scatter([pet_steps[-1]],   [pet_nu_f],   s=70, color="#1f77b4",
               zorder=5, edgecolor="black")
    ax.scatter([adapt_steps[-1]], [adapt_nu_f], s=70, color="#d62728",
               zorder=5, edgecolor="black")
    ax.annotate(f"  ν̂={pet_nu_f:.5f}",   (pet_steps[-1],   pet_nu_f),
                color="#1f77b4", fontsize=9, va="center")
    ax.annotate(f"  ν̂={adapt_nu_f:.5f}", (adapt_steps[-1], adapt_nu_f),
                color="#d62728", fontsize=9, va="center")

    ax.set_ylabel("ν̂  (viscosity estimate)")
    ttl = f"Parameter recovery during training   |   ν_true = {nu_true:.5f}"
    if miss != 0.0:
        ttl += f"   |   injected misspec strength = {miss}"
    ax.set_title(ttl, fontsize=11)
    ax.grid(alpha=0.3); ax.legend(loc="best")

    # ─── relative error
    ax = axes[1]
    # Guard against zero values when plotting on log scale.
    eps = 1e-10
    ax.semilogy(pet_steps,   np.clip(pet_relerr,   eps, None),
                "-", lw=2.0, color="#1f77b4", label="PET")
    ax.semilogy(adapt_steps, np.clip(adapt_relerr, eps, None),
                "-", lw=2.0, color="#d62728", label="ADAPT")
    init_rel = abs(nu_init - nu_true) / max(nu_true, 1e-12)
    ax.axhline(init_rel, ls=":", color="gray", lw=1.0,
               label=f"initial rel.err = {init_rel:.2%}")
    ax.set_xlabel("training step")
    ax.set_ylabel("|ν̂ − ν_true| / ν_true   (log)")
    ax.set_title("Relative error in viscosity estimate", fontsize=11)
    ax.grid(alpha=0.3, which="both"); ax.legend(loc="best")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Reconstruction panels
# ─────────────────────────────────────────────────────────────────────────────
def fig_reconstruction(pet, adapt, summary, save_path):
    x, y = pet["x"], pet["y"]
    uvp_true  = pet["uvp_true"]
    uvp_pet   = pet["uvp_pred"]
    uvp_adapt = adapt["uvp_pred"]
    err_pet   = np.abs(uvp_pet   - uvp_true)
    err_adapt = np.abs(uvp_adapt - uvp_true)

    fig, axes = plt.subplots(3, 5, figsize=(20, 9.5))
    for i, name in enumerate(["u", "v", "p"]):
        t_grid, ext = points_to_grid(x, y, uvp_true[:, i])
        p_grid, _   = points_to_grid(x, y, uvp_pet[:,  i])
        a_grid, _   = points_to_grid(x, y, uvp_adapt[:, i])
        _imshow(axes[i, 0], t_grid, ext, "RdBu_r", f"Truth — {name}",  divergent=True)
        _imshow(axes[i, 1], p_grid, ext, "RdBu_r", f"PET — {name}",    divergent=True)
        _imshow(axes[i, 2], a_grid, ext, "RdBu_r", f"ADAPT — {name}",  divergent=True)

        ep_grid, _ = points_to_grid(x, y, err_pet[:,   i])
        ea_grid, _ = points_to_grid(x, y, err_adapt[:, i])
        emax = float(np.nanmax([ep_grid, ea_grid]))
        _imshow(axes[i, 3], ep_grid, ext, "hot", f"|err| PET — {name}",
                vmin=0.0, vmax=emax)
        _imshow(axes[i, 4], ea_grid, ext, "hot", f"|err| ADAPT — {name}",
                vmin=0.0, vmax=emax)

    pet_r, adapt_r = summary["runs"]["PET"], summary["runs"]["ADAPT"]
    fig.suptitle(
        f"Snapshot reconstruction  |  t-index={int(summary['settings']['eval_t_index'])}  |  "
        f"ν_true={summary['nu_true']:.5f}\n"
        f"PET:   ν̂={pet_r['nu_hat']:.5f} (err={pet_r['nu_rel_err']:.2%})   "
        f"MSE={pet_r['mse_total']:.3e}    "
        f"ADAPT: ν̂={adapt_r['nu_hat']:.5f} (err={adapt_r['nu_rel_err']:.2%})   "
        f"MSE={adapt_r['mse_total']:.3e}",
        fontsize=11, y=1.00)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Δ field + injected forcing reference
# ─────────────────────────────────────────────────────────────────────────────
def fig_delta_field(pet, adapt, summary, save_path):
    """
    Top    row : Δ_u, Δ_v   from ADAPT  (PET would be 0; omitted for clarity)
    Bottom row : the injected forcing pattern f_u, f_v at this snapshot
                 (i.e. what Δ *should* be cancelling, up to sign).
    """
    x, y = pet["x"], pet["y"]
    delta_adapt = adapt["delta_pred"]
    miss = float(summary["settings"]["miss_strength"])
    t_snap = float(adapt["t"])

    # Reconstruct the injected forcing at this snapshot for reference
    envelope = np.exp(-((x - 2.0) ** 2 + y ** 2) / 2.0)
    f_u = miss * envelope * np.sin(t_snap)
    f_v = miss * envelope * np.cos(t_snap)

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))

    # Δ field
    for i, name in enumerate(["Δ_u", "Δ_v", "Δ_p"]):
        g, ext = points_to_grid(x, y, delta_adapt[:, i])
        _imshow(axes[0, i], g, ext, "PuOr", f"ADAPT {name}", divergent=True)

    # Injected f reference (top-left of bottom row), plus duplicate Δ_u for
    # visual comparison and an overlay of |Δ_u + f_u| (mismatch).
    g_fu, ext = points_to_grid(x, y, f_u)
    g_fv, _   = points_to_grid(x, y, f_v)
    _imshow(axes[1, 0], g_fu, ext, "PuOr", f"injected  f_u  (strength={miss})",
            divergent=True)
    _imshow(axes[1, 1], g_fv, ext, "PuOr", f"injected  f_v  (strength={miss})",
            divergent=True)

    # Mismatch: ideally ADAPT learns Δ ≈ −f, so |Δ + f| is the residual error
    # of the discrepancy decomposition.
    delta_plus_f_u, _ = points_to_grid(x, y, delta_adapt[:, 0] + f_u)
    _imshow(axes[1, 2], np.abs(delta_plus_f_u), ext, "hot",
            "|Δ_u + f_u|   (ideal = 0)",
            vmin=0.0)

    sub = (f"|Δ|_mean = {summary['runs']['ADAPT']['delta_norm']:.3e}"
           + (f"   (no misspec injected — Δ should be ~0)"
              if miss == 0.0 else
              f"   (misspec strength = {miss};  ideal Δ ≈ −f)"))
    fig.suptitle(f"Discrepancy field at snapshot t = {t_snap:.3f}\n{sub}",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — Training curves
# ─────────────────────────────────────────────────────────────────────────────
def fig_training_curves(pet_h, adapt_h, summary, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # (0,0) total loss
    ax = axes[0, 0]
    if "step" in pet_h:
        ax.semilogy(pet_h["step"],   pet_h["loss"],   label="PET",   color="#1f77b4")
    if "step" in adapt_h:
        ax.semilogy(adapt_h["step"], adapt_h["loss"], label="ADAPT", color="#d62728")
    ax.set_xlabel("step"); ax.set_ylabel("total training loss (log)")
    ax.set_title("Total loss"); ax.grid(alpha=0.3); ax.legend()

    # (0,1) eval MSE
    ax = axes[0, 1]
    if "eval_step" in pet_h:
        ax.semilogy(pet_h["eval_step"],   pet_h["eval_mse"],
                    "o-", label="PET",   color="#1f77b4")
    if "eval_step" in adapt_h:
        ax.semilogy(adapt_h["eval_step"], adapt_h["eval_mse"],
                    "s-", label="ADAPT", color="#d62728")
    ax.set_xlabel("step"); ax.set_ylabel("eval MSE (log)")
    ax.set_title("Snapshot reconstruction MSE"); ax.grid(alpha=0.3); ax.legend()

    # (1,0) clean PDE residual
    ax = axes[1, 0]
    if "eval_step" in pet_h:
        ax.semilogy(pet_h["eval_step"],   pet_h["eval_pde_clean"],
                    "o-", label="PET",   color="#1f77b4")
    if "eval_step" in adapt_h:
        ax.semilogy(adapt_h["eval_step"], adapt_h["eval_pde_clean"],
                    "s-", label="ADAPT", color="#d62728")
    ax.set_xlabel("step"); ax.set_ylabel("‖F(u; ν̂)‖²  (log)")
    ax.set_title("Clean PDE residual (physics fidelity at ν̂)")
    ax.grid(alpha=0.3); ax.legend()

    # (1,1) |Δ| growth
    ax = axes[1, 1]
    if "step" in adapt_h and "delta_norm" in adapt_h:
        ax.semilogy(adapt_h["step"], np.clip(adapt_h["delta_norm"], 1e-15, None),
                    label="ADAPT", color="#d62728")
    ax.axhline(1e-12, ls=":", color="#1f77b4", label="PET (Δ ≡ 0)")
    ax.set_xlabel("step"); ax.set_ylabel("|Δ|_mean (log)")
    ax.set_title("Discrepancy magnitude")
    ax.grid(alpha=0.3); ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 — Headline metric bars
# ─────────────────────────────────────────────────────────────────────────────
def fig_metrics_bar(summary, save_path):
    keys = [
        ("nu_rel_err", "|ν̂−ν|/ν"),
        ("mse_u",      "MSE u"),
        ("mse_v",      "MSE v"),
        ("mse_p",      "MSE p"),
        ("mse_total",  "MSE total"),
        ("rel_l2_u",   "Rel-L² u"),
        ("pde_clean",  "clean PDE"),
        ("delta_norm", "|Δ|_mean"),
    ]
    pet_vals   = [summary["runs"]["PET"][k]   for k, _ in keys]
    adapt_vals = [summary["runs"]["ADAPT"][k] for k, _ in keys]
    labels     = [lbl for _, lbl in keys]
    x = np.arange(len(keys))
    w = 0.38

    fig, ax = plt.subplots(figsize=(12, 4.8))
    eps = 1e-15
    b1 = ax.bar(x - w/2, np.clip(pet_vals,   eps, None), w,
                label="PET",   color="#1f77b4")
    b2 = ax.bar(x + w/2, np.clip(adapt_vals, eps, None), w,
                label="ADAPT", color="#d62728")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("value (log scale, lower is better)")
    nu_true = summary["nu_true"]
    miss    = summary["settings"]["miss_strength"]
    ax.set_title(f"PET vs ADAPT — headline metrics   "
                 f"(ν_true={nu_true:.5f}, miss={miss})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            ax.annotate(f"{h:.2e}",
                        xy=(r.get_x() + r.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
def make_all_plots(out_dir: str):
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    pet, adapt, pet_h, adapt_h, summary = _load(out_dir)
    print("Producing parameter-estimation comparison figures:")
    fig_nu_trajectory  (pet_h, adapt_h, summary,
                        os.path.join(fig_dir, "01_nu_trajectory.png"))
    fig_reconstruction (pet, adapt, summary,
                        os.path.join(fig_dir, "02_reconstruction.png"))
    fig_delta_field    (pet, adapt, summary,
                        os.path.join(fig_dir, "03_delta_field.png"))
    fig_training_curves(pet_h, adapt_h, summary,
                        os.path.join(fig_dir, "04_training_curves.png"))
    fig_metrics_bar    (summary,
                        os.path.join(fig_dir, "05_metrics_bar.png"))
    print(f"\nAll figures saved under: {os.path.abspath(fig_dir)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="./paramest_out")
    args = ap.parse_args()
    make_all_plots(args.out_dir)

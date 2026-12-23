#!/usr/bin/env python3
"""Shared measurement code for the PE-RPET plan (Claude_PE_RPET.md), Darcy steps.

Nothing here trains anything. It holds
  * field_stats / finalize_stats   model-free residual, mean L_h(u), mask and interface statistics
  * evaluate_set                   evaluate a model on a fixed list of dataset indices
  * gradient_diagnostics           gradient norms of the data / boundary / physics terms on the
                                   SAME network parameters, on one fixed batch
  * file / git / environment helpers for run.json

Units. u_hat and u in `evaluate_set` / `field_stats` are PHYSICAL pressure (network output times
u_scale). The data loss is on NORMALIZED pressure (pressure / u_scale); the boundary and physics
losses are on PHYSICAL pressure. Column names carry the unit; nothing is converted silently.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402  (also puts rpet_darcy on sys.path)

UNITS = {
    "data_loss": "normalized pressure (p / u_scale), squared",
    "bc_loss": "physical pressure, squared",
    "pde_loss": "physical units: (L_h u - f)^2 with L_h = -div(a grad .)",
    "pressure_error": "physical pressure",
    "f": "source term, physical units",
}


# ----------------------------------------------------------------------------------------
# model-free statistics
# ----------------------------------------------------------------------------------------
def field_stats(pred: torch.Tensor, true: torch.Tensor, a: torch.Tensor, f: float,
                exclude_jump: bool) -> dict:
    """Sums over a batch. pred, true, a: [B, n, n] (pred/true physical pressure)."""
    b, n, _ = pred.shape
    jump = dp.jump_mask(a)                                   # [B, n-2, n-2] bool
    act = (~jump) if exclude_jump else torch.ones_like(jump)
    actd = act.double()
    lp = dp.operator(pred, a).double()
    lt = dp.operator(true, a).double()
    rp, rt = lp - f, lt - f
    iface = torch.zeros(b, n, n, dtype=torch.bool, device=pred.device)
    iface[:, 1:-1, 1:-1] = jump
    ifd = iface.double()
    err2 = (pred - true).double().square()
    t2 = true.double().square()
    return {
        "n_samples": float(b), "n_points": float(b * n * n),
        "cells_interior": float(lp.numel()), "cells_active": float(actd.sum()),
        "jump_cells": float(jump.sum()), "interface_points": float(ifd.sum()),
        "lp_all": float(lp.sum()), "lp_act": float((lp * actd).sum()),
        "rp2_all": float(rp.square().sum()), "rp2_act": float((rp.square() * actd).sum()),
        "lt_all": float(lt.sum()), "lt_act": float((lt * actd).sum()),
        "rt2_all": float(rt.square().sum()), "rt2_act": float((rt.square() * actd).sum()),
        "err2_total": float(err2.sum()), "true2_total": float(t2.sum()),
        "err2_iface": float((err2 * ifd).sum()), "true2_iface": float((t2 * ifd).sum()),
        "true2_away": float((t2 * (1 - ifd)).sum()),
    }


def _div(a: float, b: float):
    return a / b if b > 0 else None


def finalize_stats(s: dict) -> dict:
    """Turn summed statistics into the reported numbers (pooled over all samples)."""
    ci, ca = s["cells_interior"], s["cells_active"]
    pts, ifp = s["n_points"], s["interface_points"]
    err2_away = s["err2_total"] - s["err2_iface"]
    out = {
        "n_samples": int(s["n_samples"]),
        "mask_interior_cells_per_sample": ci / s["n_samples"],
        "mask_active_cells_per_sample": ca / s["n_samples"],
        "mask_active_fraction": ca / ci,
        "mask_jump_cells_per_sample": s["jump_cells"] / s["n_samples"],
        "mask_interface_points_per_sample": ifp / s["n_samples"],
        # predicted field
        "mean_Lu_active": s["lp_act"] / ca if ca > 0 else None,
        "mean_Lu_all": s["lp_all"] / ci,
        "resid_mse_at_f_active": s["rp2_act"] / ca if ca > 0 else None,
        "resid_mse_at_f_all": s["rp2_all"] / ci,
        # TRUE pressure, same samples, same operator (separate quantities, prefix true_)
        "true_mean_Lu_active": s["lt_act"] / ca if ca > 0 else None,
        "true_mean_Lu_all": s["lt_all"] / ci,
        "true_resid_mse_at_f_active": s["rt2_act"] / ca if ca > 0 else None,
        "true_resid_mse_at_f_all": s["rt2_all"] / ci,
        # pressure error near interfaces vs away (physical pressure)
        "pressure_rmse_total": math.sqrt(s["err2_total"] / pts),
        "pressure_rmse_interface": math.sqrt(s["err2_iface"] / ifp) if ifp > 0 else None,
        "pressure_rmse_away": math.sqrt(err2_away / (pts - ifp)) if pts > ifp else None,
        "pressure_relnorm_interface": (math.sqrt(s["err2_iface"] / s["true2_iface"])
                                       if s["true2_iface"] > 0 else None),
        "pressure_relnorm_away": (math.sqrt(err2_away / s["true2_away"])
                                  if s["true2_away"] > 0 else None),
        # no learned correction in PET: not applicable, recorded as such
        "resid_mse_after_correction": None,
        "correction_mean": None,
        "correction_rms": None,
    }
    return out


# ----------------------------------------------------------------------------------------
# evaluation of a model on fixed dataset indices
# ----------------------------------------------------------------------------------------
def to_device(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate_set(args, model, f_value: float, ds, indices, coords, obs_idx, u_scale, device,
                 batch_size: int = 2) -> dict:
    """Evaluate on ds[i] for i in indices (fixed order, no DataLoader, no RNG use)."""
    model.eval()
    n = args.resolution
    unobs = np.ones(n * n, dtype=bool)
    unobs[obs_idx.cpu().numpy()] = False
    rel, unobs_rel, mse = [], [], []
    acc: dict = {}
    for s in range(0, len(indices), batch_size):
        batch = to_device(default_collate([ds[int(i)] for i in indices[s:s + batch_size]]), device)
        full = dp.predict_points(model, batch, coords, args.query_chunk_size)
        pred = full.float().reshape(-1, n, n) * u_scale
        true = batch["u"].float().reshape(-1, n, n) * u_scale
        a = batch["a"].float()
        st = field_stats(pred, true, a, f_value, args.exclude_jump_cells)
        for k, v in st.items():
            acc[k] = acc.get(k, 0.0) + v
        p_np, t_np = pred.cpu().numpy(), true.cpu().numpy()
        m = dp.per_sample_metrics(p_np, t_np)
        rel.append(m["relative_l2"]); mse.append(m["mse"])
        pe = (p_np - t_np).reshape(len(p_np), -1)[:, unobs]
        te = t_np.reshape(len(t_np), -1)[:, unobs]
        unobs_rel.append(np.linalg.norm(pe, axis=1) / (np.linalg.norm(te, axis=1) + 1e-12))
    rel, unobs_rel, mse = np.concatenate(rel), np.concatenate(unobs_rel), np.concatenate(mse)
    out = finalize_stats(acc)
    out.update({
        "pressure_rel_l2": float(rel.mean()), "pressure_rel_l2_std": float(rel.std()),
        "pressure_unobserved_rel_l2": float(unobs_rel.mean()),
        "pressure_mse_phys": float(mse.mean()),
        "f_used": float(f_value), "exclude_jump_cells": bool(args.exclude_jump_cells),
    })
    return out


# ----------------------------------------------------------------------------------------
# gradient diagnostics on one fixed batch (same network parameters for every term)
# ----------------------------------------------------------------------------------------
def _flat(grads, params) -> torch.Tensor:
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for g, p in zip(grads, params)]).double()


def gradient_diagnostics(args, model, fparam, ds, indices, coords, sparse_idx, u_scale, device) -> dict:
    """Gradient norms w.r.t. the network parameters on a FIXED batch, model in eval mode (no dropout,
    no RNG). Returns raw-term and weighted-term norms and the zero-physics-gradient check."""
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    batch = to_device(default_collate([ds[int(i)] for i in indices]), device)
    n = args.resolution
    pred = dp.predict_points(model, batch, coords[sparse_idx], max(args.query_chunk_size, len(sparse_idx)))
    d = F.mse_loss(pred[:, :args.n_obs].float(), batch["ctx_feat"][..., 0].float())
    bc = (pred[:, args.n_obs:].float() * u_scale).square().mean()
    k = min(args.pde_batch_size, len(indices))
    pb = {key: v[:k] for key, v in batch.items()}
    full = dp.predict_points(model, pb, coords, args.query_chunk_size).reshape(k, n, n)
    a = pb["a"].float()
    lu = dp.operator(full.float() * u_scale, a)
    f_now = fparam()
    r = lu - f_now
    weight = (~dp.jump_mask(a)).float() if args.exclude_jump_cells else torch.ones_like(r)
    denom = weight.sum().clamp_min(1.0)
    p = (r.square() * weight).sum() / denom

    def grad(term):
        return _flat(torch.autograd.grad(term, params, retain_graph=True, allow_unused=True), params)

    g_d, g_b, g_p = grad(d), grad(bc), grad(p)
    wd, wb, wp = args.w_data, args.w_bc, args.w_pde
    g_total = grad(wd * d + wb * bc + wp * p)
    g_db = grad(wd * d + wb * bc)
    g_data_bc_w = wd * g_d + wb * g_b
    nrm = lambda g: float(g.norm())  # noqa: E731
    cos = None
    den = float(g_data_bc_w.norm() * g_p.norm())
    if den > 0:
        cos = float(torch.dot(g_data_bc_w, g_p) / den)
    # d p / d log f, analytic (f = exp(log_f)): p = mean((Lu - f)^2) -> dp/df = -2 mean(w (Lu - f))
    dp_dlogf = float(-2.0 * (weight * r).sum() / denom * f_now.detach())
    return {
        "batch_indices": [int(i) for i in indices], "pde_batch_n": k,
        "weights": {"w_data": wd, "w_bc": wb, "w_pde": wp},
        "loss_data_normalized": float(d), "loss_bc_physical": float(bc), "loss_pde_physical": float(p),
        "grad_norm_data_raw": nrm(g_d), "grad_norm_bc_raw": nrm(g_b), "grad_norm_pde_raw": nrm(g_p),
        "grad_norm_data_weighted": nrm(wd * g_d), "grad_norm_bc_weighted": nrm(wb * g_b),
        "grad_norm_pde_weighted": nrm(wp * g_p),
        "grad_norm_total": nrm(g_total), "grad_norm_data_plus_bc_weighted": nrm(g_data_bc_w),
        "cosine_data_bc_vs_pde": cos,
        "max_abs_grad_diff_total_vs_data_bc": float((g_total - g_db).abs().max()),
        "dpde_dlogf_analytic": dp_dlogf,
        "n_parameters_in_gradient": int(g_total.numel()),
        "units": UNITS,
    }


# ----------------------------------------------------------------------------------------
# provenance helpers
# ----------------------------------------------------------------------------------------
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd, cwd=None) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {exc}"


def git_info(repo_dir) -> dict:
    return {
        "commit": _run(["git", "rev-parse", "HEAD"], repo_dir),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], repo_dir),
        "remote": _run(["git", "remote", "-v"], repo_dir),
        "dirty_files": _run(["git", "status", "--porcelain"], repo_dir).splitlines(),
    }


def env_info(device) -> dict:
    info = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "host": platform.node(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "numpy": np.__version__, "cuda_available": torch.cuda.is_available()}
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["nvidia_smi"] = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version",
                                   "--format=csv"])
    return info


def script_hashes(paths) -> dict:
    return {str(Path(p).name): sha256_file(p) for p in paths if Path(p).exists()}


def finite_or_raise(obj, where: str) -> None:
    """Raise if any float inside a nested dict/list is NaN or infinite."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            finite_or_raise(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            finite_or_raise(v, f"{where}[{i}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise FloatingPointError(f"non-finite value at {where}: {obj}")

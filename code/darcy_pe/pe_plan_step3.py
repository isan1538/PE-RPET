#!/usr/bin/env python3
"""Step 3 measurement and loss code (Claude_PE_RPET.md): zero-mean (centered) equation correction.

NEW file. `darcy_pe.py`, `pe_plan_common.py` and `pe_plan_step2.py` are NOT modified (the unconstrained
implementation stays exactly as it was). This file adds

  center_delta        delta_c = delta - sum(w * delta) / sum(w), per SAMPLE, over the complete interior grid with
                      the exact physics-loss weights w; gradient flows through the mean (nothing is detached);
                      an empty active mask raises.
  losses3             dp.losses with the same ops; with center=False it is identical to dp.losses (tested bit for
                      bit); with center=True delta_c replaces delta in the residual AND in the penalty.
  correction_stats3   pooled raw and centered statistics of the equation correction (active / all cells, predicted
                      and true pressure), residual before / after, maximum per-sample weighted mean.
  evaluate_set3       pe_plan_step2.evaluate_set2 measurements + the statistics above.
  gradient_diagnostics3  pe_plan_step2.gradient_diagnostics2 with the centering switch.

Definitions (physical pressure units, L_h = conservative 5-point operator, a = permeability):
  r = L_h(u_hat) - f            known physics residual BEFORE correction
  delta_raw = ResidualEquation(x, u_hat/u_scale, (a - 7.5)/4.5)           (network output, unchanged)
  delta_c = delta_raw - sum(w delta_raw)/sum(w) per sample, w = (1 - jump mask) if --exclude_jump_cells else 1
  applied correction = delta_c when centering is on, delta_raw when off
  residual after correction = r + applied correction
Training loss (unchanged form):  sum(w (r + d)^2)/sum(w) + w_delta_reg * sum(w d^2)/sum(w),  d = applied correction,
sums over the whole physics batch (as in dp.losses). The centering is per sample; the normalisation stays pooled.
The correction never enters u_hat at evaluation time.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import pe_plan_step2 as p2  # noqa: E402


# ----------------------------------------------------------------------------------------
# the constraint
# ----------------------------------------------------------------------------------------
def center_delta(delta: torch.Tensor, weight: torch.Tensor):
    """delta, weight: [B, H, W] (the complete interior grid of each sample). Returns (delta_c, raw weighted mean
    per sample [B]). The mean is NOT detached, so d(delta_c)/d(delta) = I - w/sum(w) (gradients pass through it).
    Raises on an empty active mask."""
    if delta.shape != weight.shape or delta.dim() != 3:
        raise ValueError(f"center_delta expects [B,H,W] tensors of equal shape, got {tuple(delta.shape)} "
                         f"and {tuple(weight.shape)}")
    wsum = weight.sum(dim=(1, 2))
    if bool((wsum <= 0).any()):
        bad = [int(i) for i in torch.nonzero(wsum <= 0).flatten()]
        raise ValueError(f"empty active mask (sum of weights is 0) for samples {bad}; cannot center")
    mean = (weight * delta).sum(dim=(1, 2)) / wsum
    return delta - mean[:, None, None], mean


def sample_means(delta: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Per-sample weighted mean in float64 (diagnostic only)."""
    w, d = weight.double(), delta.double()
    return (w * d).sum(dim=(1, 2)) / w.sum(dim=(1, 2))


def delta_of3(model, full_norm: torch.Tensor, a: torch.Tensor, coords: torch.Tensor, n: int,
              cell_chunk: int = 0) -> torch.Tensor:
    """Raw delta on the interior cells (same inputs as dp.losses). cell_chunk > 0 evaluates the (pointwise) network
    on slices of the flattened interior; the slices are concatenated BEFORE any centering."""
    eq = model.equation_correction
    interior = coords.reshape(n, n, 2)[1:-1, 1:-1].unsqueeze(0).expand(full_norm.shape[0], -1, -1, -1)
    values = torch.stack((full_norm[:, 1:-1, 1:-1].float(), (a[:, 1:-1, 1:-1].float() - 7.5) / 4.5), dim=-1)
    x = torch.cat((interior, values), dim=-1)
    if cell_chunk <= 0:
        return eq.net(x).float().squeeze(-1)
    b, h, w, c = x.shape
    flat = x.reshape(b, h * w, c)
    out = torch.cat([eq.net(flat[:, s:s + cell_chunk]) for s in range(0, h * w, cell_chunk)], dim=1)
    return out.float().squeeze(-1).reshape(b, h, w)


def active_weight(args, a: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The exact physics-loss weight: non-jump cells when --exclude_jump_cells, else all interior cells."""
    return (~dp.jump_mask(a)).float() if args.exclude_jump_cells else torch.ones_like(like)


# ----------------------------------------------------------------------------------------
# training loss
# ----------------------------------------------------------------------------------------
def losses3(args, model, fparam, batch, coords, sparse_idx, u_scale, with_pde, center: bool):
    """Same operations, same random draws and same order as dp.losses; only the correction is (optionally) centered.
    Extra stats: raw weighted mean of delta (pooled), maximum per-sample |weighted mean| before / after centering."""
    pred = dp.predict_points(model, batch, coords[sparse_idx], max(args.query_chunk_size, len(sparse_idx)))
    data_loss = F.mse_loss(pred[:, :args.n_obs].float(), batch["ctx_feat"][..., 0].float())
    bc_loss = (pred[:, args.n_obs:].float() * u_scale).square().mean()
    zero = torch.zeros((), device=pred.device)
    nan = float("nan")
    stats = {"mean_r": nan, "mean_delta": nan, "f_ls_batch": nan, "mean_delta_raw": nan,
             "max_abs_sample_mean_raw": nan, "max_abs_sample_mean_applied": nan}
    if not with_pde:
        return data_loss, zero, bc_loss, stats
    b = batch["u"].shape[0]
    pick = torch.randperm(b, device=pred.device)[:min(args.pde_batch_size, b)]
    pb = {k: v[pick] for k, v in batch.items()}
    n = args.resolution
    full = dp.predict_points(model, pb, coords, args.query_chunk_size).reshape(len(pick), n, n)
    u_phys = full.float() * u_scale
    a = pb["a"].float()
    Lu = dp.operator(u_phys, a)
    r = Lu - fparam()
    weight = torch.ones_like(r)
    if args.exclude_jump_cells:
        weight = (~dp.jump_mask(a)).float()
    denom = weight.sum().clamp_min(1.0)
    eq = getattr(model, "equation_correction", None)
    if eq is not None:
        interior = coords.reshape(n, n, 2)[1:-1, 1:-1].unsqueeze(0).expand(len(pick), -1, -1, -1)
        values = torch.stack((full[:, 1:-1, 1:-1].float(), (a[:, 1:-1, 1:-1] - 7.5) / 4.5), dim=-1)
        delta_raw = eq.net(torch.cat((interior, values), dim=-1)).float().squeeze(-1)
        if center:
            delta, _ = center_delta(delta_raw, weight)
        else:
            delta = delta_raw
        pde_loss = ((r + delta).square() * weight).sum() / denom \
            + eq.weight * (delta.square() * weight).sum() / denom
        stats["mean_delta"] = float(((delta * weight).sum() / denom).detach())
        stats["mean_delta_raw"] = float(((delta_raw * weight).sum() / denom).detach())
        stats["max_abs_sample_mean_raw"] = float(sample_means(delta_raw.detach(), weight).abs().max())
        stats["max_abs_sample_mean_applied"] = float(sample_means(delta.detach(), weight).abs().max())
    else:
        pde_loss = (r.square() * weight).sum() / denom
    stats["mean_r"] = float(((r * weight).sum() / denom).detach())
    stats["f_ls_batch"] = float(((Lu * weight).sum() / denom).detach())
    return data_loss, pde_loss, bc_loss, stats


# ----------------------------------------------------------------------------------------
# statistics of the correction (evaluation, frozen model)
# ----------------------------------------------------------------------------------------
_STAT_KEYS = ("correction_mean", "correction_rms", "correction_std", "resid_mean_before",
              "resid_mean_after", "resid_mse_after")


def _none_stats() -> dict:
    out = {}
    for pre in ("", "true_"):
        for var in ("raw", "centered"):
            for tag in ("active", "all"):
                for k in _STAT_KEYS:
                    out[f"{pre}{var}_{k}_{tag}"] = None
            out[f"{pre}{var}_max_abs_sample_mean_active"] = None
    out.update({k: v for k, v in p2.CORR_NONE.items()})
    return out


@torch.no_grad()
def correction_stats3(args, model, f_value: float, ds, indices, coords, u_scale, device, batch_size: int,
                      center: bool, cell_chunk: int = 0) -> dict:
    """Pooled statistics (float64) of the RAW and of the CENTERED correction on active and on all interior cells, for
    the predicted field and (prefix true_) the true field. Centering always uses the active (loss) weights.
    Legacy Step 2 key names (correction_mean_active, resid_mean_after_correction_active, ...) describe the
    APPLIED correction (centered when `center`, raw otherwise). None when there is no equation module."""
    if getattr(model, "equation_correction", None) is None:
        return _none_stats()
    model.eval()
    n = args.resolution
    acc: dict = {}
    mx: dict = {}

    def add(pre, var, r, delta, act):
        for tag, w in (("active", act), ("all", torch.ones_like(act))):
            w = w.double()
            r_, d_ = r.double(), delta.double()
            c = r_ + d_
            for k, v in (("cnt", w.sum()), ("d1", (d_ * w).sum()), ("d2", (d_.square() * w).sum()),
                         ("r1", (r_ * w).sum()), ("c1", (c * w).sum()), ("c2", (c.square() * w).sum())):
                acc[f"{pre}{var}_{tag}_{k}"] = acc.get(f"{pre}{var}_{tag}_{k}", 0.0) + float(v)
        m = float(sample_means(delta, act).abs().max())
        mx[f"{pre}{var}"] = max(mx.get(f"{pre}{var}", 0.0), m)

    for s in range(0, len(indices), batch_size):
        batch = pc.to_device(default_collate([ds[int(i)] for i in indices[s:s + batch_size]]), device)
        full = dp.predict_points(model, batch, coords, args.query_chunk_size).reshape(-1, n, n)
        a = batch["a"].float()
        for pre, field in (("", full), ("true_", batch["u"].float().reshape(-1, n, n))):
            r = dp.operator(field.float() * u_scale, a) - f_value
            act = active_weight(args, a, r)
            draw = delta_of3(model, field, a, coords, n, cell_chunk)
            dc, _ = center_delta(draw, act)
            add(pre, "raw", r, draw, act)
            add(pre, "centered", r, dc, act)

    out = {}
    for pre in ("", "true_"):
        for var in ("raw", "centered"):
            for tag in ("active", "all"):
                g = lambda k: acc[f"{pre}{var}_{tag}_{k}"]  # noqa: E731
                cnt = g("cnt")
                if cnt <= 0:
                    for k in _STAT_KEYS:
                        out[f"{pre}{var}_{k}_{tag}"] = None
                    continue
                m1, m2 = g("d1") / cnt, g("d2") / cnt
                out[f"{pre}{var}_correction_mean_{tag}"] = m1
                out[f"{pre}{var}_correction_rms_{tag}"] = m2 ** 0.5
                out[f"{pre}{var}_correction_std_{tag}"] = max(m2 - m1 * m1, 0.0) ** 0.5
                out[f"{pre}{var}_resid_mean_before_{tag}"] = g("r1") / cnt
                out[f"{pre}{var}_resid_mean_after_{tag}"] = g("c1") / cnt
                out[f"{pre}{var}_resid_mse_after_{tag}"] = g("c2") / cnt
            out[f"{pre}{var}_max_abs_sample_mean_active"] = mx[f"{pre}{var}"]
    applied = "centered" if center else "raw"
    for pre in ("", "true_"):  # legacy Step 2 names = the APPLIED correction
        for tag in ("active", "all"):
            for new, old in (("correction_mean", "correction_mean"), ("correction_rms", "correction_rms"),
                             ("correction_std", "correction_std"), ("resid_mean_before", "resid_mean_before"),
                             ("resid_mean_after", "resid_mean_after_correction"),
                             ("resid_mse_after", "resid_mse_after_correction")):
                out[f"{pre}{old}_{tag}"] = out[f"{pre}{applied}_{new}_{tag}"]
    for k in ("correction_mean", "correction_rms", "correction_std", "resid_mse_after_correction",
              "resid_mean_after_correction"):
        out[k] = out[f"{k}_active"]
    out["zero_mean_applied"] = bool(center)
    return out


def evaluate_set3(args, model, f_value: float, ds, indices, coords, obs_idx, u_scale, device,
                  batch_size: int = 2, center: bool = False) -> dict:
    """Step 2 measurements (pressure errors incl. unobserved points, field-implied f, true-pressure-implied f,
    residual before) + raw / centered correction statistics."""
    out = pc.evaluate_set(args, model, f_value, ds, indices, coords, obs_idx, u_scale, device, batch_size)
    out.update(correction_stats3(args, model, f_value, ds, indices, coords, u_scale, device, batch_size, center))
    out["field_implied_f_active"] = out["mean_Lu_active"]
    out["field_implied_f_all"] = out["mean_Lu_all"]
    out["resid_mean_before_active"] = (out["mean_Lu_active"] - f_value) if out["mean_Lu_active"] is not None else None
    out["resid_mean_before_all"] = out["mean_Lu_all"] - f_value
    return out


# ----------------------------------------------------------------------------------------
# gradients on a fixed batch (Step 2 definitions; the physics term uses the applied correction)
# ----------------------------------------------------------------------------------------
def gradient_diagnostics3(args, model, fparam, ds, indices, coords, sparse_idx, u_scale, device, center: bool) -> dict:
    """pe_plan_step2.gradient_diagnostics2 with the centering switch: 'as trained' physics = loss with the APPLIED
    correction (delta_c when centering) and its penalty. center=False reproduces gradient_diagnostics2 exactly
    (tested). Extra: batch statistics of the raw / applied correction."""
    model.eval()
    bb, att, eq = p2.split_named(model)
    params = [p for _, p in bb] + [p for _, p in att] + [p for _, p in eq]
    nb, na = len(bb), len(att)
    batch = pc.to_device(default_collate([ds[int(i)] for i in indices]), device)
    n = args.resolution
    pred = dp.predict_points(model, batch, coords[sparse_idx], max(args.query_chunk_size, len(sparse_idx)))
    d = F.mse_loss(pred[:, :args.n_obs].float(), batch["ctx_feat"][..., 0].float())
    bc = (pred[:, args.n_obs:].float() * u_scale).square().mean()
    k = min(args.pde_batch_size, len(indices))
    pb = {key: v[:k] for key, v in batch.items()}
    full = dp.predict_points(model, pb, coords, args.query_chunk_size).reshape(k, n, n)
    a = pb["a"].float()
    r = dp.operator(full.float() * u_scale, a) - fparam()
    weight = (~dp.jump_mask(a)).float() if args.exclude_jump_cells else torch.ones_like(r)
    denom = weight.sum().clamp_min(1.0)
    p_unc = (r.square() * weight).sum() / denom
    has_eq = getattr(model, "equation_correction", None) is not None
    extra = {"mean_correction_batch_raw": None, "max_abs_sample_mean_raw_batch": None,
             "max_abs_sample_mean_applied_batch": None}
    if has_eq:
        draw = p2.delta_of(model, full, a, coords, n)
        delta = center_delta(draw, weight)[0] if center else draw
        p_cor = ((r + delta).square() * weight).sum() / denom \
            + model.equation_correction.weight * (delta.square() * weight).sum() / denom
        mean_after = float(((r + delta) * weight).sum() / denom)
        dmean = float((delta * weight).sum() / denom)
        extra = {"mean_correction_batch_raw": float((draw * weight).sum() / denom),
                 "max_abs_sample_mean_raw_batch": float(sample_means(draw.detach(), weight).abs().max()),
                 "max_abs_sample_mean_applied_batch": float(sample_means(delta.detach(), weight).abs().max())}
    else:
        p_cor, mean_after, dmean = p_unc, None, None

    def grads(term):
        g = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        flat = lambda lo, hi: pc._flat(g[lo:hi], params[lo:hi]) if hi > lo else None  # noqa: E731
        return flat(0, nb), flat(nb, nb + na), flat(nb + na, len(params))

    wd, wb, wp = args.w_data, args.w_bc, args.w_pde
    (gd_b, gd_a, gd_e), (gb_b, gb_a, gb_e) = grads(d), grads(bc)
    (gu_b, gu_a, gu_e), (gc_b, gc_a, gc_e) = grads(p_unc), grads(p_cor)
    (gt_b, gt_a, gt_e) = grads(wd * d + wb * bc + wp * p_cor)
    nrm = lambda g: None if g is None else float(g.norm())  # noqa: E731
    scale = lambda g, w: None if g is None else g * w  # noqa: E731
    cos = p2._cos
    db_w = wd * gd_b + wb * gb_b
    f_now = fparam().detach()
    return {
        "batch_indices": [int(i) for i in indices], "pde_batch_n": k, "zero_mean_applied": bool(center),
        "weights": {"w_data": wd, "w_bc": wb, "w_pde": wp},
        "loss_data_normalized": float(d), "loss_bc_physical": float(bc),
        "loss_pde_uncorrected_physical": float(p_unc), "loss_pde_as_trained_physical": float(p_cor),
        "mean_corrected_residual_batch": mean_after, "mean_correction_batch": dmean, **extra,
        "grad_norm_data_raw": nrm(gd_b), "grad_norm_bc_raw": nrm(gb_b),
        "grad_norm_pde_uncorrected_raw": nrm(gu_b), "grad_norm_pde_as_trained_raw": nrm(gc_b),
        "grad_norm_data_weighted": nrm(wd * gd_b), "grad_norm_bc_weighted": nrm(wb * gb_b),
        "grad_norm_pde_uncorrected_weighted": nrm(wp * gu_b), "grad_norm_pde_as_trained_weighted": nrm(wp * gc_b),
        "grad_norm_total_backbone": nrm(gt_b), "grad_norm_data_plus_bc_weighted": nrm(db_w),
        "cosine_data_vs_bc": cos(gd_b, gb_b),
        "cosine_data_bc_vs_pde_uncorrected": cos(db_w, gu_b),
        "cosine_data_bc_vs_pde_as_trained": cos(db_w, gc_b),
        "cosine_data_vs_pde_as_trained": cos(gd_b, gc_b),
        "cosine_pde_uncorrected_vs_as_trained": cos(gu_b, gc_b),
        "max_abs_diff_total_vs_linear_combination": float((gt_b - (wd * gd_b + wb * gb_b + wp * gc_b)).abs().max()),
        "dpde_uncorrected_dlogf_analytic": float(-2.0 * (weight * r).sum() / denom * f_now),
        "dpde_as_trained_dlogf_analytic": (float(-2.0 * (weight * (r + delta)).sum() / denom * f_now)
                                           if has_eq else float(-2.0 * (weight * r).sum() / denom * f_now)),
        "attention_grad_norm_data": nrm(gd_a), "attention_grad_norm_bc": nrm(gb_a),
        "attention_grad_norm_pde_weighted": nrm(scale(gc_a, wp)), "attention_grad_norm_total": nrm(gt_a),
        "equation_grad_norm_pde_weighted": nrm(scale(gc_e, wp)), "equation_grad_norm_total": nrm(gt_e),
        "equation_grad_norm_data": nrm(gd_e), "equation_grad_norm_bc": nrm(gb_e),
        "n_backbone_parameters_in_gradient": int(gt_b.numel()),
        "n_attention_parameters_in_gradient": 0 if gt_a is None else int(gt_a.numel()),
        "n_equation_parameters_in_gradient": 0 if gt_e is None else int(gt_e.numel()),
        "units": pc.UNITS,
    }

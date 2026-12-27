#!/usr/bin/env python3
"""Step 2 measurement code (Claude_PE_RPET.md): the two R-PET corrections, separated.

Nothing here trains anything. Extends pe_plan_common.py (which is NOT modified) with
  * module bookkeeping: which correction modules exist, parameter counts, matched re-initialisation
  * evaluate_set2        pe_plan_common.evaluate_set + statistics of the equation correction delta
  * gradient_diagnostics2 gradient norms and cosines on a fixed batch, for the backbone and, separately,
                          for each correction module; physics term both WITHOUT and WITH the correction
  * init_equivalence     predictions of the model versus a plain PET model with the same backbone weights

Definitions (all in PHYSICAL pressure units, L_h = conservative 5-point operator, a = permeability):
  r        = L_h(u_hat) - f                    known physics residual BEFORE correction
  delta    = ResidualEquation(x, u_hat/u_scale, (a-7.5)/4.5)   (exactly the input used in training)
  r + delta                                    residual AFTER correction
  field-implied f = mean L_h(u_hat)            source implied by the pressure field alone
  "active" cells = the cells the physics loss uses (jump cells removed when --exclude_jump_cells)
The equation correction only enters the physics LOSS; it never changes u_hat at evaluation time.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402

ATT, EQ = "attention_correction.", "equation_correction."
_CORR_KEYS = ("correction_mean", "correction_rms", "correction_std", "resid_mean_before",
              "resid_mse_after_correction", "resid_mean_after_correction")
# Not applicable (no equation module): every column exists but is None -> blank in the CSV, never 0.
CORR_NONE = {**{k: None for k in ("correction_mean", "correction_rms", "correction_std",
                                  "resid_mse_after_correction", "resid_mean_after_correction")},
             **{f"{pre}{k}_{tag}": None for pre in ("", "true_") for k in _CORR_KEYS for tag in ("active", "all")}}


# ----------------------------------------------------------------------------------------
# module bookkeeping
# ----------------------------------------------------------------------------------------
def want_modules(args) -> tuple[bool, bool]:
    """(attention correction expected, equation correction expected) from the arguments."""
    rp = args.method == "rpet"
    return rp and not args.no_attention_correction, rp and not args.no_equation_correction


def split_named(model):
    """(backbone, attention, equation) lists of (name, parameter)."""
    att, eq, bb = [], [], []
    for n, p in model.named_parameters():
        (att if n.startswith(ATT) else eq if n.startswith(EQ) else bb).append((n, p))
    return bb, att, eq


def count(pairs, trainable_only=False) -> int:
    return sum(p.numel() for _, p in pairs if (p.requires_grad or not trainable_only))


def module_report(model, args) -> dict:
    """What is actually inside the model, checked against what the arguments ask for. Raises on mismatch."""
    want_att, want_eq = want_modules(args)
    has_att = getattr(model, "attention_correction", None) is not None
    has_eq = getattr(model, "equation_correction", None) is not None
    bb, att, eq = split_named(model)
    keys = list(model.state_dict().keys())
    rep = {
        "attention_correction_expected": want_att, "attention_correction_present": has_att,
        "equation_correction_expected": want_eq, "equation_correction_present": has_eq,
        "attention_strength": float(model.attention_correction.strength) if has_att else None,
        "equation_weight_reg": float(model.equation_correction.weight) if has_eq else None,
        "params_backbone": count(bb), "params_attention": count(att), "params_equation": count(eq),
        "params_total": count(bb) + count(att) + count(eq),
        "trainable_backbone": count(bb, True), "trainable_attention": count(att, True),
        "trainable_equation": count(eq, True),
        "state_dict_keys_attention": sum(k.startswith(ATT) for k in keys),
        "state_dict_keys_equation": sum(k.startswith(EQ) for k in keys),
    }
    if has_att != want_att or has_eq != want_eq:
        raise RuntimeError(f"correction modules do not match the arguments: {rep}")
    if (not has_att and (rep["params_attention"] or rep["state_dict_keys_attention"])) or \
            (not has_eq and (rep["params_equation"] or rep["state_dict_keys_equation"])):
        raise RuntimeError(f"a disabled correction still owns parameters or state: {rep}")
    return rep


def tensor_hash(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def correction_fingerprint(model) -> dict:
    """sha256 of the correction modules' parameters (to show matched initialisation across variants)."""
    _, att, eq = split_named(model)
    return {"attention": tensor_hash(p for _, p in att) if att else None,
            "equation": tensor_hash(p for _, p in eq) if eq else None}


def backbone_hash(model) -> str:
    bb, _, _ = split_named(model)
    return tensor_hash(p for _, p in bb)


@torch.no_grad()
def reinit_correction(model, seed: int, fork_devices: list) -> None:
    """Give each correction module an initialisation that depends only on (seed, module), so the same module
    starts identically in every variant that has it. The zero last layers stay exactly zero (as in the
    constructors), so the corrected model equals the PET model at initialisation."""
    att = getattr(model, "attention_correction", None)
    eq = getattr(model, "equation_correction", None)
    if att is not None:
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(seed + 1001)
            att.tokens[0].reset_parameters()
            att.source.reset_parameters()
            att.target.reset_parameters()
            torch.nn.init.zeros_(att.target.weight)
            torch.nn.init.zeros_(att.target.bias)
    if eq is not None:
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(seed + 2002)
            for layer in eq.net:
                if isinstance(layer, torch.nn.Linear):
                    layer.reset_parameters()
            torch.nn.init.zeros_(eq.net[-1].weight)
            torch.nn.init.zeros_(eq.net[-1].bias)


def correction_norms(model) -> dict:
    """L2 norms of the correction parameters (for init-versus-final change)."""
    _, att, eq = split_named(model)
    out = {}
    if att:
        out["attention_all"] = float(torch.sqrt(sum(p.detach().double().square().sum() for _, p in att)))
        out["attention_target_layer"] = float(torch.sqrt(sum(
            p.detach().double().square().sum() for n, p in att if n.startswith(ATT + "target."))))
    if eq:
        out["equation_all"] = float(torch.sqrt(sum(p.detach().double().square().sum() for _, p in eq)))
        out["equation_last_layer"] = float(torch.sqrt(sum(
            p.detach().double().square().sum() for n, p in eq if n.startswith(EQ + "net.4."))))
    return out


# ----------------------------------------------------------------------------------------
# the equation correction on a field
# ----------------------------------------------------------------------------------------
def delta_of(model, full_norm: torch.Tensor, a: torch.Tensor, coords: torch.Tensor, n: int) -> torch.Tensor:
    """delta on the interior cells; same inputs as dp.losses. full_norm: [B, n, n] NORMALIZED pressure."""
    eq = model.equation_correction
    interior = coords.reshape(n, n, 2)[1:-1, 1:-1].unsqueeze(0).expand(full_norm.shape[0], -1, -1, -1)
    values = torch.stack((full_norm[:, 1:-1, 1:-1].float(), (a[:, 1:-1, 1:-1].float() - 7.5) / 4.5), dim=-1)
    return eq.net(torch.cat((interior, values), dim=-1)).float().squeeze(-1)


@torch.no_grad()
def correction_stats(args, model, f_value: float, ds, indices, coords, u_scale, device, batch_size: int) -> dict:
    """Pooled statistics of delta and of the residual before/after correction, on active and on all interior
    cells, for the predicted field and (separately, prefix true_) for the true field. None when the model has no
    equation correction (not applicable, never zero)."""
    if getattr(model, "equation_correction", None) is None:
        return dict(CORR_NONE)
    model.eval()
    n = args.resolution
    acc: dict = {}

    def add(prefix, r, delta, act):
        for tag, w in (("active", act), ("all", torch.ones_like(act))):
            w = w.double()
            r_, d_ = r.double(), delta.double()
            c = (r_ + d_)
            for k, v in (("cnt", w.sum()), ("d1", (d_ * w).sum()), ("d2", (d_.square() * w).sum()),
                         ("r1", (r_ * w).sum()), ("r2", (r_.square() * w).sum()),
                         ("c1", (c * w).sum()), ("c2", (c.square() * w).sum())):
                acc[f"{prefix}{tag}_{k}"] = acc.get(f"{prefix}{tag}_{k}", 0.0) + float(v)

    for s in range(0, len(indices), batch_size):
        batch = pc.to_device(default_collate([ds[int(i)] for i in indices[s:s + batch_size]]), device)
        full = dp.predict_points(model, batch, coords, args.query_chunk_size).reshape(-1, n, n)
        a = batch["a"].float()
        act = (~dp.jump_mask(a)) if args.exclude_jump_cells else torch.ones_like(dp.jump_mask(a))
        for prefix, field in (("", full), ("true_", batch["u"].float().reshape(-1, n, n))):
            r = dp.operator(field.float() * u_scale, a) - f_value
            add(prefix, r, delta_of(model, field, a, coords, n), act)

    out = {}
    for prefix in ("", "true_"):
        for tag in ("active", "all"):
            g = lambda k: acc[f"{prefix}{tag}_{k}"]  # noqa: E731
            cnt = g("cnt")
            if cnt <= 0:
                for k in ("correction_mean", "correction_rms", "correction_std", "resid_mean_before",
                          "resid_mse_after_correction", "resid_mean_after_correction"):
                    out[f"{prefix}{k}_{tag}"] = None
                continue
            m1, m2 = g("d1") / cnt, g("d2") / cnt
            out[f"{prefix}correction_mean_{tag}"] = m1
            out[f"{prefix}correction_rms_{tag}"] = m2 ** 0.5
            out[f"{prefix}correction_std_{tag}"] = max(m2 - m1 * m1, 0.0) ** 0.5
            out[f"{prefix}resid_mean_before_{tag}"] = g("r1") / cnt
            out[f"{prefix}resid_mse_after_correction_{tag}"] = g("c2") / cnt
            out[f"{prefix}resid_mean_after_correction_{tag}"] = g("c1") / cnt
    # headline names used by pe_plan_common.finalize_stats (active cells = the cells the loss uses)
    out["correction_mean"] = out["correction_mean_active"]
    out["correction_rms"] = out["correction_rms_active"]
    out["correction_std"] = out["correction_std_active"]
    out["resid_mse_after_correction"] = out["resid_mse_after_correction_active"]
    out["resid_mean_after_correction"] = out["resid_mean_after_correction_active"]
    return out


def evaluate_set2(args, model, f_value: float, ds, indices, coords, obs_idx, u_scale, device,
                  batch_size: int = 2) -> dict:
    """pe_plan_common.evaluate_set (unchanged measurements) + equation-correction statistics + the source
    implied by the pressure field alone + the known residual mean before correction."""
    out = pc.evaluate_set(args, model, f_value, ds, indices, coords, obs_idx, u_scale, device, batch_size)
    out.update(correction_stats(args, model, f_value, ds, indices, coords, u_scale, device, batch_size))
    out["field_implied_f_active"] = out["mean_Lu_active"]
    out["field_implied_f_all"] = out["mean_Lu_all"]
    out["resid_mean_before_active"] = (out["mean_Lu_active"] - f_value) if out["mean_Lu_active"] is not None else None
    out["resid_mean_before_all"] = out["mean_Lu_all"] - f_value
    return out


# ----------------------------------------------------------------------------------------
# gradients on a fixed batch
# ----------------------------------------------------------------------------------------
def _cos(a: torch.Tensor, b: torch.Tensor):
    den = float(a.norm() * b.norm())
    return float(torch.dot(a, b) / den) if den > 0 else None


def gradient_diagnostics2(args, model, fparam, ds, indices, coords, sparse_idx, u_scale, device) -> dict:
    """Model in eval mode (no dropout, no RNG), one fixed batch. Gradients w.r.t. the BACKBONE parameters (the
    same tensors in every variant) for: data, boundary, physics-before-correction (r^2), physics-as-trained
    (with the equation correction and its penalty). Gradients w.r.t. each correction module's parameters
    are reported separately, per term. A norm of exactly 0 is real; None means 'not applicable'."""
    model.eval()
    bb, att, eq = split_named(model)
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
    if has_eq:
        delta = delta_of(model, full, a, coords, n)
        p_cor = ((r + delta).square() * weight).sum() / denom \
            + model.equation_correction.weight * (delta.square() * weight).sum() / denom
        mean_after = float(((r + delta) * weight).sum() / denom)
        dmean = float((delta * weight).sum() / denom)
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
    db_w = wd * gd_b + wb * gb_b
    f_now = fparam().detach()
    out = {
        "batch_indices": [int(i) for i in indices], "pde_batch_n": k,
        "weights": {"w_data": wd, "w_bc": wb, "w_pde": wp},
        "loss_data_normalized": float(d), "loss_bc_physical": float(bc),
        "loss_pde_uncorrected_physical": float(p_unc), "loss_pde_as_trained_physical": float(p_cor),
        "mean_corrected_residual_batch": mean_after, "mean_correction_batch": dmean,
        # backbone parameters ("same network parameters" in every variant)
        "grad_norm_data_raw": nrm(gd_b), "grad_norm_bc_raw": nrm(gb_b),
        "grad_norm_pde_uncorrected_raw": nrm(gu_b), "grad_norm_pde_as_trained_raw": nrm(gc_b),
        "grad_norm_data_weighted": nrm(wd * gd_b), "grad_norm_bc_weighted": nrm(wb * gb_b),
        "grad_norm_pde_uncorrected_weighted": nrm(wp * gu_b), "grad_norm_pde_as_trained_weighted": nrm(wp * gc_b),
        "grad_norm_total_backbone": nrm(gt_b), "grad_norm_data_plus_bc_weighted": nrm(db_w),
        "cosine_data_vs_bc": _cos(gd_b, gb_b),
        "cosine_data_bc_vs_pde_uncorrected": _cos(db_w, gu_b),
        "cosine_data_bc_vs_pde_as_trained": _cos(db_w, gc_b),
        "cosine_data_vs_pde_as_trained": _cos(gd_b, gc_b),
        "cosine_pde_uncorrected_vs_as_trained": _cos(gu_b, gc_b),
        "max_abs_diff_total_vs_linear_combination": float((gt_b - (wd * gd_b + wb * gb_b + wp * gc_b)).abs().max()),
        # derivative of the physics term w.r.t. log f (analytic; f = exp(log f))
        "dpde_uncorrected_dlogf_analytic": float(-2.0 * (weight * r).sum() / denom * f_now),
        "dpde_as_trained_dlogf_analytic": (float(-2.0 * (weight * (r + delta)).sum() / denom * f_now)
                                           if has_eq else float(-2.0 * (weight * r).sum() / denom * f_now)),
        # correction modules (None = module not present)
        "attention_grad_norm_data": nrm(gd_a), "attention_grad_norm_bc": nrm(gb_a),
        "attention_grad_norm_pde_weighted": nrm(scale(gc_a, wp)), "attention_grad_norm_total": nrm(gt_a),
        "equation_grad_norm_pde_weighted": nrm(scale(gc_e, wp)), "equation_grad_norm_total": nrm(gt_e),
        "equation_grad_norm_data": nrm(gd_e), "equation_grad_norm_bc": nrm(gb_e),
        "n_backbone_parameters_in_gradient": int(gt_b.numel()),
        "n_attention_parameters_in_gradient": 0 if gt_a is None else int(gt_a.numel()),
        "n_equation_parameters_in_gradient": 0 if gt_e is None else int(gt_e.numel()),
        "units": pc.UNITS,
    }
    return out


# ----------------------------------------------------------------------------------------
# initial equivalence with plain PET
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def init_equivalence(args, model, ref_pet, ds, indices, coords, device) -> dict:
    """Predictions (full field, eval mode) of `model` and of a plain PET model that carries the same backbone
    weights, on fixed validation samples. Also returns the prediction hash and the array."""
    model.eval(); ref_pet.eval()
    batch = pc.to_device(default_collate([ds[int(i)] for i in indices]), device)
    p1 = dp.predict_points(model, batch, coords, args.query_chunk_size).float().cpu()
    p0 = dp.predict_points(ref_pet, batch, coords, args.query_chunk_size).float().cpu()
    diff = float((p1 - p0).abs().max())
    scale = float(p0.abs().max())
    return {"indices": [int(i) for i in indices], "max_abs_diff_vs_plain_pet_normalized": diff,
            "max_abs_prediction_normalized": scale, "bitwise_equal": bool(torch.equal(p1, p0)),
            "prediction_sha256": hashlib.sha256(p1.numpy().tobytes()).hexdigest(),
            "plain_pet_prediction_sha256": hashlib.sha256(p0.numpy().tobytes()).hexdigest(),
            "tolerance_used_for_stop": 1e-6 * max(scale, 1e-12)}, p1.numpy()


@torch.no_grad()
def attention_effect(model, ds, indices, coords, args, device) -> dict | None:
    """Functional check that the attention correction is active: predictions with the learned correction versus
    the same model with its strength set to 0 (restored afterwards)."""
    att = getattr(model, "attention_correction", None)
    if att is None:
        return None
    model.eval()
    batch = pc.to_device(default_collate([ds[int(i)] for i in indices]), device)
    p1 = dp.predict_points(model, batch, coords, args.query_chunk_size).float()
    s = att.strength
    att.strength = 0.0
    try:
        p0 = dp.predict_points(model, batch, coords, args.query_chunk_size).float()
    finally:
        att.strength = s
    return {"strength": float(s), "max_abs_change_normalized": float((p1 - p0).abs().max()),
            "relative_l2_change": float((p1 - p0).norm() / (p0.norm() + 1e-30))}

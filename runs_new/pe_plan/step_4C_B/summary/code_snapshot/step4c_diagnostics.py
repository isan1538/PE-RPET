#!/usr/bin/env python3
"""Step 4C measurements (no weight changes). Network forward float32; operators and statistics float64.
Pressure and source definitions are those of step4b2_diag (so reused seed-0 numbers are comparable)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

import darcy_pe as dp
import pe_plan_common as pc
import step4b2_diag as diag
import step4c_common as c4
import weak_form as wf


def _rmse(x):
    return x.square().mean().sqrt()


def _pearson(x, y):
    x, y = x - x.mean(), y - y.mean()
    den = float(x.norm() * y.norm())
    return float((x * y).sum()) / den if den > 0 else None


def recovery(prefix: str, d, target, grid) -> dict:
    """Correction d against a target field (both [n-2,n-2], physical units). Undefined ratios are None, never 0."""
    err = d - target
    tn = float(target.norm())
    proj = lambda x: wf.coverage_matched_A(x[None], grid.V)[0]  # noqa: E731
    den = float((grid.B * grid.B).sum())
    pe, pt = float(proj(err).square().sum() / den) ** 0.5, float(proj(target).square().sum() / den) ** 0.5
    return {f"{prefix}_rmse": float(_rmse(err)), f"{prefix}_rel_l2": float(err.norm()) / tn if tn > 0 else None,
            f"{prefix}_pearson": _pearson(d, target), f"{prefix}_amplitude_ratio": float(d.norm()) / tn if tn > 0 else None,
            f"{prefix}_projected_rmse": pe, f"{prefix}_projected_rel": pe / pt if pt > 0 else None}


def field_stats(prefix: str, d, weight) -> dict:
    return {f"{prefix}_mean": float(d.mean()), f"{prefix}_weighted_mean": float((d * weight).sum() / weight.sum()),
            f"{prefix}_rms": float(_rmse(d)), f"{prefix}_std": float(d.std()), f"{prefix}_max_abs": float(d.abs().max())}


@torch.no_grad()
def evaluate(args, model, kind, f_value, ds, indices, coords, obs_idx, u_scale, grid, keep, *, f_true=1.0,
             forcing=None, epsilon=0.0, map_ids=(), batch_size=2):
    """forcing: hidden q [n-2,n-2] (evaluation only, Experiment C). Returns (summary, per-field rows, maps)."""
    was_training = model.training
    model.eval()
    device, n = coords.device, args.resolution
    unobs = torch.ones(n * n, dtype=torch.bool, device=device)
    unobs[obs_idx] = False
    f = torch.tensor(f_value, dtype=torch.float64, device=device)
    constrained = c4.KINDS[kind][2]
    den_b = (grid.B * grid.B).sum()
    proj_res = lambda r: (wf.coverage_matched_A(r[None], grid.V)[0].square().sum() / den_b)  # noqa: E731
    rows, acc, maps = [], {}, {}
    for s in range(0, len(indices), batch_size):
        ids = [int(i) for i in indices[s:s + batch_size]]
        items = [ds[i] for i in ids]
        batch = {k: torch.stack([it[k] for it in items]).to(device) for k in ("ctx_feat", "ctx_pos", "a", "u")}
        full = dp.predict_points(model, batch, coords, args.query_chunk_size).float().reshape(-1, n, n)
        u, true = full.double() * u_scale, batch["u"].double().reshape(-1, n, n) * u_scale
        a = batch["a"].double()
        for k, v in pc.field_stats(u, true, a, f_value, False).items():
            acc[k] = acc.get(k, 0.0) + v
        est, est_true = diag.source_estimates(u, a, grid, keep), diag.source_estimates(true, a, grid, keep)
        Lu, Lt = dp.operator(u, a), dp.operator(true, a)
        raw = c4.raw_delta(model, full, batch["a"].float(), coords, n)
        raw_t = c4.raw_delta(model, batch["u"].float().reshape(-1, n, n), batch["a"].float(), coords, n)
        for j, i in enumerate(ids):
            err, t = (u[j] - true[j]).flatten(), true[j].flatten()
            edge = torch.cat((u[j, 0, :], u[j, -1, :], u[j, 1:-1, 0], u[j, 1:-1, -1]))
            row = {"index": i, "pressure_rel_l2": float(err.norm() / t.norm()),
                   "pressure_unobserved_rel_l2": float(err[unobs].norm() / t[unobs].norm()),
                   "pressure_observed_rel_l2": float(err[obs_idx].norm() / t[obs_idx].norm()),
                   "pressure_amplitude_ratio": float(u[j].norm() / true[j].norm()),
                   "pressure_mse_phys": float(err.square().mean()), "boundary_pressure_rms": float(_rmse(edge)),
                   "boundary_pressure_max_abs": float(edge.abs().max())}
            row.update({k: float(v[j]) for k, v in est.items()})
            row.update({f"true_{k}": float(v[j]) for k, v in est_true.items()})
            known = Lu[j] - f
            row.update(known_residual_mean=float(known.mean()), known_residual_mse=float(known.square().mean()),
                       known_residual_projected=float(proj_res(known)))
            missing = None if forcing is None else epsilon * forcing.to(device)
            if forcing is not None:
                truth = Lu[j] - f_true - missing
                disc = Lt[j] - f_true - missing
                row.update(true_residual_mse=float(truth.square().mean()), true_residual_projected=float(proj_res(truth)),
                           discretization_residual_rms=float(_rmse(disc)), discretization_residual_projected=float(proj_res(disc)))
            if raw is not None:
                w = c4.mean_weight(kind, grid, raw.double())
                d_raw, d_raw_t = raw[j].double(), raw_t[j].double()
                d_app = c4.applied_delta(kind, d_raw[None], grid)[0]
                d_app_t = c4.applied_delta(kind, d_raw_t[None], grid)[0]
                corrected = known + d_app
                row.update(corrected_residual_mean=float(corrected.mean()), corrected_residual_mse=float(corrected.square().mean()),
                           corrected_residual_projected=float(proj_res(corrected)))
                row.update(field_stats("raw_corr", d_raw, w))
                row.update(field_stats("applied_corr", d_app, w))
                row.update(field_stats("truepressure_applied_corr", d_app_t, w))
                if constrained:
                    C = wf.coverage_matched_A(d_app[None], grid.V)[0]
                    scale = float((wf.coverage_matched_A(d_raw.abs()[None], grid.V)[0] * grid.B).sum())
                    row["identity_sum_BC_relative"] = float((C * grid.B).sum().abs()) / scale if scale > 0 else 0.0
                if forcing is not None:
                    target = -missing
                    row.update(recovery("raw_vs_true_term", d_raw, target, grid))
                    row.update(recovery("applied_vs_true_term", d_app, target, grid))
                    row.update(recovery("truepressure_applied_vs_true_term", d_app_t, target, grid))
                    # what the correction would be if it only absorbed the pressure-prediction error
                    row.update(recovery("applied_vs_pressure_error_term", d_app, -(Lu[j] - Lt[j]), grid))
                    row["applied_corr_pred_minus_truepressure_rms"] = float(_rmse(d_app - d_app_t))
                    if i in map_ids:
                        maps[i] = {"target": target.float().cpu().numpy(), "learned_raw": d_raw.float().cpu().numpy(),
                                   "learned_applied": d_app.float().cpu().numpy(), "learned_applied_true_pressure": d_app_t.float().cpu().numpy()}
            rows.append(row)
    model.train(was_training)
    summary, keys = {}, []
    for r in rows:
        keys += [k for k in r if k not in keys and k != "index"]
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        summary[k] = float(np.mean(vals)) if vals else None
    fin = pc.finalize_stats(acc)
    for k in ("pressure_rmse_total", "pressure_rmse_interface", "pressure_rmse_away", "pressure_relnorm_interface", "pressure_relnorm_away"):
        summary[k] = fin[k]
    summary.update(n_fields=len(rows), learned_f=f_value, f_true=f_true, epsilon=epsilon)
    return summary, rows, maps


def source_table(rows, f_true: float) -> list[dict]:
    return diag.source_table(rows, f_true)


def group_gradients(args, model, kind, fparam, groups, ds, coords, sparse_idx, u_scale, grid, mode_train, forks):
    """Fixed update groups, eval or dropout mode (same definitions as step4b2_diag.group_gradients)."""
    rows, was_training = [], model.training
    params, group = diag.param_groups(model)
    n, w_pde = args.resolution, args.w_pde
    with torch.random.fork_rng(devices=forks):
        model.train(mode_train)
        for bi, micro in enumerate(groups):
            acc: dict = {}
            for mi, ids in enumerate(micro):
                torch.manual_seed(1000 + bi * len(micro) + mi)
                batch = c4.train_batch(ds, ids, coords.device)
                pred = dp.predict_points(model, batch, coords[sparse_idx], max(args.query_chunk_size, len(sparse_idx)))
                terms = {"data": F.mse_loss(pred[:, :args.n_obs].float(), batch["ctx_feat"][..., 0].float()),
                         "bc": (pred[:, args.n_obs:].float() * u_scale).square().mean()}
                k = min(args.pde_batch_size, len(ids))
                pb = {key: v[:k] for key, v in batch.items()}
                full = dp.predict_points(model, pb, coords, args.query_chunk_size).reshape(k, n, n)
                a = pb["a"].float()
                t = c4.physics_terms(kind, full.float() * u_scale, a, fparam(), c4.raw_delta(model, full, a, coords, n), grid, args.w_delta_reg)
                terms.update(res=t["res"], pen=t["pen"], total=t["res"] + t["pen"])
                for name, value in terms.items():
                    if value.requires_grad:
                        g = torch.autograd.grad(value, params + [fparam.log_f], retain_graph=True, allow_unused=True)
                        gf = 0.0 if g[-1] is None else float(g[-1])
                        g = [torch.zeros_like(p) if x is None else x.detach() for x, p in zip(g[:-1], params)]
                    else:
                        g, gf = [torch.zeros_like(p) for p in params], 0.0
                    old = acc.get(name)
                    g = [x / len(micro) for x in g]
                    acc[name] = [g if old is None else [s + x for s, x in zip(old[0], g)],
                                 gf / len(micro) + (old[1] if old else 0.0), float(value) / len(micro) + (old[2] if old else 0.0)]
            vec = lambda nm, gr: diag._flat(acc[nm][0], params, group, gr)  # noqa: E731
            obs = {gr: args.w_data * vec("data", gr) + args.w_bc * vec("bc", gr) for gr in diag.GROUPS}
            go, gp = obs["backbone"], vec("total", "backbone")
            no, np_ = float(go.norm()), float(gp.norm())
            rows.append({"batch": bi, "mode": "train" if mode_train else "eval", "gnorm_obs": no, "gnorm_physics": np_,
                         "gnorm_physics_weighted": w_pde * np_, "R_raw": np_ / no if no > 0 else None,
                         "R_weighted": w_pde * np_ / no if no > 0 else None,
                         "cosine_obs_physics": float(torch.dot(go, gp) / (go.norm() * gp.norm())) if no * np_ > 0 else None,
                         "gnorm_penalty_weighted": w_pde * float(vec("pen", "backbone").norm()),
                         "gnorm_attention_physics_weighted": w_pde * float(vec("total", "attention").norm()),
                         "gnorm_equation_physics_weighted": w_pde * float(vec("total", "equation").norm()),
                         "loss_data_normalized": acc["data"][2], "loss_bc_physical": acc["bc"][2],
                         "loss_physics_residual": acc["res"][2], "L_delta_raw": acc["pen"][2] / args.w_delta_reg,
                         "dL_dlogf_weighted": w_pde * acc["total"][1], "f_used": float(fparam())})
    model.train(was_training)
    return rows

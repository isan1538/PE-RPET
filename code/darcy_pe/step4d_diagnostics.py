#!/usr/bin/env python3
"""Step 4D measurements (no weight changes). Network forward float32; operators and statistics float64.

correction(full_norm [B,n,n], a [B,n,n], global_context) -> APPLIED correction at interior nodes [B,n-2,n-2], or None.
target: hidden delta_true per split ([N or 1,n-2,n-2]), evaluation only."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import darcy_pe as dp
import pe_plan_common as pc
import step4b2_diag as diag
import step4c_common as c4
import step4c_diagnostics as d4
import weak_form as wf
from data_utils import fixed_sensor_indices

DIST_BINS = ((0, 2), (2, 4), (4, 8), (8, 1e9))  # distance to the nearest sensor, in grid spacings


def sensor_distance(n: int, obs_idx: torch.Tensor) -> torch.Tensor:
    ij = torch.arange(n, device=obs_idx.device)
    X, Y = torch.meshgrid(ij, ij, indexing="ij")
    pts = torch.stack((X.flatten(), Y.flatten()), 1).double()
    s = pts[obs_idx]
    return torch.cat([torch.cdist(pts[i:i + 4096], s).amin(1) for i in range(0, len(pts), 4096)])


def context_of(model, batch):
    """Encoder global token without disturbing the random stream of the training loop."""
    forks = [batch["ctx_feat"].device] if batch["ctx_feat"].is_cuda else []
    with torch.random.fork_rng(devices=forks):
        return model.encode_context(batch["ctx_feat"], batch["ctx_pos"])[1]


@torch.no_grad()
def evaluate(args, model, f_value, ds, indices, coords, obs_idx, u_scale, grid, keep, correction, *, target=None,
             observer=None, map_ids=(), batch_size=2, f_true=1.0, need_context=False):
    """Returns (summary, per-field rows, maps)."""
    was_training = model.training
    model.eval()
    device, n = coords.device, args.resolution
    unobs = torch.ones(n * n, dtype=torch.bool, device=device)
    unobs[obs_idx] = False
    common = torch.ones(n * n, dtype=torch.bool, device=device)
    common[torch.from_numpy(fixed_sensor_indices(n, 1000, 123)).to(device)] = False
    common = common.reshape(n, n)
    common[0, :] = common[-1, :] = False
    common[:, 0] = common[:, -1] = False
    common = common.flatten()
    dist = sensor_distance(n, obs_idx)
    f = torch.tensor(f_value, dtype=torch.float64, device=device)
    den_b = (grid.B * grid.B).sum()
    proj_res = lambda r: (wf.coverage_matched_A(r[None], grid.V)[0].square().sum() / den_b)  # noqa: E731
    W = grid.W[1:-1, 1:-1].double()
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
        est = diag.source_estimates(u, a, grid, keep)
        Lu, Lt = dp.operator(u, a), dp.operator(true, a)
        ctx = context_of(model, batch) if need_context else None
        delta = correction(full, batch["a"].float(), ctx)
        delta_tp = correction(batch["u"].float().reshape(-1, n, n), batch["a"].float(), ctx)
        for j, i in enumerate(ids):
            err, t = (u[j] - true[j]).flatten(), true[j].flatten()
            edge = torch.cat((u[j, 0, :], u[j, -1, :], u[j, 1:-1, 0], u[j, 1:-1, -1]))
            row = {"index": i, "pressure_rel_l2": float(err.norm() / t.norm()),
                   "pressure_unobserved_rel_l2": float(err[unobs].norm() / t[unobs].norm()),
                   "pressure_common_heldout_rel_l2": float(err[common].norm() / t[common].norm()),
                   "boundary_pressure_rms": float(edge.square().mean().sqrt())}
            for lo, hi in DIST_BINS:
                m = unobs & (dist > lo) & (dist <= hi)
                name = f"rmse_dist_{lo}_{'inf' if hi > 1e8 else hi}"
                row[name] = float(err[m].square().mean().sqrt()) if bool(m.any()) else None
            row.update({k: float(v[j]) for k, v in est.items()})
            known = Lu[j] - f
            row.update(known_residual_mean=float(known.mean()), known_residual_mse=float(known.square().mean()),
                       known_residual_projected=float(proj_res(known)))
            goal = None
            if target is not None:
                goal = torch.as_tensor(np.asarray(target[i if len(target) > 1 else 0]), dtype=torch.float64, device=device)
                truth = Lu[j] - f_true + goal
                disc = Lt[j] - f_true + goal
                m = float((W * goal).sum() / W.sum())
                row.update(true_residual_mse=float(truth.square().mean()), true_residual_projected=float(proj_res(truth)),
                           discretization_residual_rms=float(disc.square().mean().sqrt()), target_weighted_mean=m,
                           expected_f_effective=f_true - m)
            if delta is not None:
                app = delta[j].double()
                corrected = known + app
                row.update(corrected_residual_mean=float(corrected.mean()), corrected_residual_mse=float(corrected.square().mean()),
                           corrected_residual_projected=float(proj_res(corrected)))
                row.update(d4.field_stats("corr", app, W))
                row["identity_sum_BC"] = float((wf.coverage_matched_A(app[None], grid.V)[0] * grid.B).sum())
                if goal is not None:
                    row.update(d4.recovery("corr_vs_true", app, goal, grid))
                    row.update(d4.recovery("corr_truepressure_vs_true", delta_tp[j].double(), goal, grid))
                    if observer is not None:
                        row.update({f"corr_{k}": v for k, v in observer.norms(app - goal).items()})
                if i in map_ids:
                    maps[i] = {"learned_applied": app.float().cpu().numpy(), "learned_applied_true_pressure": delta_tp[j].float().cpu().numpy(),
                               **({} if goal is None else {"target": goal.float().cpu().numpy()}),
                               "pressure_error": (u[j] - true[j]).float().cpu().numpy()}
            elif i in map_ids:
                maps[i] = {"pressure_error": (u[j] - true[j]).float().cpu().numpy()}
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
    summary.update(n_fields=len(rows), learned_f=f_value, f_true=f_true)
    return summary, rows, maps


def group_gradients(args, model, fparam, groups, ds, coords, sparse_idx, u_scale, grid, terms_of, structured, mode_train, forks):
    """Fixed update groups (step4b2 definitions and seeds). terms_of(batch_k, full, a) -> physics terms dict."""
    rows, was_training = [], model.training
    params, group = diag.param_groups(model)
    extra = list(structured.parameters()) if structured is not None else []
    allp = params + extra
    group = group + ["coefficients"] * len(extra)
    names = diag.GROUPS + ("coefficients",)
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
                t = terms_of(pb, full, pb["a"].float())
                terms.update(res=t["res"], pen=t["pen"], total=t["res"] + t["pen"])
                for name, value in terms.items():
                    if value.requires_grad:
                        g = torch.autograd.grad(value, allp + [fparam.log_f], retain_graph=True, allow_unused=True)
                        gf = 0.0 if g[-1] is None else float(g[-1])
                        g = [torch.zeros_like(p) if x is None else x.detach() for x, p in zip(g[:-1], allp)]
                    else:
                        g, gf = [torch.zeros_like(p) for p in allp], 0.0
                    old = acc.get(name)
                    g = [x / len(micro) for x in g]
                    acc[name] = [g if old is None else [s + x for s, x in zip(old[0], g)],
                                 gf / len(micro) + (old[1] if old else 0.0), float(value) / len(micro) + (old[2] if old else 0.0)]

            def vec(name, gr):
                part = [g.reshape(-1) for g, x in zip(acc[name][0], group) if x == gr]
                return torch.cat(part).double() if part else torch.zeros(1, dtype=torch.float64, device=coords.device)

            go = args.w_data * vec("data", "backbone") + args.w_bc * vec("bc", "backbone")
            gp = vec("total", "backbone")
            no, np_ = float(go.norm()), float(gp.norm())
            rows.append({"batch": bi, "mode": "train" if mode_train else "eval", "gnorm_obs": no, "gnorm_physics": np_,
                         "gnorm_physics_weighted": w_pde * np_, "R_weighted": w_pde * np_ / no if no > 0 else None,
                         "cosine_obs_physics": float(torch.dot(go, gp) / (go.norm() * gp.norm())) if no * np_ > 0 else None,
                         **{f"gnorm_{g}_physics_weighted": w_pde * float(vec("total", g).norm()) for g in names[1:]},
                         "loss_data_normalized": acc["data"][2], "loss_bc_physical": acc["bc"][2],
                         "loss_physics_residual": acc["res"][2], "penalty_weighted_by_w_reg": acc["pen"][2],
                         "dL_dlogf_weighted": w_pde * acc["total"][1], "f_used": float(fparam())})
    model.train(was_training)
    return rows

#!/usr/bin/env python3
"""Step 4B-2 diagnostics. Nothing here changes a weight. Network predictions are float32 (the trained network); all
operators and statistics are float64. Random-number state is saved and restored by the callers (fork_rng)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

import darcy_pe as dp
import pe_plan_common as pc
import pe_plan_step2 as p2
import step4b2_physics as ph2
import weak_form as wf

GROUPS = ("backbone", "attention", "equation")


def param_groups(model):
    named = list(model.named_parameters())
    return ([p for _, p in named],
            ["attention" if n.startswith(p2.ATT) else "equation" if n.startswith(p2.EQ) else "backbone" for n, _ in named])


def _flat(grads, params, group, name):
    part = [g.reshape(-1) for g, gr in zip(grads, group) if gr == name]
    return torch.cat(part).double() if part else torch.zeros(0, dtype=torch.float64, device=params[0].device)


def group_gradients(args, model, fparam, groups, ds, coords, sparse_idx, u_scale, grid, form, mode_train: bool,
                    fork_devices) -> list[dict]:
    """One row per fixed update group (same definition and dropout seeds as the Step 4B-1 calibration)."""
    rows, was_training = [], model.training
    params, group = param_groups(model)
    n, w_pde = args.resolution, args.w_pde
    with torch.random.fork_rng(devices=fork_devices):
        model.train(mode_train)
        for bi, micro in enumerate(groups):
            acc: dict = {}
            for mi, ids in enumerate(micro):
                torch.manual_seed(1000 + bi * len(micro) + mi)
                batch = pc.to_device(default_collate([ds[i] for i in ids]), coords.device)
                pred = dp.predict_points(model, batch, coords[sparse_idx], max(args.query_chunk_size, len(sparse_idx)))
                terms = {"data": F.mse_loss(pred[:, :args.n_obs].float(), batch["ctx_feat"][..., 0].float()),
                         "bc": (pred[:, args.n_obs:].float() * u_scale).square().mean()}
                k = min(args.pde_batch_size, len(ids))
                pb = {key: v[:k] for key, v in batch.items()}
                full = dp.predict_points(model, pb, coords, args.query_chunk_size).reshape(k, n, n)
                a = pb["a"].float()
                delta = ph2.raw_delta(form, model, full, a, coords, n)
                t = ph2.physics_terms(form, full.float() * u_scale, a, fparam(), delta, grid, args.w_delta_reg)
                terms.update(res=t["res"], pen=t["pen"], total=t["res"] + t["pen"])
                for name, value in terms.items():
                    if value.requires_grad:
                        g = torch.autograd.grad(value, params + [fparam.log_f], retain_graph=True, allow_unused=True)
                        gf = 0.0 if g[-1] is None else float(g[-1])
                        g = [torch.zeros_like(p) if x is None else x.detach() for x, p in zip(g[:-1], params)]
                    else:
                        g, gf = [torch.zeros_like(p) for p in params], 0.0
                    if name not in acc:
                        acc[name] = [[x / len(micro) for x in g], gf / len(micro), float(value) / len(micro)]
                    else:
                        acc[name][0] = [s + x / len(micro) for s, x in zip(acc[name][0], g)]
                        acc[name][1] += gf / len(micro)
                        acc[name][2] += float(value) / len(micro)
            vec = lambda nm, gr: _flat(acc[nm][0], params, group, gr)  # noqa: E731
            obs = {gr: args.w_data * vec("data", gr) + args.w_bc * vec("bc", gr) for gr in GROUPS}
            go, gp, gd = obs["backbone"], vec("total", "backbone"), vec("data", "backbone")
            no, np_ = float(go.norm()), float(gp.norm())
            cos = lambda x, y: float(torch.dot(x, y) / (x.norm() * y.norm())) if float(x.norm() * y.norm()) > 0 else None  # noqa: E731
            rows.append({
                "batch": bi, "mode": "train" if mode_train else "eval",
                "loss_data_normalized": acc["data"][2], "loss_bc_physical": acc["bc"][2],
                "loss_physics_residual": acc["res"][2], "loss_physics_total": acc["total"][2],
                "L_delta_raw": acc["pen"][2] / args.w_delta_reg, "penalty_in_physics_objective": acc["pen"][2],
                "penalty_in_total_loss": w_pde * acc["pen"][2], "effective_regularization_coefficient": w_pde * args.w_delta_reg,
                "gnorm_data": float(gd.norm()), "gnorm_bc": float(vec("bc", "backbone").norm()), "gnorm_obs": no,
                "gnorm_physics": np_, "gnorm_physics_weighted": w_pde * np_,
                "gnorm_physics_residual": float(vec("res", "backbone").norm()), "gnorm_penalty": float(vec("pen", "backbone").norm()),
                "R_raw": np_ / no if no > 0 else None, "R_weighted": w_pde * np_ / no if no > 0 else None,
                "cosine_obs_physics": cos(go, gp), "cosine_data_physics": cos(gd, gp), "cosine_data_bc": cos(gd, vec("bc", "backbone")),
                "gnorm_total_backbone": float((go + w_pde * gp).norm()),
                "gnorm_attention_obs": float(obs["attention"].norm()), "gnorm_attention_physics_weighted": w_pde * float(vec("total", "attention").norm()),
                "gnorm_equation_obs": float(obs["equation"].norm()), "gnorm_equation_physics_weighted": w_pde * float(vec("total", "equation").norm()),
                "gnorm_equation_penalty_weighted": w_pde * float(vec("pen", "equation").norm()),
                "dL_dlogf_physics_raw": acc["total"][1], "dL_dlogf_weighted": w_pde * acc["total"][1],
                "f_used": float(fparam())})
    model.train(was_training)
    return rows


# ------------------------------------------------------------------------------------ frozen-field diagnostics
def family_keep(grid, device) -> dict:
    fam = [r["family"] for r in grid.table]
    keep = {name: torch.tensor([f == name for f in fam], device=device) for name in wf.FAMILIES}
    keep["all"] = torch.ones(len(fam), dtype=torch.bool, device=device)
    return keep


def source_estimates(u, a, grid, keep) -> dict:
    """Per-field source estimates [B] from a pressure field (float64): strong (all interior cells), historical no-jump,
    projected strong and weak (all 46 and the families G, L35, L20)."""
    Lu = dp.operator(u, a)
    smooth = (~dp.jump_mask(a)).double()
    out = {"strong_full": Lu.mean(dim=(1, 2)), "no_jump": (Lu * smooth).sum(dim=(1, 2)) / smooth.sum(dim=(1, 2))}
    A = {"projected": wf.coverage_matched_A(Lu, grid.V), "weak": wf.weak_A(u, a, grid.V)}
    for kind, values in A.items():
        for fam, k in keep.items():
            out[f"{kind}_{fam}"] = wf.ls_source(values, grid.B, k)
    return out


def _stats(x: torch.Tensor, prefix: str) -> dict:
    return {f"{prefix}_mean": x.mean(dim=(1, 2)), f"{prefix}_rms": x.square().mean(dim=(1, 2)).sqrt(),
            f"{prefix}_std": x.std(dim=(1, 2)), f"{prefix}_max_abs": x.abs().amax(dim=(1, 2))}


@torch.no_grad()
def evaluate_split(args, model, f_value: float, ds, indices, coords, obs_idx, u_scale, grid, form, keep,
                   batch_size: int) -> tuple[dict, list[dict]]:
    """grid: float64. Returns (summary for the split, one row per field)."""
    was_training = model.training
    model.eval()
    device, n = coords.device, args.resolution
    unobs = torch.ones(n * n, dtype=torch.bool, device=device)
    unobs[obs_idx] = False
    f = torch.tensor(f_value, dtype=torch.float64, device=device)
    rows, acc = [], {}
    for s in range(0, len(indices), batch_size):
        ids = indices[s:s + batch_size]
        batch = pc.to_device(default_collate([ds[int(i)] for i in ids]), device)
        full = dp.predict_points(model, batch, coords, args.query_chunk_size).float().reshape(-1, n, n)
        u, true = full.double() * u_scale, batch["u"].double().reshape(-1, n, n) * u_scale
        a = batch["a"].double()
        for k, v in pc.field_stats(u, true, a, f_value, False).items():
            acc[k] = acc.get(k, 0.0) + v
        err = (u - true).flatten(1)
        cols = {"pressure_rel_l2": err.norm(dim=1) / true.flatten(1).norm(dim=1),
                "pressure_unobserved_rel_l2": err[:, unobs].norm(dim=1) / true.flatten(1)[:, unobs].norm(dim=1),
                "pressure_mse_phys": err.square().mean(dim=1)}
        edge = torch.cat((u[:, 0, :], u[:, -1, :], u[:, 1:-1, 0], u[:, 1:-1, -1]), dim=1)
        cols["boundary_pressure_rms"] = edge.square().mean(dim=1).sqrt()
        cols["boundary_pressure_max_abs"] = edge.abs().amax(dim=1)
        cols["boundary_rms_over_true_rms"] = cols["boundary_pressure_rms"] / true.flatten(1).square().mean(dim=1).sqrt()
        cols.update(source_estimates(u, a, grid, keep))
        cols.update({f"true_{k}": v for k, v in source_estimates(true, a, grid, keep).items()})
        # residuals before / after the correction, and correction statistics (predicted and true field)
        for prefix, field_norm, field in (("", full, u), ("true_", batch["u"].float().reshape(-1, n, n), true)):
            r = dp.operator(field, a) - f
            cols[f"{prefix}strong_resid_mean_before"] = r.mean(dim=(1, 2))
            cols[f"{prefix}strong_resid_mse_before"] = r.square().mean(dim=(1, 2))
            raw = ph2.raw_delta(form, model, field_norm, batch["a"].float(), coords, n)
            one = [ph2.physics_terms(form, field[i:i + 1], a[i:i + 1], f, None if raw is None else raw[i:i + 1].double(),
                                     grid, args.w_delta_reg) for i in range(len(field))]
            cols[f"{prefix}own_residual_after"] = torch.stack([t["res"] for t in one])
            cols[f"{prefix}own_residual_before"] = torch.stack([ph2.physics_terms(form, field[i:i + 1], a[i:i + 1], f, None, grid, 0.0)["res"]
                                                                for i in range(len(field))])
            if raw is None:
                continue
            raw = raw.double()
            dc, _ = ph2.centred(form, raw, grid)
            inner = (lambda x: x[:, 1:-1, 1:-1]) if form == "weak" else (lambda x: x)
            corrected = r + inner(dc)
            cols[f"{prefix}strong_resid_mean_after"] = corrected.mean(dim=(1, 2))
            cols[f"{prefix}strong_resid_mse_after"] = corrected.square().mean(dim=(1, 2))
            cols.update(_stats(inner(raw), f"{prefix}raw_corr"))
            cols.update(_stats(inner(dc), f"{prefix}centered_corr"))
            if form == "weak":
                for name, x in (("raw", raw), ("centered", dc)):
                    edge_x = torch.cat((x[:, 0, :], x[:, -1, :], x[:, 1:-1, 0], x[:, 1:-1, -1]), dim=1)
                    cols[f"{prefix}{name}_corr_boundary_rms"] = edge_x.square().mean(dim=1).sqrt()
                    cols[f"{prefix}{name}_corr_boundary_max_abs"] = edge_x.abs().amax(dim=1)
                mean_c = wf.integrate_product(dc, grid.W[None])[:, 0] / wf.integrate_product(torch.ones_like(grid.W)[None], grid.W[None])[0, 0]
            else:
                w = torch.ones_like(dc[0]) if form == "strong" else grid.W[1:-1, 1:-1]
                mean_c = (dc * w).sum(dim=(1, 2)) / w.sum()
            cols[f"{prefix}weighted_corr_mean_abs"] = mean_c.abs()
            if form != "strong":
                V_dc = wf.integrate_product(dc, grid.V) if form == "weak" else wf.coverage_matched_A(dc, grid.V)
                scale = (wf.integrate_product(raw.abs(), grid.V) if form == "weak" else wf.coverage_matched_A(raw.abs(), grid.V))
                den = (scale * grid.B).sum(dim=1)
                cols[f"{prefix}identity_sum_BC_relative"] = torch.where(den > 0, (V_dc * grid.B).sum(dim=1).abs() / den, den)
        arrays = {k: v.detach().cpu().numpy() for k, v in cols.items()}
        rows += [{"index": int(i), **{k: float(v[j]) for k, v in arrays.items()}} for j, i in enumerate(ids)]
    model.train(was_training)
    summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "index"}
    for k in [k for k in rows[0] if k.endswith("max_abs") or k.endswith("weighted_corr_mean_abs") or k.endswith("identity_sum_BC_relative")]:
        summary[f"{k}_largest"] = float(max(r[k] for r in rows))
    fin = pc.finalize_stats(acc)
    for k in ("mean_Lu_all", "resid_mse_at_f_all", "true_mean_Lu_all", "true_resid_mse_at_f_all", "pressure_rmse_total",
              "pressure_rmse_interface", "pressure_rmse_away", "pressure_relnorm_interface", "pressure_relnorm_away",
              "mask_jump_cells_per_sample", "mask_interior_cells_per_sample"):
        summary[k] = fin[k]
    summary["learned_f"] = f_value
    summary["n_fields"] = len(rows)
    return summary, rows


def source_table(rows: list[dict], nominal: float) -> list[dict]:
    """Per estimator: mean over fields, error of the mean estimate, mean absolute individual-field error."""
    out = []
    for pre in ("", "true_"):
        for name in ["strong_full", "no_jump"] + [f"{k}_{fam}" for k in ("projected", "weak") for fam in ("all",) + wf.FAMILIES]:
            x = np.array([r[pre + name] for r in rows])
            out.append({"field": "true" if pre else "predicted", "estimator": name, "mean_source": float(x.mean()),
                        "std_source": float(x.std()), "abs_error_of_mean": float(abs(x.mean() - nominal)),
                        "mean_abs_individual_error": float(np.abs(x - nominal).mean())})
    return out

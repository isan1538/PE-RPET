#!/usr/bin/env python3
"""The one evaluation used for every Step 4D-X model (frozen, newly trained and reused), so that all tables are
comparable: Step 4D pressure / source / residual / correction measures, observed-sensor error, raw correction,
attention statistics and maps, Green-operator and inference cost. No weight changes."""
from __future__ import annotations

import time

import numpy as np
import torch

import darcy_pe as dp
import step4b2_diag as diag
import step4b_physics as ph
import step4c_common as c4
import step4c_diagnostics as d4
import step4d_common as d
import step4d_diagnostics as dg
import step4d_projection as pj
import step4d_train as st
import step4dx_attention as att
from data_utils import fixed_sensor_indices  # noqa: F401  (same sensor definition as the datasets)

ATTENTION_FIELDS = (0, 1, 2, 3)  # fixed validation fields for attention statistics


def full_eval(model, args, f_value: float, data_path, norm_path, gen_c, epsilon: float, n_obs: int, splits, device,
              *, limit: int = 0, maps: bool = True):
    """Returns (summaries per split, per-field rows, attention rows, map arrays)."""
    args.n_obs = n_obs
    ds, u_scale = d.datasets(data_path, norm_path, args.resolution, n_obs, splits=tuple(sorted(set(splits) | {"val"})))
    target = d.load_target(gen_c / "evaluation_only_forcing.npz", "C1", epsilon)
    coords = torch.from_numpy(ds["val"].coords).to(device)
    obs = torch.from_numpy(ds["val"].obs_idx).to(device)
    grid = ph.Grid4B(args.resolution, torch.float64, device)
    keep = diag.family_keep(grid, device)
    observer = pj.Observer(device, args.resolution)
    kind = "E" if args.method == "rpet" else "B"
    model.eval()
    applied, raw = st.correction_of("neural" if args.method == "rpet" else "pet", model, None, grid, coords, args.resolution)
    n = args.resolution
    summaries, per_field, amaps = {}, [], {}
    for split in splits:
        ids = list(range(len(ds[split])))[: limit or None]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        summary, rows, got = dg.evaluate(args, model, f_value, ds[split], ids, coords, obs, u_scale, grid, keep, applied,
                                         target=target[split], observer=observer, map_ids=d.MAP_SAMPLES.get(split, ()) if maps else (),
                                         batch_size=args.eval_batch_size)
        with torch.no_grad():
            for s in range(0, len(ids), args.eval_batch_size):
                chunk = ids[s:s + args.eval_batch_size]
                batch = c4.train_batch(ds[split], chunk, device)
                pred = dp.predict_points(model, batch, coords, args.query_chunk_size).float().reshape(-1, n, n)
                rawd = raw(pred, batch["a"].float(), None)
                # diagnostic only: the correction evaluated at the true pressure (never used in normal inference)
                truep = raw(torch.stack([ds[split][i]["u"] for i in chunk]).to(device).float().reshape(-1, n, n), batch["a"].float(), None)
                for j, i in enumerate(chunk):
                    row = rows[s + j]
                    truth = torch.from_numpy(ds[split].u_phys[i].astype(np.float64)).to(device).flatten()[obs]
                    err = pred[j].double().flatten()[obs] * u_scale - truth
                    row["pressure_observed_rel_l2"] = float(err.norm() / truth.norm())
                    if rawd is not None:
                        x = rawd[j].double()
                        goal = torch.as_tensor(np.asarray(target[split][i if len(target[split]) > 1 else 0]), dtype=torch.float64, device=device)
                        row.update(d4.recovery("raw_corr_vs_true", x, goal, grid))
                        if truep is not None:
                            row.update(d4.recovery("raw_corr_truepressure_vs_true", truep[j].double(), goal, grid))
                        row.update(raw_corr_mean=float(x.mean()), raw_corr_rms=float(x.square().mean().sqrt()), raw_corr_std=float(x.std()),
                                   raw_corr_weighted_mean=float((x * grid.W[1:-1, 1:-1]).sum() / grid.W[1:-1, 1:-1].sum()))
            # pure inference cost on one batch
            batch = c4.train_batch(ds[split], ids[: args.eval_batch_size], device)
            times = []
            for _ in range(3):
                att._sync(device)
                t0 = time.perf_counter()
                dp.predict_points(model, batch, coords, args.query_chunk_size)
                att._sync(device)
                times.append(time.perf_counter() - t0)
        for k in [k for k in rows[0] if k.startswith(("pressure_observed", "raw_corr"))]:
            values = [r[k] for r in rows if r[k] is not None]  # undefined metrics (zero target) stay null
            summary[k] = float(np.mean(values)) if values else None
        summary["inference_ms_per_field"] = 1000 * min(times) / len(batch["ctx_feat"])
        summary["inference_peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
        summaries[split] = summary
        per_field += [{"split": split, **r} for r in rows]
        amaps.update({f"{split}{i}_{k}": v for i, m in got.items() for k, v in m.items()})
    batch = c4.train_batch(ds["val"], [i for i in ATTENTION_FIELDS if i < len(ds["val"])], device)
    attention = att.statistics(model, batch, att.diagnostic_queries(coords))
    timing = att.green_timing(model, batch, coords)
    for s in summaries.values():
        s.update(timing)
    if maps:
        for split in summaries:
            one = c4.train_batch(ds[split], [0], device)
            nodes = att.fixed_query_nodes(one["a"][0].reshape(n, n).cpu().numpy())
            amaps.update({f"attn_{split}0_{k}": v for k, v in att.maps(model, one, coords, nodes).items()})
            amaps[f"attn_{split}0_a"] = one["a"][0].reshape(n, n).float().cpu().numpy()
    return summaries, per_field, attention, amaps


def kind_of(args) -> str:
    return "E" if args.method == "rpet" else "B"

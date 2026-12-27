#!/usr/bin/env python3
"""Step 4D-5: the nested sensor protocol and the frozen pretrained PET at every sensor density (no training). The
checkpoint was pretrained with 1000 observations; the encoder accepts any number of sensors without architecture change."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import step4b2_diag as diag  # noqa: E402
import step4b2_train as tr  # noqa: E402
import step4b_physics as ph  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4d_common as d  # noqa: E402
import step4d_diagnostics as dg  # noqa: E402
import step4d_train as st  # noqa: E402


def protocol(out: Path) -> list[dict]:
    rows = []
    for n in d.N_OBS:
        idx = d.sensors(n)
        rows.append({"n_obs": n, "sha256": hashlib.sha256(idx.tobytes()).hexdigest(), "indices": " ".join(map(str, idx))})
    out.mkdir(parents=True, exist_ok=True)
    c4.write_csv(out / "sensor_sets.csv", rows)
    return rows


def frozen_baseline(a, epsilons=(0.5,)) -> int:
    out = Path(a.dir) / "baseline"
    protocol(Path(a.dir))
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    args, _ = st.model_args(a.runs_root, "pet", a.tiny, 0)
    args.seed = 0
    dp.seed_everything(0)
    model = st.build_model(args, torch.load(a.pretrained, map_location="cpu", weights_only=False), device).eval()
    before = pc.sha256_file(a.pretrained)
    grid = ph.Grid4B(args.resolution, torch.float64, device)
    keep = diag.family_keep(grid, device)
    summary, per_field = [], []
    for eps in epsilons:
        path = c4.data_file(Path(a.gen_c), eps)
        target = d.load_target(Path(a.gen_c) / "evaluation_only_forcing.npz", "C1", eps)
        for n in d.N_OBS:
            args.n_obs = n
            ds, u_scale = d.datasets(path, a.data_path, args.resolution, n, splits=("val",) if a.val_only else ("val", "test"))
            coords = torch.from_numpy(ds["val"].coords).to(device)
            obs = torch.from_numpy(ds["val"].obs_idx).to(device)
            for split in ds:
                ids = list(range(len(ds[split])))[: a.smoke_eval or None]
                s, rows, _ = dg.evaluate(args, model, 1.0, ds[split], ids, coords, obs, u_scale, grid, keep,
                                         lambda full, perm, ctx: None, target=target[split], batch_size=args.eval_batch_size)
                s.pop("learned_f")
                key = {"epsilon": eps, "n_obs": n, "split": split}
                summary.append({**key, **s})
                per_field += [{**key, **r} for r in rows]
                print(f"  frozen eps {eps} n_obs {n} {split}: rel L2 {s['pressure_rel_l2']:.5f}", flush=True)
    assert pc.sha256_file(a.pretrained) == before
    c4.write_csv(out / "frozen_summary.csv", summary)
    c4.write_csv(out / "frozen_per_field.csv", per_field)
    return 0

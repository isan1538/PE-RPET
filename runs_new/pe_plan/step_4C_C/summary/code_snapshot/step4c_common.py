#!/usr/bin/env python3
"""Step 4C shared definitions: model kinds, experiment matrices, datasets (no target leakage) and the physics
objective. New file; all Step 4B files are used unchanged."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402,F401
import pe_plan_common as pc  # noqa: E402
import pe_plan_step3 as p3  # noqa: E402
import step4b2_physics as ph2  # noqa: E402
import step4b_physics as ph  # noqa: E402
import weak_form as wf  # noqa: E402
from data_utils import SparseDarcyDataset, compute_train_u_scale  # noqa: E402

ROOT = HERE.parent.parent / "runs_new" / "pe_plan"

# kind -> (method, physics form, zero-mean constraint, fixed physics weight, short name)
KINDS = {
    "A": ("pet", "strong", False, 1e-6, "PET strong"),
    "B": ("pet", "projected", False, 3.5e-4, "PET projected"),
    "D": ("rpet", "strong", True, 1e-6, "constrained R-PET strong"),
    "E": ("rpet", "projected", True, 3.5e-4, "constrained R-PET projected"),
    "U": ("rpet", "projected", False, 3.5e-4, "unrestricted R-PET projected"),
}
W_DELTA_REG = 1e-4
F_INITS = {"A": (0.936, 2.0), "B": (0.4, 2.5), "C": (0.936, 2.0)}
SEEDS_A = (0, 1, 2, 3, 4)
KINDS_A = ("A", "B", "D", "E")
F_TRUE_B = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
KINDS_B = ("B", "E")
EPSILONS_C = (0.0, 0.10, 0.25, 0.50)
KINDS_C = ("B", "U", "E")
MAP_SAMPLES = {"val": (0,), "test": (0, 1, 2)}  # predetermined indices for correction maps
CODE = ("step4c_common.py", "step4c_train.py", "step4c_diagnostics.py", "step4c_verify.py", "step4c_darcy_solver.py",
        "step4c_multiseed.py", "step4c_source_scaling.py", "step4c_missing_physics.py", "step4b2_train.py",
        "step4b2_physics.py", "step4b2_diag.py", "step4b2_verify.py", "step4b1_calibrate.py", "step4b_physics.py",
        "weak_form.py", "darcy_pe.py", "pe_plan_step2.py", "pe_plan_step3.py", "pe_plan_common.py")


def code_hashes() -> dict:
    return pc.script_hashes([HERE / f for f in CODE])


def spec(exp: str, kind: str, f_init: float, seed: int = 0, f_true: float = 1.0, epsilon: float = 0.0) -> dict:
    if exp == "A":
        tag = f"{kind}_f{f_init}_seed{seed}"
    elif exp == "B":
        tag = f"{kind}_ftrue{f_true}_f{f_init}_seed{seed}"
    else:
        tag = f"{kind}_eps{epsilon:.2f}_f{f_init}_seed{seed}"
    return {"exp": exp, "kind": kind, "f_init": f_init, "seed": seed, "f_true": f_true, "epsilon": epsilon, "tag": tag}


def matrix(exp: str, seeds=None) -> list[dict]:
    """Every run of an experiment. A: 40 (the 8 seed-0 runs are references to Step 4B-2). B, C: 24 per seed."""
    if exp == "A":
        return [spec("A", k, f, s) for s in (seeds or SEEDS_A) for k in KINDS_A for f in F_INITS["A"]]
    if exp == "B":
        return [spec("B", k, f, s, f_true=c) for s in (seeds or (0,)) for c in F_TRUE_B for k in KINDS_B for f in F_INITS["B"]]
    return [spec("C", k, f, s, epsilon=e) for s in (seeds or (0,)) for e in EPSILONS_C for k in KINDS_C for f in F_INITS["C"]]


def exp_dir(exp: str) -> Path:
    return ROOT / f"step_4C_{exp}"


def data_file(data_dir: Path, epsilon: float) -> Path:
    return Path(data_dir) / f"darcy_sim_eps{epsilon:.2f}.npz"


# ------------------------------------------------------------------------------------ data
def datasets(data_path, norm_path, args, scale: float = 1.0, splits=("train", "val", "test")) -> tuple[dict, float]:
    """Normalisation ALWAYS from the original dataset (norm_path). scale multiplies every stored pressure value
    (observations, targets, boundary) - Experiment B. Permeability, sensors and splits are unchanged."""
    u_scale = compute_train_u_scale(norm_path, args.resolution)
    out = {}
    for s in splits:
        d = SparseDarcyDataset(data_path, s, args.resolution, args.n_obs, args.sensor_seed, u_scale)
        if scale != 1.0:
            d.u_phys = (d.u_phys.astype(np.float64) * scale).astype(np.float32)
        out[s] = d
    return out, u_scale


TRAIN_KEYS = ("ctx_feat", "ctx_pos", "a")


def train_batch(ds, ids, device) -> dict:
    """The ONLY data the training step sees: sensor (u/u_scale, a), sensor positions, full permeability.
    No pressure target, no source value, no hidden forcing."""
    items = [ds[int(i)] for i in ids]
    return {k: torch.stack([it[k] for it in items]).to(device) for k in TRAIN_KEYS}


# ------------------------------------------------------------------------------------ objective
def raw_delta(model, full_norm, a, coords, n):
    return None if model.equation_correction is None else p3.delta_of3(model, full_norm, a, coords, n)


def physics_terms(kind: str, u, a, f, delta, grid: ph.Grid4B, w_reg: float) -> dict:
    """A, B, D, E: exactly the Step 4B-2 objective. U: projected strong with the correction as produced (no centring):
    R_k = A_k - f B_k + C_k, C_k = h^2 sum v_k delta; penalty w_reg * mean(delta^2)."""
    method, form, constrained, _, _ = KINDS[kind]
    if not (method == "rpet" and not constrained):
        return ph2.physics_terms(form, u, a, f, delta, grid, w_reg)
    A = wf.coverage_matched_A(wf.strong_Lu(u, a), grid.V)
    C = wf.coverage_matched_A(delta, grid.V)
    R = A - f * grid.B + C
    return {"res": ((R * R).sum(dim=1) / (grid.B * grid.B).sum()).mean(), "pen": w_reg * delta.square().mean(),
            "L_delta": delta.square().mean(), "A": A, "C": C, "R": R, "delta_c": delta}


def mean_weight(kind: str, grid: ph.Grid4B, like: torch.Tensor) -> torch.Tensor:
    """Weight of the reported weighted correction mean: uniform (strong) or W_i = sum_k B_k v_k(i) (projected)."""
    return torch.ones_like(like[0]) if KINDS[kind][1] == "strong" else grid.W[1:-1, 1:-1].to(like.dtype)


def applied_delta(kind: str, delta, grid: ph.Grid4B):
    """The correction actually used in the residual: centred (D, E) or raw (U)."""
    if not KINDS[kind][2]:
        return delta
    return p3.center_delta(delta, mean_weight(kind, grid, delta).expand_as(delta))[0]


# ------------------------------------------------------------------------------------ small files
def write_csv(path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

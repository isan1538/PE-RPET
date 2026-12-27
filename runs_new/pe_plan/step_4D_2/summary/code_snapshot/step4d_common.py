#!/usr/bin/env python3
"""Step 4D shared definitions: model names, run specifications and matrices, datasets, hidden evaluation targets,
nested sensor sets and reuse of verified earlier runs. New file; Step 4B/4C files are used unchanged."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step4c_common as c4  # noqa: E402
from data_utils import SparseDarcyDataset, compute_train_u_scale, fixed_sensor_indices  # noqa: E402

ROOT = c4.ROOT
W_PDE, W_REG = 3.5e-4, 1e-4
LR_COEF = 5e-3  # structured coefficients: same learning rate as the source parameter (see STEP4D_design.md)
F_INITS = (0.936, 2.0)
STRUCTURED = ("fourier", "legendre", "bspline")
# name -> (method, Step 4C objective kind, description)
MODELS = {"pet": ("pet", "B", "PET projected"), "neural": ("rpet", "E", "constrained neural R-PET"),
          "unres": ("rpet", "U", "unrestricted neural R-PET"), "fourier": ("rpet", "E", "Fourier structured R-PET"),
          "legendre": ("rpet", "E", "Legendre structured R-PET"), "bspline": ("rpet", "E", "B-spline structured R-PET")}
CONTROL_4C = {"pet": "B", "neural": "E", "unres": "U"}
W_PDE_STUDY = (3.5e-5, 1.0e-4, 3.5e-4, 1.0e-3, 3.5e-3, 1.0e-2)
W_REG_STUDY = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
N_OBS = (1000, 500, 250, 100, 50)
MECHANISMS = ("C1", "C2", "C3", "C4", "C5", "C6")
MAP_SAMPLES = c4.MAP_SAMPLES
D4_FILES = ("step4d_common.py", "step4d_projection.py", "step4d_observability.py", "step4d_oracle.py", "step4d_basis.py",
            "step4d_structured.py", "step4d_train.py", "step4d_weights.py", "step4d_sparsity.py", "step4d_mechanisms.py",
            "step4d_solver.py", "step4d_diagnostics.py", "step4d_drive.py", "step4d_verify.py")


def code_hashes() -> dict:
    import pe_plan_common as pc
    return {**c4.code_hashes(), **pc.script_hashes([HERE / f for f in D4_FILES])}


def stage_dir(stage) -> Path:
    return ROOT / f"step_4D_{stage}"


def spec(model, f_init, epsilon, *, mech="C1", n_obs=1000, w_pde=W_PDE, w_reg=W_REG, seed=0, cond=False, no_att=False) -> dict:
    tag = f"{model}_{mech}_eps{epsilon:.2f}_f{f_init}_n{n_obs}_wp{w_pde:g}_wr{w_reg:g}_seed{seed}"
    tag += ("_cond" if cond else "") + ("_noatt" if no_att else "")
    return {"model": model, "f_init": float(f_init), "epsilon": float(epsilon), "mech": mech, "n_obs": int(n_obs),
            "w_pde": float(w_pde), "w_reg": float(w_reg), "seed": seed, "cond": cond, "no_att": no_att, "tag": tag}


def _floats(text):
    return tuple(float(x) for x in text.split(",") if x)


def require(env: dict, *names):
    missing = [n for n in names if not env.get(n)]
    if missing:
        raise SystemExit(f"set {', '.join(missing)} explicitly (no configuration is chosen automatically)")


def matrix(stage: int, env: dict | None = None) -> list[dict]:
    """Every joint-training run of a stage (4D-2 is in step4d_oracle). Includes runs that may be reused."""
    env = dict(os.environ) if env is None else env
    cond, no_att = env.get("COND") == "1", env.get("NO_ATT") == "1"
    if stage == 3:
        return [spec(m, f, e, cond=cond, no_att=no_att) for m in STRUCTURED for e in (0.25, 0.5) for f in F_INITS]
    require(env, "BASIS")
    basis = env["BASIS"]
    if basis not in MODELS or basis == "pet":
        raise SystemExit(f"BASIS must be one of {[m for m in MODELS if m != 'pet']}")
    if stage == 4:
        require(env, "STUDY")
        if env["STUDY"] == "pde":
            return [spec(m, f, 0.5, w_pde=w, cond=cond and m != "pet") for m in ("pet", basis) for w in W_PDE_STUDY for f in F_INITS]
        if env["STUDY"] == "reg":
            require(env, "W_PDE")
            return [spec(basis, f, 0.5, w_pde=float(env["W_PDE"]), w_reg=r, cond=cond) for r in W_REG_STUDY for f in F_INITS]
        raise SystemExit("STUDY must be pde or reg")
    require(env, "W_PDE", "W_REG")
    wp, wr = float(env["W_PDE"]), float(env["W_REG"])
    models = list(dict.fromkeys(("pet", "neural", basis)))
    if stage == 5:
        eps = (0.5,) + ((0.0,) if env.get("EPS0") == "1" else ())
        return [spec(m, f, e, n_obs=n, w_pde=wp, w_reg=wr, cond=cond and m in STRUCTURED)
                for e in eps for n in N_OBS for m in models for f in F_INITS]
    if stage == 6:
        require(env, "MECH")
        mechs = env["MECH"].split(",")
        if any(m not in MECHANISMS[1:] for m in mechs):
            raise SystemExit("MECH: comma list from C2,C3,C4,C5,C6 (C1 is the Step 4C-C / 4D-3 data)")
        import step4d_mechanisms as me
        return [spec(m, f, e, mech=k, w_pde=wp, w_reg=wr, cond=cond and m in STRUCTURED)
                for k in mechs for e in (_floats(env.get("EPS", "")) or me.LEVELS[k]) for m in models for f in F_INITS]
    raise SystemExit(f"no joint-training matrix for stage {stage}")


# ------------------------------------------------------------------------------------ data
def data_paths(s: dict, data_path, gen_c: Path, gen_6: Path) -> tuple[Path, Path]:
    """(training data file, evaluation-only hidden target file)."""
    if s["mech"] == "C1":
        return c4.data_file(gen_c, s["epsilon"]), Path(gen_c) / "evaluation_only_forcing.npz"
    stem = f"{s['mech']}_eps{s['epsilon']:.2f}"
    return Path(gen_6) / f"{stem}.npz", Path(gen_6) / f"{stem}_evaluation_only_target.npz"


def load_target(path: Path, mech: str, epsilon: float) -> dict:
    """Hidden true correction delta_true (sign convention -div(a grad u) - f + delta = 0), per split, [N or 1,139,139].
    EVALUATION ONLY: the training step never receives it."""
    with np.load(path) as z:
        if mech == "C1":
            t = (-epsilon * z["q"])[None]
            return {s: t for s in ("train", "val", "test")}
        return {s: z[s] for s in ("train", "val", "test")}


def sensor_order(resolution: int = 141, seed: int = 123, n_max: int = 1000) -> np.ndarray:
    """Farthest-point ordering of the original 1000 sensors, so that the first n of it are spread over the domain and
    the sets are nested. Deterministic: starts at the sensor nearest the centre; ties go to the smaller index."""
    base = fixed_sensor_indices(resolution, n_max, seed)
    xy = np.stack([base // resolution, base % resolution], 1).astype(np.float64)
    first = int(np.argmin(((xy - (resolution - 1) / 2) ** 2).sum(1)))
    order, dist = [first], ((xy - xy[first]) ** 2).sum(1)
    for _ in range(n_max - 1):
        nxt = int(np.argmax(dist))
        order.append(nxt)
        dist = np.minimum(dist, ((xy - xy[nxt]) ** 2).sum(1))
    return base[order]


def sensors(n_obs: int) -> np.ndarray:
    return np.sort(sensor_order()[:n_obs]).astype(np.int64)


def datasets(data_path, norm_path, resolution: int, n_obs: int, splits=("train", "val", "test")):
    """Normalisation always from the original dataset. Sensor values come from data_path."""
    u_scale = compute_train_u_scale(norm_path, resolution)
    obs = sensors(n_obs)
    out = {}
    for s in splits:
        d = SparseDarcyDataset(data_path, s, resolution, 1000, 123, u_scale)
        d.obs_idx = obs
        out[s] = d
    return out, u_scale


# ------------------------------------------------------------------------------------ reuse of verified runs
def reusable(s: dict, data_sha: str | None, verify: dict, val_only: bool = False, lr_coef: float = LR_COEF) -> Path | None:
    """A complete earlier run of exactly this configuration on exactly this data: Step 4C-C (only if the Step 4D
    trainer reproduced its first epoch) or an earlier Step 4D stage (same tag)."""
    cands = []
    plain = s["mech"] == "C1" and s["n_obs"] == 1000 and s["w_pde"] == W_PDE and s["w_reg"] == W_REG and s["seed"] == 0 \
        and not s["cond"] and not s["no_att"]
    if plain and s["model"] in CONTROL_4C and verify.get("replay", {}).get("ok"):
        cands.append(ROOT / "step_4C_C" / "runs" / f"{CONTROL_4C[s['model']]}_eps{s['epsilon']:.2f}_f{s['f_init']}_seed0")
    cands += [stage_dir(k) / "runs" / s["tag"] for k in (3, 4, 5)]
    for d in cands:
        if not (d / "result.json").is_file() or not (d / "run.json").is_file():
            continue
        res, run = c4.read_json(d / "result.json"), c4.read_json(d / "run.json")
        if res["status"] == "complete" and res["epochs_run"] == 60 and res["updates"] == 6180 and run["identity"]["data_sha256"] == data_sha \
                and run["identity"]["pretrained_sha256"] == "e1ff15d83fb4387d66ff34d04bc50b1101ea2f199f893b0979679b1a884518ae" \
                and run["identity"].get("lr_coef") in (None, lr_coef) and (val_only or res.get("test_evaluated", True)):
            return d
    return None

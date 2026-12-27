#!/usr/bin/env python3
"""Step 4D-X shared definitions: the six architectures, experiment matrices, hashes and reuse of verified runs."""
from __future__ import annotations

from pathlib import Path

import pe_plan_common as pc
import step4c_common as c4
import step4d_common as d

HERE = Path(__file__).resolve().parent
# arch -> (step4d model name, cross_bias, description)
ARCHS = {"XA": ("pet", "none", "original PET"), "XB": ("pet", "constant", "PET + constant Green cross-attention"),
         "XC": ("pet", "sensor", "PET + sensor Green cross-attention"), "XD": ("neural", "none", "constrained R-PET"),
         "XE": ("neural", "constant", "constrained R-PET + constant Green cross-attention"),
         "XF": ("neural", "sensor", "constrained R-PET + sensor Green cross-attention")}
# Values of the validated R-PET runs (darcy_cross_green_confirm, 3e27a1c / 4c7e338).
CROSS_STRENGTH, CROSS_GRID, CROSS_FLOOR = 0.5, 24, 1e-6
MODELS_PY_SHA = "4feb23ab888bffe6d72c6f89f176c2ff7612864817a62d05a36abe89623e8cdb"  # byte copy of R-PET code/darcy/src/models.py
EPSILONS = (0.0, 0.10, 0.25, 0.50)
F_INITS = (0.936, 2.0)
X3_ARCHS = ("XA", "XC", "XD", "XF")
FILES = ("step4dx_common.py", "step4dx_models.py", "step4dx_attention.py", "step4dx_diagnostics.py", "step4dx_train.py",
         "step4dx_frozen.py", "step4dx_verify.py", "step4dx_drive.py", "rpet_darcy/models.py", "rpet_darcy/rpet_core.py",
         "rpet_darcy/data_utils.py")


def code_hashes() -> dict:
    """Step 4D-X files plus everything Step 4D already fingerprints."""
    return {**d.code_hashes(), **{f: pc.sha256_file(HERE / f) for f in FILES}}


def stage_dir(x: int) -> Path:
    return c4.ROOT / f"step_4D_X{x}"


def spec(arch: str, f_init: float, epsilon: float, *, n_obs: int = 1000, seed: int = 0) -> dict:
    model, cross, _ = ARCHS[arch]
    return {"arch": arch, "model": model, "cross_bias": cross, "mech": "C1", "epsilon": epsilon, "f_init": f_init,
            "n_obs": n_obs, "w_pde": d.W_PDE, "w_reg": d.W_REG, "seed": seed, "cond": False, "no_att": False,
            "tag": f"{arch}_eps{epsilon:.2f}_f{f_init}_n{n_obs}_seed{seed}"}


def pilot_matrix() -> list[dict]:
    return [spec(a, f, 0.5) for a in ARCHS for f in F_INITS]


def full_matrix() -> list[dict]:
    """48 runs; the 12 pilot runs come first."""
    return pilot_matrix() + [spec(a, f, e) for e in (0.0, 0.10, 0.25) for a in ARCHS for f in F_INITS]


def sparse_matrix() -> list[dict]:
    return [spec(a, f, 0.5, n_obs=n) for n in d.N_OBS for a in X3_ARCHS for f in F_INITS]


def reusable(s: dict, data_sha: str, verify: dict, val_only: bool = False) -> Path | None:
    """A verified identical finished run elsewhere, or None.
    XA / XD equal Step 4C-C PET / constrained R-PET (and Step 4D runs of them); needs the replay check.
    XC / XF (X3 at 1000 sensors) may reuse a Step 4D-X2 run made with the same code."""
    if s["cross_bias"] == "none":
        return d.reusable(s, data_sha, verify, val_only)
    run = stage_dir(2) / "runs" / s["tag"]
    if (run / "result.json").exists() and (run / "final.pt").exists():
        res, rec = c4.read_json(run / "result.json"), c4.read_json(run / "run.json")
        if (res["status"] == "complete" and res["epochs_run"] == 60 and rec["identity"]["data_sha256"] == data_sha
                and rec["identity"]["script_sha256"] == code_hashes() and (val_only or res.get("test_evaluated", True))):
            return run
    return None

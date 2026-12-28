#!/usr/bin/env python3
"""Step 4D-X evaluations without any weight update.
 frozen(...)   the pretrained checkpoint with each architecture (X1, and the X3 frozen baselines per sensor count)
 finished(...) a trained or reused run, evaluated with the same code, so every table is comparable."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

import pe_plan_common as pc
import step4b2_train as tr
import step4c_common as c4
import step4d_train as st4d
import step4dx_common as dx
import step4dx_diagnostics as xd
import step4dx_models as xm


def _write(out: Path, meta: dict, summaries, per_field, attention, maps) -> None:
    out.mkdir(parents=True, exist_ok=True)
    c4.write_csv(out / "per_field.csv", per_field)
    c4.write_csv(out / "attention.csv", attention)
    np.savez_compressed(out / "maps.npz", **maps)
    tr.atomic_json(out / "summary.json", {**meta, "summaries": summaries, "script_sha256": dx.code_hashes(),
                                          "at": time.strftime("%F %T")})  # written last: marks completion


def _done(out: Path, meta: dict) -> bool:
    if not (out / "summary.json").exists():
        return False
    old = c4.read_json(out / "summary.json")
    return old.get("script_sha256") == dx.code_hashes() and all(old.get(k) == v for k, v in meta.items())


def data_of(a, epsilon: float):
    return c4.data_file(Path(a.gen_c), epsilon)


def frozen_tag(s: dict) -> str:
    return f"{s['arch']}_eps{s['epsilon']:.2f}_n{s['n_obs']}"


def frozen(a, s: dict, out: Path) -> str:
    """s: a dx.spec (f_init unused: nothing is trained; residuals use the true source f=1)."""
    splits = ("val",) if a.val_only else ("val", "test")
    meta = {"kind": "frozen", "arch": s["arch"], "cross_bias": s["cross_bias"], "epsilon": s["epsilon"], "n_obs": s["n_obs"],
            "splits": list(splits), "limit": a.smoke_eval, "data_sha256": pc.sha256_file(data_of(a, s["epsilon"])),
            "pretrained_sha256": pc.sha256_file(a.pretrained)}
    if _done(out, meta):
        return "complete already"
    if not a.tiny and meta["pretrained_sha256"] != st4d.cal.PRETRAINED_SHA:
        raise SystemExit("wrong pretrained checkpoint")
    device = torch.device(a.device)
    args, _ = st4d.model_args(a.runs_root, s["model"], a.tiny, 0)
    args.n_obs, args.seed = s["n_obs"], 0
    torch.manual_seed(args.seed)
    ck = torch.load(a.pretrained, map_location="cpu", weights_only=False)
    model = xm.build(args, ck, device, s["cross_bias"])
    before = [p.detach().clone() for p in model.parameters()]
    t0 = time.time()
    summaries, per_field, attention, maps = xd.full_eval(model, args, 1.0, data_of(a, s["epsilon"]), a.data_path, Path(a.gen_c),
                                                         s["epsilon"], s["n_obs"], splits, device, limit=a.smoke_eval)
    if any(not torch.equal(x, y) for x, y in zip(before, model.parameters())):
        raise RuntimeError("a frozen diagnostic changed the weights")
    _write(out, {**meta, "weights_unchanged": True, "seconds": time.time() - t0}, summaries, per_field, attention, maps)
    return f"{time.time() - t0:.0f}s"


def finished(a, s: dict, run_dir: Path, source: str, out: Path) -> str:
    splits = ("val",) if a.val_only else ("val", "test")
    res = c4.read_json(run_dir / "result.json")
    meta = {"kind": "trained", "arch": s["arch"], "cross_bias": s["cross_bias"], "epsilon": s["epsilon"], "n_obs": s["n_obs"],
            "f_init": s["f_init"], "tag": s["tag"], "source": source, "source_dir": str(run_dir), "splits": list(splits),
            "limit": a.smoke_eval, "data_sha256": pc.sha256_file(data_of(a, s["epsilon"])), "final_pt_sha256": res["final_pt_sha256"]}
    if _done(out, meta):
        return "complete already"
    if pc.sha256_file(run_dir / "final.pt") != res["final_pt_sha256"]:
        raise SystemExit(f"{run_dir}/final.pt does not match its result.json")
    device = torch.device(a.device)
    model, args, f_value = xm.load_run(run_dir, device, s["cross_bias"])
    t0 = time.time()
    summaries, per_field, attention, maps = xd.full_eval(model, args, f_value, data_of(a, s["epsilon"]), a.data_path, Path(a.gen_c),
                                                         s["epsilon"], s["n_obs"], splits, device, limit=a.smoke_eval)
    # the same model evaluated by the trainer must give the same pressure error
    difference = None
    trained = res["post_training_diagnostics"].get("val", {})
    if not a.smoke_eval and trained.get("pressure_rel_l2") is not None:
        difference = abs(summaries["val"]["pressure_rel_l2"] - trained["pressure_rel_l2"]) / trained["pressure_rel_l2"]
        if difference > 1e-3 and not a.tiny:
            raise RuntimeError(f"{s['tag']}: re-evaluated validation error differs from the run record by {difference:.2e}")
    _write(out, {**meta, "learned_f": f_value, "relative_difference_from_run_record": difference, "seconds": time.time() - t0},
           summaries, per_field, attention, maps)
    return f"{time.time() - t0:.0f}s"

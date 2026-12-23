#!/usr/bin/env python3
"""Validate the Step 4B-2 runs and pack the compact archive (no checkpoints, no datasets). Tables only; no ranking.
--partial: collect what exists (missing runs are listed, and validation still reports them)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent / "runs_new" / "pe_plan"
NAMES = {"A": ("pet", "A_pet_strong"), "B": ("pet", "B_pet_projected"), "C": ("pet", "C_pet_weak"),
         "D": ("rpet", "D_rpet_strong"), "E": ("rpet", "E_rpet_projected"), "F": ("rpet", "F_rpet_weak")}
W_PDE = {"A": 1e-6, "B": 3.5e-4, "C": 3.5e-4, "D": 1e-6, "E": 3.5e-4, "F": 3.5e-4}
F_INITS = (0.936, 2.0)
RUN_FILES = ("run.json", "result.json", "status.json", "history.csv", "updates.csv", "diagnostics.csv", "source_estimates.csv",
             "grad_diag.csv", "model_diag.csv", "final_per_field.csv", "final_source_estimates.csv")


def read(p):
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(p, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_dir(base: Path, cfg: str, f_init: float) -> Path:
    method, name = NAMES[cfg]
    return base / method / f"{name}_f{f_init}" / "seed_0"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", default=str(ROOT / "step_4B2"))
    p.add_argument("--archive_dir", default=str(ROOT / "_collected"))
    p.add_argument("--partial", action="store_true")
    p.add_argument("--no_archive", action="store_true")
    p.add_argument("--smoke", action="store_true", help="test only: stand-in model, fewer epochs")
    a = p.parse_args(argv)
    base = Path(a.dir)
    summ = base / "summary"
    summ.mkdir(parents=True, exist_ok=True)
    log, fails = [], []

    def check(name, ok):
        log.append(f"{'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            fails.append(name)

    runs, missing = {}, []
    for cfg in NAMES:
        for f_init in F_INITS:
            d = run_dir(base, cfg, f_init)
            absent = [f for f in RUN_FILES if not (d / f).is_file()]
            if absent:
                missing.append(f"{cfg} f_init {f_init}: missing {absent}")
                continue
            runs[(cfg, f_init)] = d
    check(f"all 12 runs have all expected files ({len(runs)}/12)", not missing)
    log += [f"      {m}" for m in missing]

    meta, raw, hist, families, grads = {}, [], [], [], []
    for (cfg, f_init), d in runs.items():
        tag = f"{cfg} f_init {f_init}"
        run, res = json.loads((d / "run.json").read_text()), json.loads((d / "result.json").read_text())
        meta[(cfg, f_init)] = (run, res)
        check(f"{tag}: complete", res["status"] == "complete" and json.loads((d / "status.json").read_text())["state"] == "complete")
        check(f"{tag}: config, start, fixed weight", (res["config"], res["f_init"]) == (cfg, f_init) and res["w_pde"] == W_PDE[cfg] and run["w_delta_reg"] == 1e-4)
        check(f"{tag}: same code and arguments from start to end", run["config_hash"] == res["config_hash"])
        h, u = read(d / "history.csv"), read(d / "updates.csv")
        check(f"{tag}: history and update rows complete", len(h) == res["epochs_run"] and len(u) == res["updates"])
        check(f"{tag}: losses and gradients finite", all(math.isfinite(float(r[k])) for r in u for k in ("loss_total", "grad_norm_preclip", "grad_norm_postclip", "f_after")))
        diag = read(d / "diagnostics.csv")
        check(f"{tag}: every diagnostic epoch present", sorted({int(r["epoch"]) for r in diag}) == run["diagnostic_epochs"])
        if not a.smoke:
            check(f"{tag}: 60 epochs, 6180 updates, GPU, real model", res["epochs_run"] == 60 and res["updates"] == 6180 and bool(run["environment"].get("gpu_name")) and not run["identity"]["tiny"])
            check(f"{tag}: final.pt present on this machine or result carries its hash", bool(res["final_pt_sha256"]))
        identity = [float(r["identity_sum_BC_relative"]) for r in u if r.get("identity_sum_BC_relative")]
        if identity:
            check(f"{tag}: sum_k B_k C_k relative <= 1e-3 in every update (float32)", max(identity) <= 1e-3)
        fin = res["post_training_diagnostics"]
        row = {"config": cfg, "name": res["name"], "method": res["method"], "formulation": res["formulation"], "f_init": f_init, "w_pde": res["w_pde"],
               "learned_f": res["learned_source"]["f_value"], "learned_f_abs_error": res["learned_source"]["abs_error_vs_1"],
               "learned_f_pct_error": res["learned_source"]["pct_error_vs_1"], "fraction_updates_clipped": res["fraction_updates_clipped"],
               "network_relative_weight_shift": res["network_relative_weight_shift"], "seconds": res["train_seconds_including_diagnostics"],
               "peak_memory_gb": res["peak_memory_gb"]}
        for split in ("val", "test", "train_full"):
            for k in ("pressure_rel_l2", "pressure_unobserved_rel_l2", "strong_full", "no_jump", "projected_all", "weak_all"):
                row[f"{split}_{k}"] = fin[split][k]
        raw.append(row)
        for r in read(d / "final_source_estimates.csv"):
            families.append({"config": cfg, "f_init": f_init, **r})
        hist += [{"config": cfg, "f_init": f_init, **r} for r in h]
        grads += [{"config": cfg, "f_init": f_init, **r} for r in read(d / "grad_diag.csv")]

    if meta:
        for key in ("backbone_sha256_at_init", "initial_prediction_sha256", "data_sha256", "obs_idx_sha256", "pretrained_sha256", "batch_order_sha256", "u_scale"):
            check(f"all runs share the same {key}", len({json.dumps(m[0]["matched"][key]) for m in meta.values()}) == 1)
        picks = {}
        for (cfg, f_init), d in runs.items():
            picks[(cfg, f_init)] = tuple(r["physics_pick_sha256"] for r in read(d / "history.csv"))
        check("all runs used the same physics samples in every epoch", len(set(picks.values())) == 1)
        check("all runs used the same code and torch", len({json.dumps([m[0]["identity"]["script_sha256"], m[0]["identity"]["torch"]], sort_keys=True) for m in meta.values()}) == 1)
        fp = {m[0]["matched"]["correction_init_fingerprints_sha256"]["equation"] for k, m in meta.items() if k[0] in "DEF"}
        check("D, E, F share the correction initialisation", len(fp) <= 1)

    sens = []
    for cfg in NAMES:
        if (cfg, 0.936) in meta and (cfg, 2.0) in meta:
            x, y = [next(r for r in raw if r["config"] == cfg and r["f_init"] == f) for f in F_INITS]
            sens.append({"config": cfg, **{f"{k}_{s}": v for k in ("learned_f", "val_pressure_rel_l2", "val_strong_full", "val_projected_all", "val_weak_all")
                                           for s, v in (("f0936", x[k]), ("f2", y[k]), ("difference", y[k] - x[k]))}})
    write(summ / "raw_comparison.csv", raw)
    write(summ / "initialization_sensitivity.csv", sens)
    write(summ / "source_estimates_final.csv", families)
    write(summ / "histories.csv", hist)
    write(summ / "gradient_diagnostics.csv", grads)
    lines = ["# Step 4B-2 raw values (final checkpoints; no ranking, no interpretation)", "",
             "| config | f_init | learned f | val rel L2 | val strong f | val no-jump f | val projected f | val weak f |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['config']} | {r['f_init']} | {r['learned_f']:.5f} | {r['val_pressure_rel_l2']:.5f} | {r['val_strong_full']:.5f} | "
              f"{r['val_no_jump']:.5f} | {r['val_projected_all']:.5f} | {r['val_weak_all']:.5f} |" for r in raw]
    (summ / "raw_results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    snap = summ / "code_snapshot"
    snap.mkdir(exist_ok=True)
    for f in ("step4b2_train.py", "step4b2_physics.py", "step4b2_diag.py", "step4b2_verify.py", "step4b_physics.py", "weak_form.py",
              "darcy_pe.py", "collect_pe_plan_step4b2.py", "run_pe_plan_step4b2.sh", "STEP4B2_implementation.md"):
        if (HERE / f).is_file():
            shutil.copy2(HERE / f, snap / f)
    ver = base / "verify" / "status.json"
    check("verification passed", ver.is_file() and json.loads(ver.read_text())["state"] == "passed")

    log.append(f"checks failed: {len(fails)}")
    (summ / "validation.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    files = [f for f in sorted(base.rglob("*")) if f.is_file() and f.suffix not in (".pt", ".npz", ".tmp") and f.name != "manifest.json"
             and not any(part.startswith("moved_") or ".moved_" in part for part in f.parts)]
    manifest = {str(f.relative_to(base)).replace("\\", "/"): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (summ / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("\n".join(log))
    if fails and not a.partial and not a.smoke:
        print("VALIDATION FAILED: no archive written (use --partial to pack what exists)")
        return 1
    if not a.no_archive:
        Path(a.archive_dir).mkdir(parents=True, exist_ok=True)
        arc = Path(a.archive_dir) / f"pe_plan_step_4B2_{platform.node()}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.tar.gz"
        with tarfile.open(arc, "x:gz") as tar:
            for f in files + [summ / "manifest.json"]:
                tar.add(f, arcname=f"step_4B2/{f.relative_to(base).as_posix()}")
        print(f"ARCHIVE: {arc}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

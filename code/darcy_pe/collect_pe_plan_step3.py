#!/usr/bin/env python3
"""Collect PE-RPET plan Step 3 (zero-mean equation correction) into a small archive for review.

Usage (from code/darcy_pe, standard library only; needs the two Step 3 runs AND the two completed Step 2 full R-PET
control runs, which are read, never modified):
  python collect_pe_plan_step3.py
Writes runs_new/pe_plan/_collected/pe_plan_step_3_<host>_<UTC time>.tar.gz (no weights, no data, no secrets) containing
the run files of the 2 Step 3 runs and the 2 Step 2 controls, launcher output, the code, validation.txt, results_table.md
and three raw CSVs:
  step3_raw_comparison.csv            long format: one row per run x split (controls and Step 3 side by side)
  step3_epoch_history.csv             one row per run x measured epoch (validation) incl. f, correction statistics
  step3_initialization_sensitivity.csv  final value for f_init 2.0 minus f_init 0.936, per method
Validation covers completeness, configuration, numerical validity, matching to the controls, zero-mean property and
gradient flow only. It does not interpret results, rank anything or choose anything. 'n/a' / blank means the quantity
does not exist for that run (the control has no centered correction) and is never a zero.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import platform
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from collect_pe_plan import (KEEP, SECRET, nonfinite_in_csv, nonfinite_in_json, read_csv, sh,  # noqa: E402
                             sha256_bytes, sha256_file)

ROOT = HERE.parent.parent
RUN_FILES = ["run.json", "result.json", "status.json", "command.txt", "f_history.csv", "history.csv",
             "diagnostics.csv", "grad_diag.csv"]
CODE_FILES = ["darcy_pe.py", "darcy_pe_v2.py", "darcy_pe_v3.py", "darcy_pe_v4.py", "pe_plan_common.py", "pe_plan_step2.py",
              "pe_plan_step3.py", "pe_plan_preflight.py", "run_pe_plan_step3.sh", "collect_pe_plan_step3.py",
              "test_pe_plan_step3.py"]
STARTS = (0.936, 2.0)
SPLITS = ("val", "test", "train_subset", "train_full")
ALLOWED_VS_CONTROL = {"output_dir", "config_name", "plan_step", "control_run_json", "zero_mean_equation_correction",
                      "init_checkpoint", "data_path", "device", "gpu", "num_workers", "overwrite"}


def plan():
    out = []
    for s in STARTS:
        out.append({"role": "control_step2", "step": "2", "config": f"rpetAE_f{s}", "f_init": s, "zm": False})
        out.append({"role": "step3_zero_mean", "step": "3", "config": f"rpetAEzm_f{s}", "f_init": s, "zm": True})
    return out


def fmt(x, nd=6, na="n/a"):
    if x is None or x == "":
        return na
    try:
        return f"{float(x):.{nd}g}"
    except (TypeError, ValueError):
        return str(x)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def get(d, *keys):
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "runs_new" / "pe_plan"))
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--nojump_dir", default=str(ROOT / "runs_new" / "darcy_pe" / "nojump"))
    ap.add_argument("--expect_epochs", type=int, default=60, help="smoke tests only")
    ap.add_argument("--expect_updates", type=int, default=6180, help="smoke tests only")
    a = ap.parse_args()
    eval_epochs = {e for e in (0, 1, 3, 6) if e <= a.expect_epochs} | {a.expect_epochs}
    root = Path(a.root)
    out_dir = Path(a.out_dir) if a.out_dir else root / "_collected"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = f"pe_plan_step_3_{platform.node()}_{stamp}"
    files: dict[str, bytes] = {}
    warnings: list[str] = []
    checks: list[tuple[str, bool, str]] = []

    def add(arc: str, path: Path) -> bool:
        if path.suffix.lower() not in KEEP or not path.exists():
            return False
        data = path.read_bytes()
        if SECRET.search(data.decode("utf-8", errors="replace")):
            warnings.append(f"excluded (looks like it contains a secret): {path}")
            return False
        files[f"{name}/{arc}"] = data
        return True

    def check(label: str, ok: bool, detail: str = "") -> None:
        checks.append((label, bool(ok), detail))

    loaded: dict[str, dict] = {}
    for spec in plan():
        rid = f"step_{spec['step']}/rpet/{spec['config']}/seed_0"
        rdir = root / rid
        tag = f"[{spec['role']} {spec['config']}]"
        present = rdir.exists()
        check(f"{tag} run directory exists", present, str(rdir))
        if not present:
            continue
        for f in RUN_FILES:
            check(f"{tag} file present: {f}", add(f"runs/{rid}/{f}", rdir / f))
        stp = json.loads((rdir / "status.json").read_text(encoding="utf-8")) if (rdir / "status.json").exists() else {}
        check(f"{tag} status complete", stp.get("state") == "complete", f"state={stp.get('state')}")
        if not all((rdir / f).exists() for f in RUN_FILES):
            continue
        res = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
        run = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        for f in RUN_FILES:
            p = rdir / f
            txt = p.read_text(encoding="utf-8", errors="replace")
            n = nonfinite_in_json(txt) if p.suffix == ".json" else (nonfinite_in_csv(txt) if p.suffix == ".csv" else 0)
            check(f"{tag} no NaN/inf in {f}", n == 0, f"{n} found" if n else "")
        args = run["args"]
        full = a.expect_epochs == 60
        want = {"method": "rpet", "w_pde": 0.01, "freeze_f": False, "freeze_network": False, "alternate": False,
                "exclude_jump_cells": True, "f_init": spec["f_init"], "seed": 0, "lr": 5e-5, "lr_f": 0.005,
                "epochs": a.expect_epochs, "plan_step": spec["step"], "w_bc": 1.0, "w_data": 1.0, "batch_size": 4,
                "grad_accum": 2, "beta_residual_attn": 0.1, "w_delta_reg": 1e-4,
                "no_attention_correction": False, "no_equation_correction": False,
                "pde_batch_size": 2 if full else args.get("pde_batch_size"),
                "n_obs": 1000 if full else args.get("n_obs"), "sensor_seed": 123 if full else args.get("sensor_seed")}
        for k, v in want.items():
            check(f"{tag} config {k} == {v}", args.get(k) == v or (isinstance(v, float) and abs(float(args.get(k)) - v) < 1e-6),
                  f"got {args.get(k)}")
        zm = bool(args.get("zero_mean_equation_correction", False))
        check(f"{tag} zero_mean_equation_correction == {spec['zm']}", zm == spec["zm"], f"got {zm}")
        check(f"{tag} variant label", run.get("variant") == ("rpet_AE_zeromean" if spec["zm"] else "rpet_AE_full"), str(run.get("variant")))
        md = run["modules"]
        check(f"{tag} both correction modules present with parameters",
              md["attention_correction_present"] and md["equation_correction_present"]
              and md["params_attention"] == (4480 if full else md["params_attention"]) and md["params_attention"] > 0
              and md["params_equation"] == (4545 if full else md["params_equation"]) and md["params_equation"] > 0
              and md["params_backbone"] == (1355137 if full else md["params_backbone"]), json.dumps({k: md[k] for k in md if k.startswith("params")}))
        check(f"{tag} initial predictions bitwise equal to plain PET with the same backbone",
              run["init_equivalence_with_plain_pet"]["bitwise_equal"] is True)
        check(f"{tag} backbone tensors equal the checkpoint", run["backbone_tensors_equal_checkpoint"]["equal"] == run["backbone_tensors_equal_checkpoint"]["checked"])
        check(f"{tag} updates == {a.expect_updates}", res.get("updates") == a.expect_updates, f"got {res.get('updates')}")
        check(f"{tag} final checkpoint reloaded equals training weights", res.get("final_checkpoint_equals_memory_weights") is True)
        diag = read_csv(rdir / "diagnostics.csv")
        grad = read_csv(rdir / "grad_diag.csv")
        got_epochs = {int(float(r["epoch"])) for r in diag}
        check(f"{tag} measured epochs == {sorted(eval_epochs)}", eval_epochs <= got_epochs, f"got {sorted(got_epochs)}")
        check(f"{tag} equation correction exactly zero at epoch 0", all(float(r["correction_rms_active"]) == 0.0 for r in diag if int(float(r["epoch"])) == 0))
        check(f"{tag} attention and equation modules receive gradient at every measured epoch",
              all(float(r["attention_grad_norm_total"]) > 0 and float(r["equation_grad_norm_total"]) > 0 for r in grad))
        mv = res["modules_verification"]
        check(f"{tag} correction parameters moved during training", mv["attention_params_changed"] is True and mv["equation_params_changed"] is True)
        fin = res["final_checkpoint_diagnostics_computed"]
        if spec["zm"]:
            check(f"{tag} result says zero-mean applied", res.get("step3_zero_mean_equation_correction") is True
                  and all(fin[s]["zero_mean_applied"] is True for s in SPLITS))
            worst = max(float(r["centered_max_abs_sample_mean_active"]) for r in diag)
            tol = 1e-5 * max(1.0, max(float(r["raw_correction_rms_active"]) for r in diag))
            check(f"{tag} max |per-sample weighted mean| of the centered correction <= {tol:.1e} at every measurement", worst <= tol, f"max {worst:.3e}")
            wf = max(fin[s]["centered_max_abs_sample_mean_active"] for s in SPLITS)
            check(f"{tag} same on the frozen final checkpoint (all four splits)", wf <= tol, f"max {wf:.3e}")
            check(f"{tag} gradient diagnostics describe the applied (centered) correction", all(r["zero_mean_applied"] == "True" for r in grad))
            fh = read_csv(rdir / "f_history.csv")
            amax = max(abs(float(r["max_abs_sample_mean_applied_train_window"])) for r in fh[1:] if r["max_abs_sample_mean_applied_train_window"] != "")
            check(f"{tag} training-time applied correction had per-sample weighted mean <= {tol:.1e}", amax <= tol, f"max {amax:.3e}")
            mt = run["matched_to_step2_control"]
            check(f"{tag} run.json: matched to the Step 2 control (all hashes / counts)", mt is not None and all(v is True for v in mt.values()), json.dumps(mt))
            dif = set(run["comparison_with_step2_control"]["differences"])
            check(f"{tag} only allowed arguments differ from the control", dif <= ALLOWED_VS_CONTROL, str(sorted(dif - ALLOWED_VS_CONTROL)))
        loaded[spec["config"]] = {"spec": spec, "run": run, "res": res, "diag": diag, "grad": grad, "rdir": rdir,
                                  "f_hist": read_csv(rdir / "f_history.csv")}

    # ---- cross-run: controls versus Step 3 -------------------------------------------------------------
    for s in STARTS:
        c, z = loaded.get(f"rpetAE_f{s}"), loaded.get(f"rpetAEzm_f{s}")
        if c is None or z is None:
            continue
        t = f"[f_init {s}]"
        rc, rz = c["run"], z["run"]
        for key in ("init_checkpoint_sha256", "data_sha256", "obs_idx_sha256", "backbone_sha256_at_init",
                    "correction_init_fingerprints_sha256", "trainable_parameters_incl_f", "u_scale", "f_init", "sensor_seed", "sizes"):
            check(f"{t} {key} equal in control and Step 3", rc.get(key) == rz.get(key))
        check(f"{t} initial prediction hash equal in control and Step 3",
              rc["init_equivalence_with_plain_pet"]["prediction_sha256"] == rz["init_equivalence_with_plain_pet"]["prediction_sha256"])
        diff = {k for k in set(rc["args"]) | set(rz["args"]) if rc["args"].get(k) != rz["args"].get(k)}
        check(f"{t} arguments identical except {sorted(ALLOWED_VS_CONTROL)}", diff <= ALLOWED_VS_CONTROL, str(sorted(diff - ALLOWED_VS_CONTROL)))
        for sp in ("val", "train_subset"):
            r0c = [r for r in c["diag"] if r["epoch"] in ("0", "0.0") and r["split"] == sp]
            r0z = [r for r in z["diag"] if r["epoch"] in ("0", "0.0") and r["split"] == sp]
            ok = bool(r0c and r0z) and all(r0c[0][k] == r0z[0][k] for k in
                                          ("pressure_rel_l2", "pressure_unobserved_rel_l2", "field_implied_f_active", "resid_mean_before_active", "resid_mse_at_f_active"))
            check(f"{t} epoch-0 {sp}: pressure, source and residual numbers identical in control and Step 3", ok)
        check(f"{t} identical measured-epoch sets", sorted({r['epoch'] for r in c["diag"]}) == sorted({r['epoch'] for r in z["diag"]}))
        ck = {c["run"]["init_checkpoint_sha256"], z["run"]["init_checkpoint_sha256"]}
        check(f"{t} one pretrained checkpoint", len(ck) == 1)

    # ---- tables ----------------------------------------------------------------------------------------
    def corr_cols(res_split, zm):
        """raw / centered statistics of one split: controls only have the raw (legacy) columns."""
        if zm:
            g = lambda k: res_split.get(k)  # noqa: E731
            return {"raw_corr_mean": g("raw_correction_mean_active"), "raw_corr_rms": g("raw_correction_rms_active"),
                    "raw_corr_std": g("raw_correction_std_active"),
                    "centered_corr_mean": g("centered_correction_mean_active"), "centered_corr_rms": g("centered_correction_rms_active"),
                    "centered_corr_std": g("centered_correction_std_active"),
                    "max_abs_sample_mean_raw": g("raw_max_abs_sample_mean_active"),
                    "max_abs_sample_mean_centered": g("centered_max_abs_sample_mean_active"),
                    "resid_mean_after_raw": g("raw_resid_mean_after_active"), "resid_mse_after_raw": g("raw_resid_mse_after_active"),
                    "resid_mean_after_centered": g("centered_resid_mean_after_active"),
                    "resid_mse_after_centered": g("centered_resid_mse_after_active"),
                    "true_raw_corr_mean": g("true_raw_correction_mean_active"), "true_centered_corr_mean": g("true_centered_correction_mean_active")}
        g = lambda k: res_split.get(k)  # noqa: E731
        return {"raw_corr_mean": g("correction_mean_active"), "raw_corr_rms": g("correction_rms_active"),
                "raw_corr_std": g("correction_std_active"), "centered_corr_mean": None, "centered_corr_rms": None,
                "centered_corr_std": None, "max_abs_sample_mean_raw": None, "max_abs_sample_mean_centered": None,
                "resid_mean_after_raw": g("resid_mean_after_correction_active"),
                "resid_mse_after_raw": g("resid_mse_after_correction_active"),
                "resid_mean_after_centered": None, "resid_mse_after_centered": None,
                "true_raw_corr_mean": g("true_correction_mean_active"), "true_centered_corr_mean": None}

    comp_rows, epoch_rows = [], []
    order = [f"{r}_f{s}" for s in STARTS for r in ("rpetAE", "rpetAEzm")]
    for cfg in order:
        L = loaded.get(cfg)
        if L is None:
            continue
        sp, res, run, zm = L["spec"], L["res"], L["run"], L["spec"]["zm"]
        fin = res["final_checkpoint_diagnostics_computed"]
        f_est = res["parameter_estimation"]["f_value"]
        fstar = (run.get("f_reference_discrete_true_fields") or {}).get("val", {})
        for split in SPLITS:
            s = fin[split]
            row = {"run": cfg, "role": sp["role"], "f_init": sp["f_init"], "split": split, "zero_mean_applied": zm,
                   "f_estimate": f_est, "f_abs_error_vs_nominal_1": abs(f_est - 1.0), "f_pct_error_vs_nominal_1": 100 * abs(f_est - 1.0),
                   "f_star_discrete_true_val_all_cells": fstar.get("f_star_all_cells"),
                   "f_abs_error_vs_f_star_val": (abs(f_est - fstar["f_star_all_cells"]) if fstar.get("f_star_all_cells") else None),
                   "f_pct_error_vs_f_star_val": (100 * abs(f_est - fstar["f_star_all_cells"]) / fstar["f_star_all_cells"] if fstar.get("f_star_all_cells") else None),
                   "pressure_rel_l2": s["pressure_rel_l2"], "pressure_unobserved_rel_l2": s["pressure_unobserved_rel_l2"],
                   "pressure_rmse_total": s["pressure_rmse_total"],
                   "field_implied_f_active": s["field_implied_f_active"], "field_implied_f_all": s["field_implied_f_all"],
                   "true_pressure_implied_f_active": s["true_mean_Lu_active"], "true_pressure_implied_f_all": s["true_mean_Lu_all"],
                   "resid_mean_before_active": s["resid_mean_before_active"], "resid_mse_before_active": s["resid_mse_at_f_active"],
                   **corr_cols(s, zm)}
            comp_rows.append(row)
        for r in L["diag"]:
            if r["split"] != "val":
                continue
            e = {"run": cfg, "role": sp["role"], "f_init": sp["f_init"], "epoch": r["epoch"], "update": r["update"],
                 "f": r.get("f_used"), "pressure_rel_l2": r["pressure_rel_l2"], "pressure_unobserved_rel_l2": r["pressure_unobserved_rel_l2"],
                 "field_implied_f_active": r["field_implied_f_active"], "true_pressure_implied_f_active": r["true_mean_Lu_active"],
                 "resid_mean_before_active": r["resid_mean_before_active"], "resid_mse_before_active": r["resid_mse_at_f_active"]}
            if zm:
                for k in ("raw_correction_mean_active", "raw_correction_rms_active", "raw_correction_std_active",
                          "centered_correction_mean_active", "centered_correction_rms_active", "centered_correction_std_active",
                          "raw_max_abs_sample_mean_active", "centered_max_abs_sample_mean_active", "raw_resid_mean_after_active",
                          "raw_resid_mse_after_active", "centered_resid_mean_after_active", "centered_resid_mse_after_active"):
                    e[k] = r.get(k)
            else:
                e.update({"raw_correction_mean_active": r["correction_mean_active"], "raw_correction_rms_active": r["correction_rms_active"],
                          "raw_correction_std_active": r["correction_std_active"], "raw_resid_mean_after_active": r["resid_mean_after_correction_active"],
                          "raw_resid_mse_after_active": r["resid_mse_after_correction_active"]})
            gr = [g for g in L["grad"] if g["epoch"] == r["epoch"]]
            if gr:
                for k in ("grad_norm_data_weighted", "grad_norm_pde_as_trained_weighted", "cosine_data_bc_vs_pde_as_trained",
                          "attention_grad_norm_total", "equation_grad_norm_total"):
                    e[k] = gr[0][k]
            epoch_rows.append(e)

    sens_rows = []
    for method, k0 in (("rpetAE (Step 2 control, unconstrained)", "rpetAE"), ("rpetAEzm (Step 3, zero-mean)", "rpetAEzm")):
        a_, b_ = [r for r in comp_rows if r["run"] == f"{k0}_f0.936" and r["split"] == "val"], [r for r in comp_rows if r["run"] == f"{k0}_f2.0" and r["split"] == "val"]
        if not a_ or not b_:
            continue
        a_, b_ = a_[0], b_[0]
        row = {"method": method, "split": "val", "definition": "value(f_init 2.0) minus value(f_init 0.936), final frozen checkpoint"}
        for k in ("f_estimate", "pressure_rel_l2", "pressure_unobserved_rel_l2", "field_implied_f_active", "field_implied_f_all",
                  "resid_mean_before_active", "resid_mse_before_active", "raw_corr_mean", "raw_corr_rms", "raw_corr_std",
                  "centered_corr_rms", "resid_mean_after_raw", "resid_mse_after_raw", "resid_mean_after_centered", "resid_mse_after_centered"):
            x, y = fnum(a_.get(k)), fnum(b_.get(k))
            row[k + "_diff"] = (y - x) if (x is not None and y is not None) else None
            row[k + "_abs_diff"] = abs(y - x) if (x is not None and y is not None) else None
        sens_rows.append(row)

    def to_csv(rows):
        buf = io.StringIO()
        cols: list[str] = []
        for r in rows:
            cols += [k for k in r if k not in cols]
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue().encode("utf-8")

    if comp_rows:
        files[f"{name}/step3_raw_comparison.csv"] = to_csv(comp_rows)
        files[f"{name}/step3_epoch_history.csv"] = to_csv(epoch_rows)
    if sens_rows:
        files[f"{name}/step3_initialization_sensitivity.csv"] = to_csv(sens_rows)

    tl = ["### Step 3 raw comparison (frozen final checkpoints; val unless stated; blank/n/a = does not exist for that run; no ranking)",
          "| run | split | f | |f-1| (%) | f* val | val rel L2 | unobs rel L2 | field-implied f | true-p-implied f | resid mean before | raw corr mean | raw corr RMS | raw corr std | centered corr mean | centered corr RMS | max abs sample mean (raw) | max abs sample mean (centered) | resid mean after (raw) | resid mean after (centered) | resid MSE before | resid MSE after (raw) | resid MSE after (centered) |",
          "|" + "---|" * 22]
    for r in comp_rows:
        tl.append("| " + " | ".join([r["run"], r["split"], fmt(r["f_estimate"]), fmt(r["f_pct_error_vs_nominal_1"], 4),
                                     fmt(r["f_star_discrete_true_val_all_cells"]), fmt(r["pressure_rel_l2"]), fmt(r["pressure_unobserved_rel_l2"]),
                                     fmt(r["field_implied_f_active"]), fmt(r["true_pressure_implied_f_active"]), fmt(r["resid_mean_before_active"]),
                                     fmt(r["raw_corr_mean"]), fmt(r["raw_corr_rms"]), fmt(r["raw_corr_std"]), fmt(r["centered_corr_mean"]),
                                     fmt(r["centered_corr_rms"]), fmt(r["max_abs_sample_mean_raw"]), fmt(r["max_abs_sample_mean_centered"]),
                                     fmt(r["resid_mean_after_raw"]), fmt(r["resid_mean_after_centered"]), fmt(r["resid_mse_before_active"]),
                                     fmt(r["resid_mse_after_raw"]), fmt(r["resid_mse_after_centered"])]) + " |")
    tables = ["\n".join(tl)]
    if sens_rows:
        tl2 = ["### Initialization sensitivity (value at f_init 2.0 minus value at f_init 0.936; val; raw differences)",
               "| method | f | val rel L2 | field-implied f | raw corr RMS | resid mean after (raw) |", "|---|---|---|---|---|---|"]
        for r in sens_rows:
            tl2.append("| " + " | ".join([r["method"], fmt(r["f_estimate_diff"]), fmt(r["pressure_rel_l2_diff"]), fmt(r["field_implied_f_active_diff"]),
                                         fmt(r["raw_corr_rms_diff"]), fmt(r["resid_mean_after_raw_diff"])]) + " |")
        tables.append("\n".join(tl2))

    # ---- launcher outputs, code, environment --------------------------------------------------------
    ld = root / "step_3" / "_launch"
    for p in sorted(ld.glob("*")) if ld.exists() else []:
        add(f"launch/step_3/{p.name}", p)
    nj = Path(a.nojump_dir)
    for sub in ("rpet_f0.936_s0", "rpet_f2.0_s0"):
        for f in ("run.json", "result.json"):
            add(f"reference_nojump/{sub}/{f}", nj / sub / f)
    for f in CODE_FILES:
        add(f"code_snapshot/{f}", HERE / f)
    code_hashes = {f: sha256_file(HERE / f) for f in CODE_FILES if (HERE / f).exists()}
    git = {"commit": sh(["git", "rev-parse", "HEAD"], ROOT), "branch": sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], ROOT),
           "remote": sh(["git", "remote", "-v"], ROOT), "status": sh(["git", "status", "--porcelain"], ROOT).splitlines()}
    env = {"host": platform.node(), "python": sys.version, "platform": platform.platform(),
           "nvidia_smi": sh(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv"])}
    table_md = "\n\n".join(tables) if comp_rows else "no completed run found"
    files[f"{name}/results_table.md"] = table_md.encode("utf-8")
    n_fail = sum(1 for _, ok, _ in checks if not ok)
    val_txt = "\n".join(f"{'PASS' if ok else 'FAIL'}  {lab}" + (f"  [{det}]" if det else "") for lab, ok, det in checks)
    val_txt += f"\n\n{len(checks) - n_fail}/{len(checks)} checks passed; {len(warnings)} warnings\n" + "\n".join(warnings)
    files[f"{name}/validation.txt"] = val_txt.encode("utf-8")
    manifest = {"archive": name, "step": "3", "created_utc": stamp, "git": git, "environment": env,
                "expected_runs": [f"step_{s['step']}/rpet/{s['config']}/seed_0" for s in plan()],
                "checks_failed": n_fail, "warnings": warnings, "code_sha256": code_hashes,
                "excluded": "weights (*.pt), datasets, anything that looks like a secret",
                "files": {k: {"bytes": len(v), "sha256": sha256_bytes(v)} for k, v in sorted(files.items())}}
    files[f"{name}/manifest.json"] = json.dumps(manifest, indent=1).encode("utf-8")
    archive = out_dir / f"{name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for arc, data in sorted(files.items()):
            ti = tarfile.TarInfo(arc)
            ti.size = len(data)
            ti.mtime = time.time()
            tf.addfile(ti, io.BytesIO(data))
    print("=" * 78)
    print(val_txt)
    print("=" * 78)
    print(table_md)
    print("=" * 78)
    print(f"ARCHIVE: {archive}  ({archive.stat().st_size / 1024:.0f} KiB)")
    print(f"checks failed: {n_fail}")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()

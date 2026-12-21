#!/usr/bin/env python3
"""Collect PE-RPET plan Step 2 (separate the two R-PET corrections) into a small archive for review.

Usage (from code/darcy_pe on the GPU host, standard library only):
  python collect_pe_plan_step2.py
Writes runs_new/pe_plan/_collected/pe_plan_step_2_<host>_<UTC time>.tar.gz (no weights, no data, no secrets) and
prints the validation list and copyable tables. Only .json .csv .txt .log .md .sh .py are archived.

Validation covers completeness, configuration, numerical validity, module activity and matching only. It does not
interpret results, rank variants or choose anything. Missing values are reported as missing; 'n/a' means the
quantity does not exist for that variant (a module is absent) and is never a zero.
Computed cross-run checks are labeled "computed".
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
CODE_FILES = ["darcy_pe.py", "darcy_pe_v2.py", "darcy_pe_v3.py", "pe_plan_common.py", "pe_plan_step2.py",
              "pe_plan_preflight.py", "run_pe_plan_step2.sh", "collect_pe_plan_step2.py", "test_pe_plan_step2.py"]
VARIANTS = [  # plan order: attention only first
    ("rpet", "rpetA", True, False, "R-PET-A: attention correction only"),
    ("pet", "pet", False, False, "PET: neither correction"),
    ("rpet", "rpetE", False, True, "R-PET-E: equation correction only"),
    ("rpet", "rpetAE", True, True, "full R-PET: both corrections"),
]
STARTS = (0.936, 2.0)
PET_BACKBONE_PARAMS, ATT_PARAMS, EQ_PARAMS = 1355137, 4480, 4545


def plan():
    return [{"method": m, "variant": v, "att": a, "eq": e, "role": r, "f_init": s, "config": f"{v}_f{s}", "seed": 0}
            for s in STARTS for (m, v, a, e, r) in VARIANTS]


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "runs_new" / "pe_plan"))
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--nojump_dir", default=str(ROOT / "runs_new" / "darcy_pe" / "nojump"))
    ap.add_argument("--expect_epochs", type=int, default=60, help="smoke tests only")
    ap.add_argument("--expect_updates", type=int, default=6180, help="smoke tests only")
    ap.add_argument("--smoke", action="store_true", help="smoke tests only: relax checks that need the full-size model/data")
    a = ap.parse_args()
    eval_epochs = {e for e in (0, 1, 3, 6) if e <= a.expect_epochs} | {a.expect_epochs}
    root = Path(a.root)
    out_dir = Path(a.out_dir) if a.out_dir else root / "_collected"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = f"pe_plan_step_2_{platform.node()}_{stamp}"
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

    summary_rows, tables, loaded = [], [], {}
    for spec in plan():
        method, config, seed = spec["method"], spec["config"], spec["seed"]
        rid = f"step_2/{method}/{config}/seed_{seed}"
        rdir = root / "step_2" / method / config / f"seed_{seed}"
        tag = f"[{config}]"
        present = rdir.exists()
        check(f"{tag} run directory exists", present, str(rdir))
        if not present:
            continue
        for f in RUN_FILES:
            check(f"{tag} file present: {f}", add(f"runs/{rid}/{f}", rdir / f))
        stp = json.loads((rdir / "status.json").read_text(encoding="utf-8")) if (rdir / "status.json").exists() else {}
        check(f"{tag} status complete", stp.get("state") == "complete", f"state={stp.get('state')}")
        if not all((rdir / f).exists() for f in RUN_FILES):
            continue    # the missing files are already reported as failed checks above; nothing is invented
        res = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
        run = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        for f in RUN_FILES:
            p = rdir / f
            if p.exists():
                txt = p.read_text(encoding="utf-8", errors="replace")
                n = nonfinite_in_json(txt) if p.suffix == ".json" else (nonfinite_in_csv(txt) if p.suffix == ".csv" else 0)
                check(f"{tag} no NaN/inf in {f}", n == 0, f"{n} found" if n else "")
        args = run["args"]
        full = a.expect_epochs == 60
        want = {"method": method, "w_pde": 0.01, "freeze_f": False, "freeze_network": False, "alternate": False,
                "exclude_jump_cells": True, "f_init": spec["f_init"], "seed": seed, "lr": 5e-5, "lr_f": 0.005,
                "epochs": a.expect_epochs, "plan_step": "2", "w_bc": 1.0, "w_data": 1.0, "batch_size": 4,
                "grad_accum": 2, "beta_residual_attn": 0.1, "w_delta_reg": 1e-4,
                "no_attention_correction": (method == "rpet" and not spec["att"]),
                "no_equation_correction": (method == "rpet" and not spec["eq"]),
                "pde_batch_size": 2 if full else args.get("pde_batch_size"),
                "n_obs": 1000 if full else args.get("n_obs"), "sensor_seed": 123 if full else args.get("sensor_seed")}
        for k, v in want.items():
            check(f"{tag} config {k} == {v}", args.get(k) == v or (isinstance(v, float) and abs(float(args.get(k)) - v) < 1e-6),
                  f"got {args.get(k)}")
        cmp_ref = run.get("comparison_with_reference_run_json")
        check(f"{tag} reference run.json compared", cmp_ref is not None)
        if cmp_ref:
            warnings.append(f"{tag} differences from the saved nojump {method} run.json (recorded; allowed set): "
                            f"{sorted(cmp_ref['differences'])}")
        note = run.get("reference_checkpoint_note") or {}
        if note and not note.get("same_checkpoint_as_reference", True):
            warnings.append(f"{tag} NOT the same pretrained checkpoint as the saved nojump {method} reference run: "
                            f"reference {note.get('reference_run_init_checkpoint')} vs this run {note.get('this_run_init_checkpoint')}")
        check(f"{tag} updates == {a.expect_updates}", res.get("updates") == a.expect_updates, f"got {res.get('updates')}")
        check(f"{tag} evaluation epochs include {sorted(eval_epochs)}", eval_epochs <= set(res.get("evaluation_epochs", [])))
        pe = res.get("parameter_estimation", {})
        check(f"{tag} f trainable and recorded as an estimate", pe.get("available") is True)

        # ---- modules: active / disabled, counts ------------------------------------------------------
        mods = run.get("modules", {})
        check(f"{tag} attention correction present == {spec['att']}",
              mods.get("attention_correction_present") is spec["att"] and mods.get("attention_correction_expected") is spec["att"])
        check(f"{tag} equation correction present == {spec['eq']}",
              mods.get("equation_correction_present") is spec["eq"] and mods.get("equation_correction_expected") is spec["eq"])
        if full:
            check(f"{tag} backbone parameters == {PET_BACKBONE_PARAMS} (= plain PET)", mods.get("params_backbone") == PET_BACKBONE_PARAMS,
                  f"got {mods.get('params_backbone')}")
            check(f"{tag} attention parameters == {ATT_PARAMS if spec['att'] else 0}",
                  mods.get("params_attention") == (ATT_PARAMS if spec["att"] else 0), f"got {mods.get('params_attention')}")
            check(f"{tag} equation parameters == {EQ_PARAMS if spec['eq'] else 0}",
                  mods.get("params_equation") == (EQ_PARAMS if spec["eq"] else 0), f"got {mods.get('params_equation')}")
        check(f"{tag} all parameters trainable (backbone, attention, equation)",
              mods.get("trainable_backbone") == mods.get("params_backbone") and mods.get("trainable_attention") == mods.get("params_attention")
              and mods.get("trainable_equation") == mods.get("params_equation"))
        check(f"{tag} disabled correction owns no state-dict keys",
              (spec["att"] or mods.get("state_dict_keys_attention") == 0) and (spec["eq"] or mods.get("state_dict_keys_equation") == 0))
        mv = res.get("modules_verification", {})
        check(f"{tag} final state dict keys match the active modules",
              mv.get("final_state_dict_has_attention_keys") is spec["att"] and mv.get("final_state_dict_has_equation_keys") is spec["eq"])
        miss = run.get("missing_keys_filled_by_fresh_init", [])
        check(f"{tag} keys missing from the PET checkpoint are exactly the active correction modules",
              all(k.startswith(("attention_correction.", "equation_correction.")) for k in miss)
              and (len(miss) > 0) == (spec["att"] or spec["eq"]), f"{len(miss)} keys")
        bt = run.get("backbone_tensors_equal_checkpoint", {})
        check(f"{tag} all checkpoint tensors loaded bit-identically", bt.get("checked") and bt.get("checked") == bt.get("equal"),
              json.dumps(bt))
        eq0 = run.get("init_equivalence_with_plain_pet", {})
        check(f"{tag} initial predictions equal plain PET with the same backbone (max abs diff <= tolerance)",
              eq0.get("max_abs_diff_vs_plain_pet_normalized", 1) <= eq0.get("tolerance_used_for_stop", 0), json.dumps(
                  {k: eq0.get(k) for k in ("max_abs_diff_vs_plain_pet_normalized", "bitwise_equal")}))
        if spec["att"]:
            check(f"{tag} attention correction is active: parameters changed during training", mv.get("attention_params_changed") is True)
            ae = mv.get("attention_effect_final") or {}
            check(f"{tag} attention correction is active: removing it changes final predictions",
                  (ae.get("relative_l2_change") or 0) > 0, json.dumps(ae))
            check(f"{tag} attention correction had zero effect at initialisation",
                  (mv.get("attention_effect_at_init") or {}).get("max_abs_change_normalized") == 0.0)
        if spec["eq"]:
            check(f"{tag} equation correction is active: last-layer parameters changed during training",
                  mv.get("equation_params_changed") is True)
        check(f"{tag} reloaded checkpoint equals training weights", res.get("final_checkpoint_equals_memory_weights") is True)
        check(f"{tag} checkpoint sha256 recorded", bool(run.get("init_checkpoint_sha256")))
        check(f"{tag} data sha256 recorded", bool(run.get("data_sha256")))
        dirty = run.get("git", {}).get("dirty_files", [])
        if dirty:
            warnings.append(f"{tag} git working tree was not clean when the run started: {dirty}")

        # ---- diagnostics tables -----------------------------------------------------------------------
        gr = read_csv(rdir / "grad_diag.csv")
        gmap = {r["epoch"]: r for r in gr}
        d = read_csv(rdir / "diagnostics.csv")
        val = {r["epoch"]: r for r in d if r["split"] == "val"}
        trn = {r["epoch"]: r for r in d if r["split"] == "train_subset"}
        fh = read_csv(rdir / "f_history.csv")
        check(f"{tag} f history has {a.expect_updates} updates logged (every 10 + last)",
              int(fh[-1]["update"]) == a.expect_updates, f"last update {fh[-1]['update']}")
        check(f"{tag} weighted physics gradient (as trained) non-zero at every evaluation",
              all(float(r["grad_norm_pde_as_trained_weighted"]) > 0 for r in gr))
        check(f"{tag} data / boundary / physics gradient norms finite and recorded at every evaluation",
              all(r[k] != "" for r in gr for k in ("grad_norm_data_raw", "grad_norm_bc_raw", "grad_norm_pde_uncorrected_raw",
                                                    "grad_norm_pde_as_trained_raw", "cosine_data_bc_vs_pde_as_trained")))
        if spec["att"]:
            check(f"{tag} gradient reaches the attention correction at every evaluation",
                  all(r["attention_grad_norm_total"] != "" and float(r["attention_grad_norm_total"]) > 0 for r in gr))
        else:
            check(f"{tag} no attention gradient reported (module absent)", all(r["attention_grad_norm_total"] == "" for r in gr))
        if spec["eq"]:
            check(f"{tag} gradient reaches the equation correction at every evaluation",
                  all(r["equation_grad_norm_total"] != "" and float(r["equation_grad_norm_total"]) > 0 for r in gr))
            e0 = val["0"]
            check(f"{tag} equation correction is exactly zero at epoch 0 (zero-initialised)",
                  fnum(e0["correction_rms_active"]) == 0.0 and fnum(e0["correction_mean_active"]) == 0.0)
            check(f"{tag} equation correction statistics recorded at every evaluation (val and train subset)",
                  all(r["correction_rms_active"] != "" for r in d))
        else:
            check(f"{tag} no equation-correction statistics reported (module absent, n/a not zero)",
                  all(r["correction_rms_active"] == "" for r in d))
        loaded[config] = {"spec": spec, "run": run, "res": res, "dir": rdir}

        fin = res["final_checkpoint_diagnostics_computed"]
        sm = res["step2_summary_final_checkpoint_computed"]
        row = {"method": method, "variant": spec["variant"], "config": config, "role": spec["role"], "f_init": spec["f_init"],
               "seed": seed, "status": stp.get("state"), "updates": res.get("updates"),
               "attention_correction": spec["att"], "equation_correction": spec["eq"],
               "params_backbone": mods.get("params_backbone"), "params_attention": mods.get("params_attention"),
               "params_equation": mods.get("params_equation"),
               "f_fitted_final": pe.get("f_value"), "f_abs_diff_vs_nominal_1": pe.get("abs_diff_vs_nominal_f1"),
               "f_pct_diff_vs_nominal_1": pe.get("pct_diff_vs_nominal_f1"),
               "weight_shift_rel_vs_pretrained_computed": res.get("network_relative_weight_shift_vs_pretrained_computed"),
               "train_seconds_incl_evals": res.get("train_seconds_including_evals"), "eval_seconds": res.get("eval_seconds"),
               "peak_gpu_memory_gb": res.get("peak_memory_gb"), "git_commit": run.get("git", {}).get("commit"),
               "init_checkpoint_sha256": run.get("init_checkpoint_sha256"), "data_sha256": run.get("data_sha256")}
        for split in ("val", "test", "train_subset", "train_full"):
            for k in ("pressure_rel_l2", "pressure_unobserved_rel_l2", "pressure_rmse_interface", "pressure_rmse_away",
                      "field_implied_f_active", "field_implied_f_all", "resid_mean_before_active", "resid_mse_at_f_active",
                      "resid_mse_at_f_all", "correction_mean_active", "correction_rms_active", "correction_std_active",
                      "correction_mean_all", "correction_rms_all", "resid_mean_after_correction_active",
                      "resid_mse_after_correction_active", "resid_mse_after_correction_all", "true_mean_Lu_active",
                      "true_mean_Lu_all", "true_resid_mse_at_f_active", "true_correction_mean_active",
                      "true_resid_mse_after_correction_active"):
                row[f"final_{split}_{k}"] = fin[split].get(k)
        for ep in ("0", str(a.expect_epochs)):
            for k in ("grad_norm_data_weighted", "grad_norm_bc_weighted", "grad_norm_pde_uncorrected_weighted",
                      "grad_norm_pde_as_trained_weighted", "cosine_data_bc_vs_pde_uncorrected", "cosine_data_bc_vs_pde_as_trained",
                      "cosine_pde_uncorrected_vs_as_trained", "attention_grad_norm_total", "equation_grad_norm_total"):
                row[f"epoch{ep}_{k}"] = gmap.get(ep, {}).get(k)
        summary_rows.append(row)

        hdr = ["epoch", "f", "val rel L2", "train-sub rel L2", "field-implied f (active)", "resid mean before (active)",
               "corr mean (active)", "corr RMS (active)", "corr std (active)", "resid mean after (active)",
               "resid MSE before (active)", "resid MSE after (active)", "|g_data|w", "|g_bc|w", "|g_pde uncorr|w",
               "|g_pde trained|w", "cos(data+bc, pde trained)", "|g_attn|", "|g_eq|"]
        lines = [f"### {config}  ({spec['role']}; f_init {spec['f_init']}; physical pressure units; n/a = module absent)",
                 "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for ep in sorted(val, key=int):
            v, t, g = val[ep], trn.get(ep, {}), gmap.get(ep, {})
            lines.append("| " + " | ".join([ep, fmt(v["f_used"]), fmt(v["pressure_rel_l2"]), fmt(t.get("pressure_rel_l2")),
                                             fmt(v["field_implied_f_active"]), fmt(v["resid_mean_before_active"]),
                                             fmt(v["correction_mean_active"]), fmt(v["correction_rms_active"]),
                                             fmt(v["correction_std_active"]), fmt(v["resid_mean_after_correction_active"]),
                                             fmt(v["resid_mse_at_f_active"]), fmt(v["resid_mse_after_correction_active"]),
                                             fmt(g.get("grad_norm_data_weighted")), fmt(g.get("grad_norm_bc_weighted")),
                                             fmt(g.get("grad_norm_pde_uncorrected_weighted")),
                                             fmt(g.get("grad_norm_pde_as_trained_weighted")),
                                             fmt(g.get("cosine_data_bc_vs_pde_as_trained")),
                                             fmt(g.get("attention_grad_norm_total")), fmt(g.get("equation_grad_norm_total"))]) + " |")
        lines += ["", f"Final (reloaded final.pt): val rel L2 {fmt(fin['val']['pressure_rel_l2'])}, test {fmt(fin['test']['pressure_rel_l2'])}, "
                      f"train-subset {fmt(fin['train_subset']['pressure_rel_l2'])}, train-full {fmt(fin['train_full']['pressure_rel_l2'])}; "
                      f"fitted f {fmt(pe.get('f_value'))}."]
        tables.append("\n".join(lines))

    # ---- cross-run checks (computed, labeled) -------------------------------------------------------
    if len(loaded) > 1:
        def e0(cfg, sp):
            return [r for r in read_csv(loaded[cfg]["dir"] / "diagnostics.csv") if r["epoch"] == "0" and r["split"] == sp][0]["pressure_rel_l2"]
        for sp in ("val", "train_subset"):
            vals = {c: e0(c, sp) for c in loaded}
            check(f"[cross-run, computed] epoch-0 {sp} pressure rel L2 identical in all runs (same starting weights)",
                  len(set(vals.values())) == 1, json.dumps(vals))
        for key, label in (("init_checkpoint_sha256", "pretrained checkpoint sha256"), ("data_sha256", "data sha256"),
                           ("obs_idx_sha256", "sensor index sha256"), ("backbone_sha256_at_init", "backbone tensors hash at initialisation")):
            vals = {c: v["run"].get(key) for c, v in loaded.items()}
            check(f"[cross-run] same {label} in all runs", len(set(vals.values())) == 1 and None not in vals.values(),
                  json.dumps(vals) if len(set(vals.values())) != 1 else str(next(iter(vals.values()))))
        ps = {c: v["run"]["init_equivalence_with_plain_pet"]["prediction_sha256"] for c, v in loaded.items()}
        check("[cross-run, computed] initial predictions identical in all runs (hash of val[0:2] full-field predictions)",
              len(set(ps.values())) == 1, json.dumps(ps) if len(set(ps.values())) != 1 else next(iter(ps.values())))
        for part, who in (("attention", "att"), ("equation", "eq")):
            fps = {c: v["run"]["correction_init_fingerprints_sha256"].get(part) for c, v in loaded.items() if v["spec"][who]}
            if fps:
                check(f"[cross-run] {part} correction starts from the same parameters in every variant that has it",
                      len(set(fps.values())) == 1, json.dumps(fps) if len(set(fps.values())) != 1 else "")
        s1a = root / "step_1A" / "pet" / "restart_control_wpde0" / "seed_0" / "run.json"
        if s1a.exists():
            sha1a = json.loads(s1a.read_text(encoding="utf-8")).get("init_checkpoint_sha256")
            shas = {v["run"].get("init_checkpoint_sha256") for v in loaded.values()}
            check("[cross-run] checkpoint sha256 equals the one used in Steps 1A/1B", shas == {sha1a}, f"{sha1a}")
        else:
            warnings.append("Step 1A run.json not found under --root: checkpoint equality with Step 1A was not checked")
        for s in STARTS:
            cfgs = [c for c, v in loaded.items() if v["spec"]["f_init"] == s]
            a_ = [loaded[c]["run"]["args"] for c in cfgs]
            same = all(all(x[k] == a_[0][k] for k in ("lr", "lr_f", "epochs", "w_pde", "w_bc", "w_data", "batch_size", "grad_accum",
                                                       "pde_batch_size", "seed", "exclude_jump_cells", "f_init", "weight_decay",
                                                       "warmup_frac", "min_lr_ratio", "grad_clip", "dropout")) for x in a_)
            check(f"[cross-run, computed] f_init {s}: all variants use identical training settings", same)

    # ---- combined raw tables, fixed plan order (no ranking) -----------------------------------------
    if summary_rows:
        head = ["variant", "f_init", "f fitted", "field-implied f (active)", "field-implied f (all)", "mean correction (active)",
                "mean corrected residual (active)", "mean residual before (active)", "resid MSE before (active)",
                "resid MSE after (active)", "val rel L2", "test rel L2", "train-full rel L2", "true-pressure mean L_h(u) (all)"]
        tl = ["### Step 2 final values (frozen final checkpoint, val split unless stated; raw computed/saved values; "
              "plan order, no ranking; n/a = module absent)", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in summary_rows:
            tl.append("| " + " | ".join([r["variant"], f"{r['f_init']:g}", fmt(r["f_fitted_final"]),
                                         fmt(r["final_val_field_implied_f_active"]), fmt(r["final_val_field_implied_f_all"]),
                                         fmt(r["final_val_correction_mean_active"]), fmt(r["final_val_resid_mean_after_correction_active"]),
                                         fmt(r["final_val_resid_mean_before_active"]), fmt(r["final_val_resid_mse_at_f_active"]),
                                         fmt(r["final_val_resid_mse_after_correction_active"]), fmt(r["final_val_pressure_rel_l2"]),
                                         fmt(r["final_test_pressure_rel_l2"]), fmt(r["final_train_full_pressure_rel_l2"]),
                                         fmt(r["final_val_true_mean_Lu_all"])]) + " |")
        tables.insert(0, "\n".join(tl))

    # ---- launcher outputs, code, environment --------------------------------------------------------
    ld = root / "step_2" / "_launch"
    for p in sorted(ld.glob("*")) if ld.exists() else []:
        add(f"launch/step_2/{p.name}", p)
    nj = Path(a.nojump_dir)
    for sub in ("pet_f0.936_s0", "pet_f2.0_s0", "rpet_f0.936_s0", "rpet_f2.0_s0"):
        for f in ("run.json", "result.json"):
            add(f"reference_nojump/{sub}/{f}", nj / sub / f)
    for f in CODE_FILES:
        add(f"code_snapshot/{f}", HERE / f)
    code_hashes = {f: sha256_file(HERE / f) for f in CODE_FILES if (HERE / f).exists()}
    git = {"commit": sh(["git", "rev-parse", "HEAD"], ROOT), "branch": sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], ROOT),
           "remote": sh(["git", "remote", "-v"], ROOT), "status": sh(["git", "status", "--porcelain"], ROOT).splitlines()}
    env = {"host": platform.node(), "python": sys.version, "platform": platform.platform(),
           "nvidia_smi": sh(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv"])}
    for v in loaded.values():
        env.setdefault("per_run_environment", {})[v["spec"]["config"]] = v["run"].get("environment")

    if summary_rows:
        buf = io.StringIO()
        cols: list[str] = []
        for r in summary_rows:
            cols += [k for k in r if k not in cols]
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        w.writerows(summary_rows)
        files[f"{name}/runs_summary.csv"] = buf.getvalue().encode("utf-8")
    table_md = "\n\n".join(tables) if tables else "no completed run found"
    files[f"{name}/results_table.md"] = table_md.encode("utf-8")
    n_fail = sum(1 for _, ok, _ in checks if not ok)
    val_txt = "\n".join(f"{'PASS' if ok else 'FAIL'}  {lab}" + (f"  [{det}]" if det else "") for lab, ok, det in checks)
    val_txt += f"\n\n{len(checks) - n_fail}/{len(checks)} checks passed; {len(warnings)} warnings\n" + "\n".join(warnings)
    files[f"{name}/validation.txt"] = val_txt.encode("utf-8")
    manifest = {"archive": name, "step": "2", "created_utc": stamp, "git": git, "environment": env,
                "expected_runs": [f"step_2/{s['method']}/{s['config']}/seed_{s['seed']}" for s in plan()],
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

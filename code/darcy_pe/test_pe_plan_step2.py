#!/usr/bin/env python3
"""Checks for Step 2 code (CPU, tiny model). Writes only under --work_dir.

  1  equation-correction statistics against closed-form cases (constant delta)
  2  gradient diagnostics: linear-combination consistency, cosines, module-specific gradients, PET / A-only / E-only
  3  v3 runs all four variants for both starts (tiny): modules active / disabled, parameter counts, matched backbone,
     initial prediction equivalence with plain PET, matched correction initialisation, identical epoch-0 numbers
  4  attention / equation corrections are active (parameters move, effect on predictions, gradients flow)
  5  --plan_step 2 guard rails reject wrong settings for the right reason; refuses to overwrite
  6  collect_pe_plan_step2.py on the synthetic layout: no failed checks; a deleted file is detected
Usage: python test_pe_plan_step2.py --data_path darcy_clean.npz --work_dir <scratch dir>
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import pe_plan_step2 as p2  # noqa: E402
from data_utils import SparseDarcyDataset, compute_train_u_scale  # noqa: E402
from test_pe_plan_step1a import TINY, make_ckpt, ok, rows, run  # noqa: E402

def strip(toks, *keys):
    """remove flags (and their value, except valueless flags) from a token list"""
    valueless = {"--exclude_jump_cells", "--freeze_f"}
    out, i = [], 0
    while i < len(toks):
        if toks[i] in keys:
            i += 1 if toks[i] in valueless else 2
            continue
        out.append(toks[i]); i += 1
    return out


VARS = [("rpet", "rpetA", ["--no_equation_correction"]), ("pet", "pet", []),
        ("rpet", "rpetE", ["--no_attention_correction"]), ("rpet", "rpetAE", [])]


def build_args(data_path, method, extra):
    p = dp.make_parser()
    return p.parse_args(["--method", method, "--data_path", data_path, "--output_dir", "x", "--exclude_jump_cells"]
                        + TINY + extra)


def test_units(data_path):
    n = 41
    u_scale = compute_train_u_scale(data_path, n)
    ds = SparseDarcyDataset(data_path, "val", n, 16, 123, u_scale)
    args = build_args(data_path, "rpet", [])
    torch.manual_seed(0)
    model = dp.build_model(args)
    coords = torch.from_numpy(ds.coords)
    obs = torch.from_numpy(ds.obs_idx)
    idx = [0, 1, 2]
    f = 0.9
    c = 0.37
    eq = model.equation_correction
    torch.nn.init.zeros_(eq.net[-1].weight)
    torch.nn.init.constant_(eq.net[-1].bias, c)          # delta == c everywhere
    base = pc.evaluate_set(args, model, f, ds, idx, coords, obs, u_scale, torch.device("cpu"), 2)
    st = p2.correction_stats(args, model, f, ds, idx, coords, u_scale, torch.device("cpu"), 2)
    ok("constant delta: mean == c (active and all)", abs(st["correction_mean_active"] - c) < 1e-6 and abs(st["correction_mean_all"] - c) < 1e-6,
       f"{st['correction_mean_active']}")
    ok("constant delta: RMS == |c|, std == 0", abs(st["correction_rms_active"] - c) < 1e-6 and st["correction_std_active"] < 1e-6)
    r_mean = base["mean_Lu_active"] - f
    ok("residual mean after == mean before + c", abs(st["resid_mean_after_correction_active"] - (r_mean + c)) < 1e-4,
       f"{st['resid_mean_after_correction_active']} vs {r_mean + c}")
    expect = base["resid_mse_at_f_active"] + 2 * c * r_mean + c * c
    ok("residual MSE after == MSE before + 2 c mean(r) + c^2 (independent route)",
       abs(st["resid_mse_after_correction_active"] - expect) < 1e-4 * max(1.0, abs(expect)), f"{st['resid_mse_after_correction_active']} vs {expect}")
    ok("true-pressure counterparts present and constant delta also c", abs(st["true_correction_mean_active"] - c) < 1e-6)
    full = p2.evaluate_set2(args, model, f, ds, idx, coords, obs, u_scale, torch.device("cpu"), 2)
    ok("field-implied f equals mean L_h(u_hat) on active / all cells",
       full["field_implied_f_active"] == base["mean_Lu_active"] and full["field_implied_f_all"] == base["mean_Lu_all"])
    ok("resid mean before == field-implied f - f", abs(full["resid_mean_before_active"] - (base["mean_Lu_active"] - f)) < 1e-12)
    a_pet = build_args(data_path, "pet", [])
    torch.manual_seed(0)
    pet = dp.build_model(a_pet)
    sp = p2.evaluate_set2(a_pet, pet, f, ds, idx, coords, obs, u_scale, torch.device("cpu"), 2)
    ok("PET: correction statistics are None (not applicable), never zero",
       sp["correction_mean"] is None and sp["correction_rms"] is None and sp["resid_mse_after_correction"] is None)
    ok("exclude_jump_cells: active cells < all cells", full["mask_active_cells_per_sample"] < full["mask_interior_cells_per_sample"]
       or full["mask_jump_cells_per_sample"] == 0)

    # gradient diagnostics
    fparam = dp.FParam(f)
    sparse = torch.cat([obs, dp.boundary_indices(n, torch.device("cpu"))]) if hasattr(dp, "boundary_indices") else None
    from data_utils import boundary_indices
    sparse = torch.cat([obs, boundary_indices(n, torch.device("cpu"))])
    for label, method, extra in (("full", "rpet", []), ("A-only", "rpet", ["--no_equation_correction"]),
                                 ("E-only", "rpet", ["--no_attention_correction"]), ("PET", "pet", [])):
        ar = build_args(data_path, method, extra)
        torch.manual_seed(1)
        m = dp.build_model(ar)
        p2.reinit_correction(m, 0, [])
        g = p2.gradient_diagnostics2(ar, m, fparam, ds, [0, 1], coords, sparse, u_scale, torch.device("cpu"))
        ok(f"gradients [{label}]: total == w_d g_d + w_b g_b + w_p g_pde(trained) (linearity)",
           g["max_abs_diff_total_vs_linear_combination"] < 1e-5 * max(1.0, g["grad_norm_total_backbone"]),
           f"{g['max_abs_diff_total_vs_linear_combination']:.2e}")
        cos = [g[k] for k in g if k.startswith("cosine_") and g[k] is not None]
        ok(f"gradients [{label}]: cosines within [-1, 1]", all(-1 - 1e-9 <= v <= 1 + 1e-9 for v in cos), f"{cos}")
        ok(f"gradients [{label}]: weighted == w * raw", abs(g["grad_norm_pde_as_trained_weighted"] - ar.w_pde * g["grad_norm_pde_as_trained_raw"]) < 1e-12 * 1e3 + 1e-9)
        if label in ("PET", "A-only"):
            ok(f"gradients [{label}]: physics term as trained == before correction (no equation module)",
               g["loss_pde_as_trained_physical"] == g["loss_pde_uncorrected_physical"] and abs(g["cosine_pde_uncorrected_vs_as_trained"] - 1) < 1e-9)
            ok(f"gradients [{label}]: no equation-module gradient reported", g["equation_grad_norm_total"] is None)
        if label in ("PET", "E-only"):
            ok(f"gradients [{label}]: no attention-module gradient reported", g["attention_grad_norm_total"] is None)
        if label in ("full", "A-only"):
            ok(f"gradients [{label}]: attention module receives gradient", (g["attention_grad_norm_total"] or 0) > 0)
        if label in ("full", "E-only"):
            ok(f"gradients [{label}]: equation module receives gradient", (g["equation_grad_norm_total"] or 0) > 0)
            ok(f"gradients [{label}]: mean correction / corrected residual recorded in the batch",
               g["mean_correction_batch"] is not None and g["mean_corrected_residual_batch"] is not None)
    ok("correction module initialisation depends on (seed, module) only",
       (lambda: (lambda a, b: a["attention"] == b["attention"] and a["equation"] == b["equation"])(
           *[(lambda m: (p2.reinit_correction(m, 0, []), p2.correction_fingerprint(m))[1])(
               (torch.manual_seed(s), dp.build_model(build_args(data_path, "rpet", [])))[1]) for s in (11, 99)]))())


def main(data_path: str, work: Path) -> None:
    py = sys.executable
    test_units(data_path)
    work.mkdir(parents=True, exist_ok=True)
    ck = work / "tiny_pretrained.pt"
    u_scale = make_ckpt(ck, data_path)
    base = ["--data_path", data_path, "--init_checkpoint", str(ck), "--epochs", "3", "--eval_every", "100", "--lr_f", "0.005",
            "--exclude_jump_cells", "--w_pde", "0.01"] + strip(TINY, "--f_init")
    nj = work / "nojump"
    root = work / "pe_plan"
    for d in (nj, root):
        shutil.rmtree(d, ignore_errors=True)
    for s in ("0.936", "2.0"):
        for method in ("pet", "rpet"):
            fl = ["--f_init", s]
            ok(f"reference darcy_pe.py runs ({method} f_init {s})",
               run([py, str(HERE / "darcy_pe.py"), "--method", method, "--output_dir", str(nj / f"{method}_f{s}_s0")] + base + fl,
                   work / f"ref_{method}_{s}.log") == 0)
    for s in ("0.936", "2.0"):
        for method, name, flag in VARS:
            d = root / f"step_2/{method}/{name}_f{s}/seed_0"
            refj = nj / f"{method}_f{s}_s0" / "run.json"
            rc = run([py, str(HERE / "darcy_pe_v3.py"), "--method", method] + flag + ["--output_dir", str(d), "--f_init", s,
                      "--config_name", f"{name}_f{s}", "--reference_run_json", str(refj)] + base, work / f"{name}_{s}.log")
            ok(f"v3 run {name} f_init {s}", rc == 0, (work / f"{name}_{s}.log").read_text(encoding="utf-8", errors="replace")[-300:] if rc else "")
            j = json.loads((d / "run.json").read_text(encoding="utf-8")); j["args"]["plan_step"] = "2"; j["plan_step"] = "2"
            (d / "run.json").write_text(json.dumps(j), encoding="utf-8")

    def R(method, name, s="0.936"):
        d = root / f"step_2/{method}/{name}_f{s}/seed_0"
        return d, json.loads((d / "run.json").read_text(encoding="utf-8")), json.loads((d / "result.json").read_text(encoding="utf-8"))

    # ---- matching ------------------------------------------------------------------------------------
    allruns = [(m, n, s) for s in ("0.936", "2.0") for (m, n, _) in VARS]
    e0 = {f"{n}_{s}": rows(R(m, n, s)[0] / "diagnostics.csv")[0]["pressure_rel_l2"] for (m, n, s) in allruns}
    ok("epoch-0 val pressure rel L2 identical in all eight runs", len(set(e0.values())) == 1, json.dumps(e0))
    shas = {f"{n}_{s}": R(m, n, s)[1]["init_equivalence_with_plain_pet"]["prediction_sha256"] for (m, n, s) in allruns}
    ok("initial prediction hash identical in all eight runs", len(set(shas.values())) == 1)
    bbs = {R(m, n, s)[1]["backbone_sha256_at_init"] for (m, n, s) in allruns}
    ok("backbone hash at initialisation identical in all eight runs", len(bbs) == 1)
    ok("all variants bitwise equal to plain PET at initialisation",
       all(R(m, n, s)[1]["init_equivalence_with_plain_pet"]["bitwise_equal"] for (m, n, s) in allruns))
    fa = {n: R(m, n)[1]["correction_init_fingerprints_sha256"] for (m, n, _) in VARS for m in [m]}
    ok("attention correction starts identically in A-only and full", fa["rpetA"]["attention"] == fa["rpetAE"]["attention"] is not None)
    ok("equation correction starts identically in E-only and full", fa["rpetE"]["equation"] == fa["rpetAE"]["equation"] is not None)
    ok("disabled modules have no fingerprint", fa["pet"]["attention"] is None and fa["pet"]["equation"] is None
       and fa["rpetA"]["equation"] is None and fa["rpetE"]["attention"] is None)
    # ---- module activity -----------------------------------------------------------------------------
    for (m, n, flag), (att, eqm) in zip(VARS, [(True, False), (False, False), (False, True), (True, True)]):
        d, run_j, res = R(m, n)
        md = run_j["modules"]
        ok(f"[{n}] modules present as expected", md["attention_correction_present"] is att and md["equation_correction_present"] is eqm)
        ok(f"[{n}] parameter counts consistent",
           (md["params_attention"] > 0) == att and (md["params_equation"] > 0) == eqm
           and md["params_total"] == md["params_backbone"] + md["params_attention"] + md["params_equation"])
        mv = res["modules_verification"]
        gr = rows(d / "grad_diag.csv")
        dg = rows(d / "diagnostics.csv")
        if att:
            ok(f"[{n}] attention active: parameters moved, prediction changes when removed, gradient flows",
               mv["attention_params_changed"] is True and mv["attention_effect_final"]["relative_l2_change"] > 0
               and mv["attention_effect_at_init"]["max_abs_change_normalized"] == 0.0
               and all(float(r["attention_grad_norm_total"]) > 0 for r in gr))
        else:
            ok(f"[{n}] attention disabled: nothing reported", mv["attention_effect_final"] is None
               and all(r["attention_grad_norm_total"] == "" for r in gr))
        if eqm:
            ok(f"[{n}] equation active: zero at epoch 0, moves later, gradient flows",
               float(dg[0]["correction_rms_active"]) == 0.0 and mv["equation_params_changed"] is True
               and float(res["final_checkpoint_diagnostics_computed"]["val"]["correction_rms_active"]) > 0
               and all(float(r["equation_grad_norm_total"]) > 0 for r in gr))
        else:
            ok(f"[{n}] equation disabled: correction statistics blank (n/a)", all(r["correction_rms_active"] == "" for r in dg))
        ok(f"[{n}] final checkpoint reloaded equals training weights", res["final_checkpoint_equals_memory_weights"] is True)
        s = res["step2_summary_final_checkpoint_computed"]["val"]
        ok(f"[{n}] summary has field-implied f, fitted f, mean correction, mean corrected residual",
           s["field_implied_f_active"] is not None and s["fitted_f"] > 0
           and (s["mean_correction_active"] is not None) == eqm and (s["mean_corrected_residual_active"] is not None) == eqm)
    # ---- guard rails ---------------------------------------------------------------------------------
    refj = nj / "pet_f0.936_s0" / "run.json"
    nb = strip(base, "--epochs", "--w_pde", "--exclude_jump_cells")            # then each case adds what it needs
    good = ["--epochs", "60", "--w_pde", "0.01", "--exclude_jump_cells", "--f_init", "0.936"]
    cases = [("f_init 1.5", ["--epochs", "60", "--w_pde", "0.01", "--exclude_jump_cells", "--f_init", "1.5"], "must be one of"),
             ("freeze_f", good + ["--freeze_f"], "freeze_f"),
             ("w_pde 0.1", strip(good, "--w_pde") + ["--w_pde", "0.1"], "requires --w_pde 0.01"),
             ("no exclude_jump_cells", strip(good, "--exclude_jump_cells"), "requires --exclude_jump_cells True"),
             ("epochs 3", strip(good, "--epochs") + ["--epochs", "3"], "requires --epochs 60"),
             ("both flags", good + ["--no_attention_correction", "--no_equation_correction"], "both corrections disabled")]
    for label, toks, msg in cases:
        rc = run([py, str(HERE / "darcy_pe_v3.py"), "--output_dir", str(work / "bad_x"), "--plan_step", "2", "--config_name", "x",
                  "--method", "rpet", "--reference_run_json", str(refj), "--step1a_run_json", str(refj)] + nb + toks, work / "bad.log")
        text = (work / "bad.log").read_text(encoding="utf-8", errors="replace")
        ok(f"plan_step 2 rejects {label} (right reason)", rc != 0 and msg in text, text.strip().splitlines()[-1][:140])
        shutil.rmtree(work / "bad_x", ignore_errors=True)
    rc = run([py, str(HERE / "darcy_pe_v3.py"), "--method", "pet", "--output_dir", str(root / "step_2/pet/pet_f0.936/seed_0"),
              "--f_init", "0.936", "--config_name", "again", "--reference_run_json", str(refj)] + base, work / "again.log")
    ok("refuses to overwrite a non-empty output directory", rc != 0 and "not empty" in (work / "again.log").read_text(encoding="utf-8", errors="replace"))
    # ---- collector ------------------------------------------------------------------------------------
    cmd = [py, str(HERE / "collect_pe_plan_step2.py"), "--root", str(root), "--nojump_dir", str(nj), "--expect_epochs", "3",
           "--expect_updates", "3"]
    rc = subprocess.run(cmd, capture_output=True, text=True)
    (work / "collector_2.out").write_text(rc.stdout + rc.stderr, encoding="utf-8")
    fails = [ln for ln in rc.stdout.splitlines() if ln.startswith("FAIL")]
    ok("collector: no failed checks", rc.returncode == 0 and not fails, "; ".join(fails[:6]) + rc.stderr[-400:])
    ok("collector prints the Step 2 table and ARCHIVE line", "Step 2 final values" in rc.stdout and "ARCHIVE:" in rc.stdout)
    victim = root / "step_2/rpet/rpetA_f2.0/seed_0/grad_diag.csv"
    victim.rename(victim.with_suffix(".bak"))
    rc2 = subprocess.run(cmd, capture_output=True, text=True)
    ok("collector detects a missing file", rc2.returncode != 0 and any("FAIL" in ln and "grad_diag.csv" in ln for ln in rc2.stdout.splitlines()))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--work_dir", required=True)
    ns = ap.parse_args()
    main(ns.data_path, Path(ns.work_dir))

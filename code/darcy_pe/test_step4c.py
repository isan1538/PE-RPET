#!/usr/bin/env python3
"""CPU smoke test of Step 4C: all three pipelines with a TINY untrained stand-in model, 2 epochs, 8 fields per split.
It tests code paths and bookkeeping, not results, and is NOT a GPU verification.
Usage: python test_step4c.py --data_path <darcy_clean.npz> --work <empty dir>"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import collect_step4c as col
import step4b1_calibrate as cal
import step4c_common as c4
import step4c_darcy_solver as solver
import step4c_drive as drive
import step4c_train as st
import step4c_verify as ver

N = [0]


def ok(cond, name):
    if not cond:
        raise AssertionError(name)
    N[0] += 1
    print("PASS", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    args, _ = cal.load_args(c4.ROOT, "pet", argparse.Namespace(tiny=True, num_workers=0))
    torch.manual_seed(0)
    pre = work / "best.pt"
    torch.save({"model": cal.dp.build_model(args).state_dict()}, pre)
    sha = cal.pc.sha256_file(pre)
    gen = work / "generated_data"
    ok(solver.main(["generate", "--data_path", a.data_path, "--out_dir", str(gen), "--limit", "8", "--refine_check", "1"]) == 0,
       "solver verified and a small data set generated")
    try:
        solver.main(["generate", "--data_path", a.data_path, "--out_dir", str(gen), "--limit", "8"])
        ok(False, "overwrite")
    except SystemExit:
        ok(True, "existing generated data are not overwritten")
    dirs = {e: work / f"step_4C_{e}" for e in "ABC"}
    for e in "ABC":
        rc = ver.main(["--exp", e, "--data_path", a.data_path, "--data_dir", str(gen), "--pretrained", str(pre), "--device", "cpu",
                       "--tiny", "--no_replay", "--out_dir", str(dirs[e] / "verify")])
        ok(rc == 0, f"verification 4C-{e} passes with the stand-in model")

    extra = ["--tiny", "--num_workers", "0", "--smoke_epochs", "2", "--smoke_train", "8", "--smoke_eval", "3", "--pretrained_sha", sha]

    def driver(exp, *cmd, more=()):
        return drive.main(exp, [*cmd, "--dir", str(dirs[exp]), "--data_path", a.data_path, "--data_dir", str(gen), "--pretrained", str(pre),
                                "--device", "cpu", "--tiny", "--smoke_eval", "3", "--", *extra, *more])

    ok(len(c4.matrix("A")) == 40 and len(c4.matrix("B")) == 24 and len(c4.matrix("C")) == 24, "matrices have 40, 24 and 24 runs")
    driver("B", "baseline")
    driver("C", "baseline")
    ok(len(c4.read_csv(dirs["B"] / "baseline" / "frozen_summary.csv")) == 12 and len(c4.read_csv(dirs["C"] / "baseline" / "frozen_summary.csv")) == 8,
       "frozen baselines written (6 sources / 4 epsilons, val and test)")
    plan = {"A": [("A", k, f, 1) for k in c4.KINDS_A for f in c4.F_INITS["A"]],
            "B": [("B", k, f, 0, c) for c in (0.5, 2.0) for k in c4.KINDS_B for f in c4.F_INITS["B"]],
            "C": [("C", k, 0.936, 0, 1.0, e) for e in (0.0, 0.25) for k in c4.KINDS_C]}
    for exp, items in plan.items():
        for it in items:
            tag = c4.spec(*it)["tag"]
            ok(driver(exp, "run", "--only", tag) == 0, f"{exp}: {tag} trains and writes results")

    runs = {tag.name: tag for e in "ABC" for tag in (dirs[e] / "runs").iterdir()}
    up = {k: c4.read_csv(v / "updates.csv") for k, v in runs.items()}
    hist = {k: c4.read_csv(v / "history.csv") for k, v in runs.items()}
    cu, ce = "U_eps0.25_f0.936_seed0", "E_eps0.25_f0.936_seed0"
    ok(float(up[ce][-1]["identity_sum_BC_relative_max_abs"]) < 1e-4 and float(up[cu][-1]["corr_raw_rms"]) > 0, "constrained identity holds; unrestricted correction trains")
    ok(len({tuple(x["physics_pick_sha256"] for x in hist[k]) for k in (cu, ce, "B_eps0.25_f0.936_seed0")}) == 1,
       "PET and both R-PET variants draw the same physics samples (same random stream)")
    res = {k: c4.read_json(v / "result.json") for k, v in runs.items()}
    ok(res[cu]["matched"]["correction_init_fingerprints_sha256"] == res[ce]["matched"]["correction_init_fingerprints_sha256"]
       and res[cu]["matched"]["backbone_sha256_at_init"] == res["B_eps0.25_f0.936_seed0"]["matched"]["backbone_sha256_at_init"],
       "same correction initialisation (U, E) and same backbone (B, U, E)")
    per = c4.read_csv(runs[ce] / "final_per_field.csv")
    ok(all(per[0].get(k) not in (None, "") for k in ("applied_vs_true_term_rmse", "applied_vs_true_term_pearson", "truepressure_applied_vs_true_term_rmse")),
       "correction recovery metrics recorded")
    per0 = c4.read_csv(runs["E_eps0.00_f0.936_seed0"] / "final_per_field.csv")
    ok(per0[0]["applied_vs_true_term_rel_l2"] == "" and per0[0]["applied_vs_true_term_pearson"] == "" and per0[0]["applied_vs_true_term_rmse"] != "",
       "eps = 0: relative metrics are empty (undefined), RMSE is reported")
    ok((runs[ce] / "correction_maps.npz").exists() and res["B_ftrue2.0_f0.4_seed0"]["learned_source"]["signed_error"] < 0, "maps saved; errors use f_true")

    # leakage: the training must not depend on the hidden forcing file
    poisoned = work / "poisoned_data"
    shutil.copytree(gen, poisoned, dirs_exist_ok=True)
    with np.load(gen / "evaluation_only_forcing.npz") as z:
        np.savez(poisoned / "evaluation_only_forcing.npz", **{k: (np.zeros_like(z[k]) if k == "q" else z[k]) for k in z.files})

    def train_c(out, data_dir, more=()):
        return st.main(["--exp", "C", "--kind", "E", "--f_init", "0.936", "--epsilon", "0.25", "--data_path", a.data_path, "--data_dir", str(data_dir),
                        "--pretrained", str(pre), "--output_dir", str(out), "--device", "cpu", *extra, *more])

    train_c(work / "poisoned_run", poisoned)
    keys = ("loss_total", "f_after", "grad_norm_preclip")
    ok([[r[k] for k in keys] for r in c4.read_csv(work / "poisoned_run" / "updates.csv")] == [[r[k] for k in keys] for r in up[ce]],
       "zeroing the hidden forcing changes no training update (no leakage)")

    before = (runs[ce] / "result.json").read_bytes()
    ok(train_c(runs[ce], gen) == 0 and (runs[ce] / "result.json").read_bytes() == before, "verified complete run is skipped")
    try:
        train_c(runs[cu], gen)
        ok(False, "other config")
    except SystemExit as e:
        ok("DIFFERENT configuration" in str(e), "a folder of another configuration is refused")
    r2 = work / "resume_run"
    try:
        train_c(r2, gen, ["--stop_after_epoch", "1"])
        ok(False, "interrupt")
    except KeyboardInterrupt:
        ok((r2 / "resume.pt").exists() and not (r2 / "result.json").exists(), "interrupted run keeps a resume state")
    train_c(r2, gen)
    x, y = torch.load(runs[ce] / "final.pt", weights_only=False), torch.load(r2 / "final.pt", weights_only=False)
    ok(all(torch.equal(i, j) for i, j in zip(x["model"].values(), y["model"].values())) and torch.equal(x["log_f"], y["log_f"]),
       "resumed run ends bitwise equal to the uninterrupted run")

    held = drive.lock(dirs["C"] / "_locks" / "x.lock")
    other = subprocess.run([sys.executable, "-c", f"import step4c_drive as d; print(d.lock(__import__('pathlib').Path(r'{dirs['C'] / '_locks' / 'x.lock'}')) is None)"],
                           capture_output=True, text=True, cwd=Path(__file__).parent)
    ok(held is not None and other.stdout.strip() == "True", "a second process cannot lock a running experiment folder")
    held.close()

    driver("A", "refs")
    ok(c4.read_json(dirs["A"] / "reuse_manifest.json")["compatible"] == 0, "seed-0 reuse is refused without the real checkpoint and replay")

    for e in "ABC":
        rc = col.main(e, ["--dir", str(dirs[e]), "--archive_dir", str(work / "arc"), "--smoke", "--partial"])
        summ = dirs[e] / "summary"
        ok(rc == 0 and (summ / "individual_runs.csv").exists() and list((summ / "plots").glob("*.png")), f"collector {e}: tables and plots")
        ok("plots written" not in (summ / "validation.txt").read_text(), f"collector {e}: no plotting error")
    ok(len(list((work / "arc").glob("*.tar.gz"))) == 3, "three archives")
    old = c4.read_json(c4.ROOT / "step_4B2" / "pet" / "A_pet_strong_f0.936" / "seed_0" / "result.json")
    ok(abs(col.extract(old)["learned_f"] - 0.95378) < 1e-4, "collector reads Step 4B-2 result files (reuse path)")
    s = col.stats([1.0, 2.0, 3.0, 4.0, 5.0])
    ok(abs(s["ci95_high"] - (3 + 2.776 * np.std([1, 2, 3, 4, 5], ddof=1) / 5 ** 0.5)) < 1e-9, "t interval formula")

    # optional experiment (nonzero weighted mean): data and verification
    opt = work / "generated_nonorthogonal"
    solver.main(["generate", "--data_path", a.data_path, "--out_dir", str(opt), "--limit", "8", "--offset", "0.3"])
    ok(abs(c4.read_json(opt / "manifest.json")["forcing"]["weighted_mean"] - 0.3) < 1e-10, "optional offset is recorded in the forcing")
    ok(ver.main(["--exp", "C", "--data_path", a.data_path, "--data_dir", str(opt), "--pretrained", str(pre), "--device", "cpu", "--tiny",
                 "--out_dir", str(work / "verify_opt")]) == 0, "verification passes for the optional data")

    # the collector's strict validation runs on real folder contents (2-epoch runs must FAIL the 60-epoch check only)
    for e in "ABC":
        rep = col.Report()
        _, got, _ = col.load_runs(e, dirs[e], c4.ROOT, rep, [1] if e == "A" else None)
        rep.failed, rep.lines = 0, []
        col.validate(e, got, rep, c4.code_hashes())
        bad = [x for x in rep.lines if x.startswith("FAIL")]
        ok(got and bad and all("60 epochs" in x for x in bad) and len(bad) == len(got), f"validation {e}: matched-run checks pass, short runs rejected")
    print(f"ALL CHECKS PASSED ({N[0]})")

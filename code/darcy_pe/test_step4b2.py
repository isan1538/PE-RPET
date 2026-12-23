#!/usr/bin/env python3
"""CPU smoke test of Step 4B-2 with a TINY untrained stand-in model (not a GPU verification).
Usage: python test_step4b2.py --data_path <darcy_clean.npz> --work <empty dir>"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import torch

import collect_pe_plan_step4b2 as col
import step4b1_calibrate as cal
import step4b2_physics as ph2
import step4b2_train as tr
import step4b2_verify as ver2

N = [0]


def ok(cond, name):
    if not cond:
        raise AssertionError(name)
    N[0] += 1
    print("PASS", name, flush=True)


def rows(p):
    return list(csv.DictReader(p.open(encoding="utf-8")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    runs = cal.HERE.parent.parent / "runs_new" / "pe_plan"
    args, _ = cal.load_args(runs, "pet", argparse.Namespace(tiny=True, num_workers=0))
    torch.manual_seed(0)
    pre = work / "best.pt"
    torch.save({"model": cal.dp.build_model(args).state_dict()}, pre)
    sha = cal.pc.sha256_file(pre)
    base = work / "step_4B2"
    common = ["--data_path", a.data_path, "--pretrained", str(pre), "--pretrained_sha", sha]
    ok(ver2.run(ver2.make_parser().parse_args(common + ["--out_dir", str(base / "verify"), "--tiny", "--num_workers", "0", "--n_batches", "1"])) == 0,
       "verification (operators, D10) passes with the stand-in model")
    smoke = ["--device", "cpu", "--tiny", "--num_workers", "0", "--smoke_epochs", "2", "--smoke_train", "16", "--smoke_eval", "3"]

    def train(cfg, f, out, extra=()):
        return tr.main(["--config", cfg, "--f_init", str(f), "--output_dir", str(out)] + common + smoke + list(extra))

    for cfg in "ABCDEF":
        for f in ph2.F_INITS:
            train(cfg, f, col.run_dir(base, cfg, f))
    ok(True, "all 12 stand-in runs complete (2 epochs, 16 fields)")
    ok(col.main(["--dir", str(base), "--archive_dir", str(work / "arc"), "--smoke"]) == 0, "collector validation passes on the 12 runs")
    d = col.run_dir(base, "F", 2.0)
    up = rows(d / "updates.csv")
    ok(len(up) == 4 and all(float(r["identity_sum_BC_relative"]) <= 1e-3 for r in up), "update rows recorded, sum B C identity small")
    ok(all(abs(float(r["loss_total"]) - (float(r["loss_data_normalized"]) + float(r["loss_bc_physical"]) + 3.5e-4 * float(r["loss_physics"]))) < 1e-5 * float(r["loss_total"]) for r in up),
       "total loss = data + boundary + w_pde * (residual + penalty)")
    r = up[0]
    ok(abs(float(r["penalty_reg_weighted"]) - 1e-4 * float(r["L_delta"])) <= 1e-6 * float(r["penalty_reg_weighted"]) + 1e-20, "penalty = w_delta_reg * L_delta")
    ok(float(up[-1]["corr_raw_rms"]) > 0, "the correction is trained (non-zero after the first update)")
    ok(sorted({int(x["epoch"]) for x in rows(d / "grad_diag.csv")}) == [0, 1, 2] and {x["mode"] for x in rows(d / "grad_diag.csv")} == {"eval", "train"}, "epoch 0 and both gradient modes recorded")
    before = (d / "result.json").read_bytes()
    ok(train("F", 2.0, d) == 0 and (d / "result.json").read_bytes() == before, "verified complete run is skipped")
    try:
        train("E", 2.0, d)
        ok(False, "other config refused")
    except SystemExit as e:
        ok("DIFFERENT configuration" in str(e), "a folder of another configuration is refused and left unchanged")
    r2 = work / "resume_F"
    try:
        train("F", 2.0, r2, ["--stop_after_epoch", "1"])
        ok(False, "interrupt")
    except KeyboardInterrupt:
        ok((r2 / "resume.pt").exists() and not (r2 / "result.json").exists(), "interrupted run keeps a resume state")
    train("F", 2.0, r2)
    a_, b_ = torch.load(d / "final.pt", weights_only=False), torch.load(r2 / "final.pt", weights_only=False)
    ok(all(torch.equal(x, y) for x, y in zip(a_["model"].values(), b_["model"].values())) and torch.equal(a_["log_f"], b_["log_f"]),
       "resumed run ends with bitwise the same weights and source as the uninterrupted run")
    ok([x["f_after"] for x in rows(r2 / "updates.csv")] == [x["f_after"] for x in up], "update history identical after resume")
    st = json.loads((d / "status.json").read_text())
    ok(st["state"] == "complete" and not (d / "resume.pt").exists(), "status complete")
    print(f"ALL CHECKS PASSED ({N[0]})")

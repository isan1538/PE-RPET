#!/usr/bin/env python3
"""CPU smoke test of Step 4D-X: all six architectures with a TINY untrained stand-in model, 2 epochs, 8 training
fields. Tests code paths, parity and bookkeeping, not results, and is NOT a GPU verification.
Usage: python test_step4dx.py --data_path <darcy_clean.npz> --work <empty dir>"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

import collect_step4dx as col
import step4b1_calibrate as cal
import step4c_common as c4
import step4c_darcy_solver as solver4c
import step4c_train as st4c
import step4dx_common as dx
import step4dx_drive as drive
import step4dx_train as st
import step4dx_verify as ver

N = [0]


def ok(cond, name):
    if not cond:
        raise AssertionError(name)
    N[0] += 1
    print("PASS", name, flush=True)


def same(a: Path, b: Path, keys) -> bool:
    x, y = c4.read_csv(a), c4.read_csv(b)
    return len(x) == len(y) and all(float(p[k]) == float(q[k]) for p, q in zip(x, y) for k in keys)


KEYS = ("loss_total", "loss_residual", "f_after", "grad_norm_preclip")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args()
    work = Path(a.work)
    root = work / "root"
    for rel in (cal.RUN_JSON["pet"], cal.RUN_JSON["rpet"], "step_4B1/calibration/calibration_config.json"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(c4.ROOT / rel, root / rel)
    args, _ = cal.load_args(root, "pet", argparse.Namespace(tiny=True, num_workers=0))
    torch.manual_seed(0)
    pre = work / "best.pt"
    torch.save({"model": cal.dp.build_model(args).state_dict()}, pre)
    sha = cal.pc.sha256_file(pre)
    gen = work / "gen_c"
    ok(solver4c.main(["generate", "--data_path", a.data_path, "--out_dir", str(gen), "--limit", "8"]) == 0, "small Step 4C-C style data set")

    # ---- matrices ----------------------------------------------------------------------------------
    pilot, full = drive.specs_for(2, "pilot"), drive.specs_for(2, "all")
    ok(len(pilot) == 12 and all(s["epsilon"] == 0.5 for s in pilot), "X2 pilot: 12 runs, eps 0.5 only")
    ok(len(full) == 48 and full[:12] == pilot and len({s["tag"] for s in full}) == 48, "X2 full: 48 distinct runs, pilot first")
    ok(len(drive.specs_for(1)) == 24 and len(drive.specs_for(3)) == 40 and len(drive.frozen_specs(3)) == 20, "X1 24 entries, X3 40 runs + 20 baselines")

    # ---- static verification (real data, tiny network) -----------------------------------------------
    for stage in (1, 2, 3):
        rc = ver.main(["--stage", str(stage), "--data_path", a.data_path, "--gen_c", str(gen), "--pretrained", str(pre), "--runs_root", str(root),
                       "--device", "cpu", "--tiny", "--no_replay", "--out_dir", str(work / f"x{stage}" / "verify")])
        ok(rc == 0, f"verification 4D-X{stage}: mechanism, parity, strength 0, chunking, logits, gradients, leakage")

    base = ["--data_path", a.data_path, "--gen_c", str(gen), "--pretrained", str(pre), "--device", "cpu", "--tiny", "--runs_root", str(root),
            "--pretrained_sha", sha]
    tail = ["--", "--tiny", "--smoke_epochs", "2", "--smoke_train", "8", "--smoke_eval", "3", "--num_workers", "0"]
    smoke = ["--tiny", "--smoke_epochs", "2", "--smoke_train", "8", "--smoke_eval", "3", "--pretrained_sha", sha]
    common = ["--data_path", a.data_path, "--pretrained", str(pre), "--runs_root", str(root), "--device", "cpu", "--num_workers", "0"]

    def driver(command, stage, only="", *more):
        return drive.main([command, "--stage", str(stage), "--dir", str(work / f"x{stage}"), "--smoke_eval", "3", *base,
                           *(["--only", only] if only else []), *more, *tail])

    # ---- X1 --------------------------------------------------------------------------------------------
    for arch in dx.ARCHS:
        ok(driver("frozen", 1, dx.spec(arch, 1.0, 0.5)["tag"]) == 0, f"X1 frozen {arch}")
    ok(driver("frozen", 1, dx.spec("XF", 1.0, 0.0)["tag"]) == 0, "X1 at eps 0 (undefined recovery metrics)")
    read = lambda tag: c4.read_json(work / "x1" / "frozen" / tag / "summary.json")  # noqa: E731
    err = {arch: read(f"{arch}_eps0.50_n1000")["summaries"]["val"]["pressure_rel_l2"] for arch in dx.ARCHS}
    ok(err["XA"] == err["XD"] and err["XB"] == err["XE"] and err["XC"] == err["XF"] and len({err["XA"], err["XB"], err["XC"]}) == 3,
       "frozen: corrections start at zero; none, constant and sensor attention differ")
    zero = read("XF_eps0.00_n1000")["summaries"]["val"]
    ok(zero.get("corr_vs_true_rel_l2") is None and zero.get("raw_corr_vs_true_rel_l2") is None, "eps 0: undefined ratios are null")
    with np.load(work / "x1" / "frozen" / "XC_eps0.50_n1000" / "maps.npz") as z:
        ok(all(abs(float(z[f"attn_val0_{w}_weights"].sum()) - 1) < 1e-4 for w in ("smooth", "interface", "boundary")),
           "fixed-query attention maps sum to one")
    with np.load(work / "x1" / "frozen" / "XB_eps0.50_n1000" / "maps.npz") as zb, np.load(work / "x1" / "frozen" / "XC_eps0.50_n1000" / "maps.npz") as zc:
        ok(np.array_equal(zb["attn_val0_query_xy"], zc["attn_val0_query_xy"]) and np.abs(zb["attn_val0_interface_bias"] - zc["attn_val0_interface_bias"]).max() > 0,
           "same query points for all models; constant and sensor bias differ")
    ok(col.main(["--stage", "1", "--dir", str(work / "x1"), "--collected", str(work / "collected"), "--partial", "--tiny"]) == 0, "X1 collection")

    # ---- the unswitched architectures reproduce the Step 4C trainer bit for bit --------------------------
    for kind, arch in (("B", "XA"), ("E", "XD")):
        r4c = work / "root" / "step_4C_C" / "runs" / f"{kind}_eps0.50_f0.936_seed0"
        st4c.main(["--exp", "C", "--kind", kind, "--f_init", "0.936", "--epsilon", "0.5", "--data_dir", str(gen), "--output_dir", str(r4c), *common, *smoke])
        mine = work / f"equal_{arch}"
        st.main(["--stage", "2", "--arch", arch, "--f_init", "0.936", "--epsilon", "0.5", "--gen_c", str(gen), "--output_dir", str(mine), *common, *smoke])
        ok(same(mine / "updates.csv", r4c / "updates.csv", KEYS), f"{arch} reproduces the Step 4C-C {kind} trajectory bit for bit")

    # ---- strength 0, diagnostics on/off, resume ----------------------------------------------------------
    def train(arch, name, *more):
        return st.main(["--stage", "2", "--arch", arch, "--f_init", "0.936", "--epsilon", "0.5", "--gen_c", str(gen),
                        "--output_dir", str(work / name), *common, *smoke, *more])

    train("XB", "zero", "--cross_strength", "0")
    ok(same(work / "zero" / "updates.csv", work / "equal_XA" / "updates.csv", KEYS), "XB with strength 0 trains exactly like XA")
    train("XF", "full")
    train("XF", "quiet", "--no_attention_diagnostics")
    ok(same(work / "full" / "updates.csv", work / "quiet" / "updates.csv", KEYS), "attention diagnostics do not change the trajectory")
    try:
        train("XF", "cut", "--stop_after_epoch", "1")
    except KeyboardInterrupt:
        pass
    ok((work / "cut" / "resume.pt").exists() and not (work / "cut" / "result.json").exists(), "interrupted run leaves a resume state only")
    train("XF", "cut")
    ok(same(work / "cut" / "updates.csv", work / "full" / "updates.csv", KEYS), "resumed run equals the uninterrupted one")
    ok(train("XF", "full") == 0, "a verified complete run is skipped")
    hist = c4.read_csv(work / "full" / "history.csv")
    ok(all(h["cross_passes_with_bias"] == h["cross_passes"] and int(h["cross_passes"]) > 0 for h in hist), "bias active in every training pass")
    up = c4.read_csv(work / "full" / "updates.csv")
    ok(all(float(u["grad_norm_cross_attention_projections_preclip"]) > 0 and float(u["grad_norm_self_attention_projections_preclip"]) > 0 for u in up),
       "gradients reach cross- and self-attention projections")
    ok({int(r["epoch"]) for r in c4.read_csv(work / "full" / "attention.csv")} >= {0, 1}, "attention statistics saved at the diagnostic epochs")

    # ---- X2 pilot through the driver -----------------------------------------------------------------
    pilot_only = ("--subset", "pilot")
    for arch in dx.ARCHS:
        tag = dx.spec(arch, 0.936, 0.5)["tag"]
        ok(driver("gradients", 2, tag, *pilot_only) == 0 and driver("run", 2, tag, *pilot_only) == 0 and driver("evaluate", 2, tag, *pilot_only) == 0,
           f"X2 {arch}: gradient record, training, common evaluation")
    ok(not (work / "x2" / "initial_gradients" / dx.spec("XA", 0.936, 0.5)["tag"] / "updates.csv").exists(), "gradient measurement performs no update")
    for arch in ("XC", "XF"):
        tag = dx.spec(arch, 2.0, 0.5)["tag"]
        ok(driver("run", 2, tag) == 0 and driver("evaluate", 2, tag) == 0, f"X2 {arch} second start")
    ok(col.main(["--stage", "2", "--subset", "pilot", "--dir", str(work / "x2"), "--collected", str(work / "collected"), "--partial", "--tiny"]) == 0,
       "X2 pilot collection")
    summ = work / "x2" / "summary_pilot"
    for f in ("model_comparison", "cross_attention_statistics", "source_estimation", "initialization_sensitivity", "correction_recovery",
              "pressure_reconstruction", "gradient_comparison", "physics_residuals", "computational_cost", "verification"):
        ok((summ / f"{f}.csv").exists(), f"{f}.csv written")
    for f in ("attention_weights_interface", "attention_difference_interface", "attention_bias_interface", "correction_maps",
              "parameter_trajectories", "attention_entropy_comparison"):
        ok((summ / "plots" / f"{f}.png").exists(), f"figure {f}")

    # ---- collection with reused Step 4C-C style runs (no parameter count, no attention history) -----
    reused = []
    for arch in ("XA", "XD"):
        tag = dx.spec(arch, 0.936, 0.5)["tag"]
        old = work / "old" / "runs" / tag
        shutil.copytree(work / "x2" / "runs" / tag, old)
        shutil.rmtree(work / "x2" / "runs" / tag)
        for name in ("result.json", "run.json"):
            record = c4.read_json(old / name)
            record.pop("trainable_parameters", None)
            (old / name).write_text(json.dumps(record))
        (old / "attention.csv").unlink(missing_ok=True)
        reused.append({"tag": tag, "source": str(old), "result_sha256": cal.pc.sha256_file(old / "result.json"),
                       "final_pt_sha256": cal.pc.sha256_file(old / "final.pt")})
    c4.write_csv(work / "x2" / "reused_runs_part0.csv", reused)
    ok(col.main(["--stage", "2", "--subset", "pilot", "--dir", str(work / "x2"), "--collected", str(work / "collected_reuse"), "--partial", "--tiny"]) == 0,
       "X2 pilot collection with reused runs")

    # ---- X3 ---------------------------------------------------------------------------------------------
    for n in (50, 500):
        for arch in ("XC", "XF"):
            tag = dx.spec(arch, 0.936, 0.5, n_obs=n)["tag"]
            ok(driver("run", 3, tag) == 0 and driver("evaluate", 3, tag) == 0, f"X3 {arch} with {n} sensors")
    ok(driver("frozen", 3, "XC") == 0, "X3 frozen baselines at every sensor count")
    ok(col.main(["--stage", "3", "--dir", str(work / "x3"), "--collected", str(work / "collected"), "--partial", "--tiny"]) == 0, "X3 collection")
    ok(len(list((work / "collected").glob("*.tar.gz"))) == 3, "three archives written")

    # ---- reuse of an X2 run by X3 -------------------------------------------------------------------------
    real = dx.stage_dir
    dx.stage_dir = lambda x: work / f"x{x}"
    try:
        s = dx.spec("XC", 0.936, 0.5)
        data_sha = cal.pc.sha256_file(c4.data_file(gen, 0.5))
        rec = c4.read_json(work / "x2" / "runs" / s["tag"] / "result.json")
        ok(dx.reusable(s, data_sha, {}) is None or rec["epochs_run"] == 60, "a short smoke run is never reused as a finished run")
        ok(dx.reusable(dx.spec("XC", 0.936, 0.5, n_obs=123), data_sha, {}) is None, "no reuse for a different sensor count")
    finally:
        dx.stage_dir = real
    print(f"ALL PASSED: {N[0]} checks")

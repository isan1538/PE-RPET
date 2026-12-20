#!/usr/bin/env python3
"""Checks for Step 1A code (CPU, tiny model, seconds). Writes only under --work_dir.

  1  field_stats / finalize_stats against closed-form cases (quadratic solution, constant shift,
     jump-mask and interface counts)
  2  v2 with --w_pde 0.01 and trainable f reproduces the reference darcy_pe.py updates exactly
     (same losses and f at every update) even though v2 evaluates at epochs 0,1,3 in between
  3  v2 step-1A style run (--w_pde 0, --freeze_f): f bitwise fixed, zero physics gradient,
     data / bc losses identical to the reference run with --w_pde 0
  4  v2 refuses to overwrite an existing output directory
Usage: python test_pe_plan_step1a.py --data_path darcy_clean.npz --work_dir <scratch dir>
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402

TINY = ["--resolution", "41", "--n_obs", "16", "--d_model", "32", "--heads", "4", "--pet_layers", "1",
        "--query_dim", "32", "--inr_width", "32", "--inr_depth", "2", "--hyper_hidden", "32",
        "--train_limit", "8", "--val_limit", "4", "--batch_size", "4", "--pde_batch_size", "1",
        "--num_workers", "0", "--device", "cpu", "--f_init", "0.936", "--log_every", "1", "--seed", "0"]


def ok(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)
    if not cond:
        raise SystemExit(1)


def test_stats():
    n = 41
    x = torch.linspace(0, 1, n)
    u = (x * (1 - x) / 2).reshape(1, n, 1).expand(1, n, n).contiguous().double()   # -u'' = 1 exactly
    a = torch.ones(1, n, n, dtype=torch.double)
    st = pc.finalize_stats(pc.field_stats(u, u, a, 1.0, False))
    ok("quadratic solution: mean L_h(u) = 1", abs(st["mean_Lu_all"] - 1) < 1e-5, f"{st['mean_Lu_all']}")
    ok("quadratic solution: residual MSE at f=1 is 0", st["resid_mse_at_f_all"] < 1e-9)
    ok("no jumps: active == all interior", st["mask_active_cells_per_sample"] == (n - 2) ** 2)
    ok("zero error", st["pressure_rmse_total"] == 0.0)
    st2 = pc.finalize_stats(pc.field_stats(u + 0.01, u, a, 1.0, False))
    ok("constant shift c: pressure RMSE = c", abs(st2["pressure_rmse_total"] - 0.01) < 1e-12)
    ok("constant shift keeps mean L_h(u) (interior second differences)", abs(st2["mean_Lu_all"] - 1) < 1e-5)
    a2 = torch.ones(1, n, n, dtype=torch.double)
    a2[:, :, 20:] = 5.0                                       # vertical interface between columns 19 and 20
    jm = dp.jump_mask(a2)
    ok("jump mask: two interior columns flagged", int(jm.sum()) == 2 * (n - 2), f"{int(jm.sum())}")
    s3 = pc.finalize_stats(pc.field_stats(u, u, a2, 1.0, True))
    ok("exclude_jump: active cells = interior - jump cells",
       s3["mask_active_cells_per_sample"] == (n - 2) ** 2 - 2 * (n - 2))
    ok("interface points = flagged cells", s3["mask_interface_points_per_sample"] == 2 * (n - 2))
    s4 = pc.finalize_stats(pc.field_stats(u + 0.01, u, a2, 1.0, False))
    ok("error split: both interface and away RMSE equal c for a constant shift",
       abs(s4["pressure_rmse_interface"] - 0.01) < 1e-12 and abs(s4["pressure_rmse_away"] - 0.01) < 1e-12)


def run(cmd, log):
    with open(log, "w", encoding="utf-8") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    return r.returncode


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def make_ckpt(path, data_path):
    class A:  # tiny architecture, same keys the checkpoint would store
        pass
    p = dp.make_parser()
    a = p.parse_args(["--method", "pet", "--data_path", data_path, "--output_dir", "x"] + TINY)
    torch.manual_seed(123)
    model = dp.build_model(a)
    u_scale = dp.compute_train_u_scale(data_path, 41)
    torch.save({"model": model.state_dict(), "args": {k: getattr(a, k) for k in dp.ARCH_KEYS},
                "epoch": 7, "best_metric": 0.5, "u_scale": u_scale}, path)
    return u_scale


def test_training(data_path, work):
    py = sys.executable
    ck = work / "tiny_pretrained.pt"
    u_scale = make_ckpt(ck, data_path)
    ref_json = work / "ref_run.json"
    base = ["--method", "pet", "--data_path", data_path, "--init_checkpoint", str(ck), "--epochs", "3",
            "--eval_every", "100"] + TINY
    # reference script, w_pde 0.01, trainable f
    r1 = work / "ref_001"
    ok("reference darcy_pe.py runs (w_pde 0.01)",
       run([py, str(HERE / "darcy_pe.py"), "--output_dir", str(r1), "--w_pde", "0.01"] + base, work / "ref_001.log") == 0)
    # reference run.json standing in for goodstart (args as the reference script wrote them)
    shutil_json = json.loads((r1 / "run.json").read_text(encoding="utf-8"))
    shutil_json["init_info"] = {"epoch": 7, "best_metric": 0.5, "u_scale": u_scale}
    ref_json.write_text(json.dumps(shutil_json), encoding="utf-8")
    v1 = work / "v2_001"
    ok("v2 runs with trainable f, w_pde 0.01",
       run([py, str(HERE / "darcy_pe_v2.py"), "--output_dir", str(v1), "--w_pde", "0.01",
            "--reference_run_json", str(ref_json)] + base, work / "v2_001.log") == 0)
    a, b = rows(r1 / "f_history.csv")[1:], rows(v1 / "f_history.csv")[1:]
    same = len(a) == len(b) and all(
        float(x["f_hat"]) == float(y["f_value"]) and float(x["data_loss"]) == float(y["data_loss_normalized"])
        and float(x["pde_loss"]) == float(y["pde_loss_physical"]) and float(x["bc_loss"]) == float(y["bc_loss_physical"])
        for x, y in zip(a, b))
    ok("v2 == reference at every update (f, data, bc, pde losses bit-identical)", same,
       f"{len(a)} updates compared")
    d = rows(v1 / "diagnostics.csv")
    ok("epoch-zero measurements present before any update",
       any(r["epoch"] == "0" and r["update"] == "0" and r["split"] == "val" for r in d))
    ok("measurements at epochs 0,1,3", {r["epoch"] for r in d} >= {"0", "1", "3"})
    # step-1A style: w_pde 0, f frozen
    r0 = work / "ref_000"
    ok("reference darcy_pe.py runs (w_pde 0)",
       run([py, str(HERE / "darcy_pe.py"), "--output_dir", str(r0), "--w_pde", "0"] + base, work / "ref_000.log") == 0)
    v0 = work / "v2_step1a_style"
    ok("v2 runs with --w_pde 0 --freeze_f",
       run([py, str(HERE / "darcy_pe_v2.py"), "--output_dir", str(v0), "--w_pde", "0", "--freeze_f",
            "--reference_run_json", str(ref_json)] + base, work / "v2_000.log") == 0)
    res = json.loads((v0 / "result.json").read_text(encoding="utf-8"))
    ok("f bitwise unchanged and marked not an estimate",
       res["parameter_estimation"]["f_bitwise_unchanged"] is True and res["parameter_estimation"]["available"] is False)
    z = res["zero_physics_gradient_check"]
    ok("physics term adds exactly zero gradient", z["max_over_evaluations_of_max_abs_grad_diff_total_vs_data_bc"] == 0.0
       and z["max_over_evaluations_of_weighted_physics_grad_norm"] == 0.0, json.dumps(z))
    g = rows(v0 / "grad_diag.csv")
    ok("raw physics gradient is non-zero (so the zero above is the weight, not a dead path)",
       all(float(r["grad_norm_pde_raw"]) > 0 for r in g))
    a, b = rows(r0 / "f_history.csv")[1:], rows(v0 / "f_history.csv")[1:]
    same = len(a) == len(b) and all(float(x["data_loss"]) == float(y["data_loss_normalized"])
                                    and float(x["bc_loss"]) == float(y["bc_loss_physical"]) for x, y in zip(a, b))
    ok("data and bc losses identical to the reference run with w_pde 0", same, f"{len(a)} updates compared")
    ok("final checkpoint reload equals memory weights", res["final_checkpoint_equals_memory_weights"] is True)
    ok("network moved (weight shift > 0)", res["network_relative_weight_shift_vs_pretrained_computed"] > 0)
    # overwrite refusal
    rc = run([py, str(HERE / "darcy_pe_v2.py"), "--output_dir", str(v0), "--w_pde", "0", "--freeze_f",
              "--reference_run_json", str(ref_json)] + base, work / "v2_again.log")
    ok("refuses to overwrite a non-empty output directory", rc != 0)
    # Step 1A guard rails
    rc = run([py, str(HERE / "darcy_pe_v2.py"), "--output_dir", str(work / "v2_bad"), "--plan_step", "1A",
              "--w_pde", "0.01", "--freeze_f", "--reference_run_json", str(ref_json)] + base, work / "v2_bad.log")
    ok("plan_step 1A rejects w_pde != 0", rc != 0)
    return v0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--work_dir", required=True)
    ns = ap.parse_args()
    work = Path(ns.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    test_stats()
    test_training(ns.data_path, work)
    print("ALL CHECKS PASSED")

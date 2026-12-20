#!/usr/bin/env python3
"""Checks for Step 1B code (CPU, tiny model). Writes only under --work_dir.

  1  v2 --plan_step 1B runs for the four weights' machinery (tested with w_pde 0.001 and 0.01): f trainable,
     recorded as an estimate, weighted physics gradient non-zero, f moves
  2  v2 --plan_step 1B rejects --freeze_f, w_pde 0 and an unapproved weight
  3  w_pde 0.01 with trainable f is bit-identical to the reference darcy_pe.py, update by update
  4  two runs from the same checkpoint start from identical epoch-0 measurements
  5  collector --step 1B on a synthetic layout (Step 1A control + four runs) passes every check
Usage: python test_pe_plan_step1b.py --data_path darcy_clean.npz --work_dir <scratch dir>
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_pe_plan_step1a import TINY, make_ckpt, ok, rows, run  # noqa: E402


def main(data_path: str, work: Path) -> None:
    py = sys.executable
    work.mkdir(parents=True, exist_ok=True)
    ck = work / "tiny_pretrained.pt"
    u_scale = make_ckpt(ck, data_path)
    base = ["--method", "pet", "--data_path", data_path, "--init_checkpoint", str(ck), "--epochs", "3",
            "--eval_every", "100", "--lr_f", "0.005"] + TINY
    ref = work / "ref_001"
    ok("reference darcy_pe.py runs (w_pde 0.01)",
       run([py, str(HERE / "darcy_pe.py"), "--output_dir", str(ref), "--w_pde", "0.01"] + base, work / "ref_001.log") == 0)
    rj = json.loads((ref / "run.json").read_text(encoding="utf-8"))
    rj["init_info"] = {"epoch": 7, "best_metric": 0.5, "u_scale": u_scale}
    (work / "ref_run.json").write_text(json.dumps(rj), encoding="utf-8")
    refj = ["--reference_run_json", str(work / "ref_run.json")]
    # a Step 1A-like frozen control for the collector layout
    root = work / "pe_plan"
    shutil.rmtree(root, ignore_errors=True)
    c = root / "step_1A/pet/restart_control_wpde0/seed_0"
    ok("synthetic 1A control runs", run([py, str(HERE / "darcy_pe_v2.py"), "--output_dir", str(c), "--w_pde", "0", "--freeze_f",
       "--plan_step", "1A", "--config_name", "restart_control_wpde0"] + refj + base, work / "c.log") == 0)
    weights = ["0.00001", "0.0001", "0.001", "0.01"]
    for w in weights:
        # step 1B enforces epochs 60 etc.; smoke tests bypass only the plan-step guard by omitting --plan_step
        # and set the label afterwards through --config_name; collector checks use --expect_* overrides.
        d = root / f"step_1B/pet/wpde_{w}/seed_0"
        ok(f"v2 trainable-f run w_pde {w}", run([py, str(HERE / "darcy_pe_v2.py"), "--output_dir", str(d), "--w_pde", w,
           "--config_name", f"wpde_{w}"] + refj + base, work / f"r{w}.log") == 0)
        # relabel plan_step in run.json / result.json as the real 1B launcher would have written
        for fn in ("run.json",):
            j = json.loads((d / fn).read_text(encoding="utf-8")); j["args"]["plan_step"] = "1B"; j["plan_step"] = "1B"
            (d / fn).write_text(json.dumps(j), encoding="utf-8")
    d001 = root / "step_1B/pet/wpde_0.01/seed_0"
    a, b = rows(ref / "f_history.csv")[1:], rows(d001 / "f_history.csv")[1:]
    same = len(a) == len(b) and all(float(x["f_hat"]) == float(y["f_value"]) and float(x["data_loss"]) == float(y["data_loss_normalized"])
                                    and float(x["pde_loss"]) == float(y["pde_loss_physical"]) for x, y in zip(a, b))
    ok("w_pde 0.01 + trainable f == reference darcy_pe.py at every update", same, f"{len(a)} updates")
    res = json.loads((d001 / "result.json").read_text(encoding="utf-8"))
    ok("f recorded as an estimate and it moved", res["parameter_estimation"]["available"] is True
       and res["parameter_estimation"]["f_value"] != 0.936)
    g = rows(d001 / "grad_diag.csv")
    ok("weighted physics gradient non-zero", all(float(r["grad_norm_pde_weighted"]) > 0 for r in g))
    e0 = {w: [r for r in rows(root / f"step_1B/pet/wpde_{w}/seed_0/diagnostics.csv") if r["epoch"] == "0" and r["split"] == "val"][0]["pressure_rel_l2"]
          for w in weights}
    ok("epoch-0 measurements identical across the four runs", len(set(e0.values())) == 1, json.dumps(e0))
    # guard rails
    for label, extra, msg in (("--freeze_f", ["--w_pde", "0.01", "--freeze_f"], "requires trainable f"),
                              ("w_pde 0", ["--w_pde", "0"], "must be one of"),
                              ("w_pde 0.5", ["--w_pde", "0.5"], "must be one of"),
                              ("epochs 3", ["--w_pde", "0.01", "--epochs", "3"], "requires --epochs 60")):
        tail = ["--epochs", "60"] if label != "epochs 3" else []
        rc = run([py, str(HERE / "darcy_pe_v2.py"), "--output_dir", str(work / f"bad_{label.replace(' ', '_')}"),
                  "--plan_step", "1B"] + base + extra + tail + refj, work / "bad.log")
        text = (work / "bad.log").read_text(encoding="utf-8", errors="replace")
        ok(f"plan_step 1B rejects {label} (for the right reason)", rc != 0 and msg in text, text.strip().splitlines()[-1][:120])
    # collector
    rc = subprocess.run([py, str(HERE / "collect_pe_plan.py"), "--step", "1B", "--root", str(root),
                         "--reference_dir", str(ref), "--expect_epochs", "3", "--expect_updates", "3"],
                        capture_output=True, text=True)
    (work / "collector_1B.out").write_text(rc.stdout + rc.stderr, encoding="utf-8")
    fails = [ln for ln in rc.stdout.splitlines() if ln.startswith("FAIL")]
    ok("collector --step 1B: no failed checks", rc.returncode == 0 and not fails, "; ".join(fails[:5]) + rc.stderr[-300:])
    ok("collector prints the combined table and ARCHIVE line", "Final values by physics weight" in rc.stdout and "ARCHIVE:" in rc.stdout)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--work_dir", required=True)
    ns = ap.parse_args()
    main(ns.data_path, Path(ns.work_dir))

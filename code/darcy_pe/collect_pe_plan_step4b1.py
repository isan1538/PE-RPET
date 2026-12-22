#!/usr/bin/env python3
"""Validate the Step 4B-1 calibration output (completeness, matching, finiteness, identities) and pack it.
No checkpoint and no dataset goes into the archive. --no_archive: validate only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent / "runs_new" / "pe_plan"
FILES = ("calibration_config.json", "status.json", "calibration_per_batch.csv", "calibration_summary.csv", "gradient_ratios.csv",
         "candidate_weights.csv", "candidate_weights_summary.csv", "candidate_weights_shared.csv", "matched_reference_weights.csv",
         "matched_reference_summary.csv", "gradient_cosines.csv", "source_gradients.csv", "correction_diagnostics.csv",
         "formulation_equivalence.csv", "verification.csv", "checkpoint_matching.json", "precision_comparison.csv",
         "commands.txt", "raw_results_table.md")


def read(p):
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", default=str(ROOT / "step_4B1" / "calibration"))
    p.add_argument("--archive_dir", default=str(ROOT / "_collected"))
    p.add_argument("--no_archive", action="store_true")
    p.add_argument("--smoke", action="store_true", help="test only: stand-in model, fewer batches")
    a = p.parse_args(argv)
    d = Path(a.dir)
    log, fails = [], []

    def check(name, ok):
        log.append(f"{'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            fails.append(name)

    for f in FILES:
        check(f"file present: {f}", (d / f).is_file())
    if not fails:
        status = json.loads((d / "status.json").read_text())
        check("status complete (not verify-only)", status["state"] == "complete" and not status.get("verify_only"))
        cfg = json.loads((d / "calibration_config.json").read_text())
        check("no optimizer updates", cfg["training"] is False and cfg["optimizer_updates"] == 0)
        check("test split not read", cfg["splits_used"]["test"] == "not read")
        if not a.smoke:
            check("at least 16 batches", cfg["n_batches"] >= 16)
            check("real model (no stand-in)", cfg["tiny_stand_in"] is False)
            check("run on GPU", bool(cfg["environment"].get("gpu_name")))
        for f in ("verification.csv", "formulation_equivalence.csv"):
            rows = read(d / f)
            check(f"{f}: no FAIL ({sum(r['status'] == 'PASS' for r in rows)} PASS)", all(r["status"] != "FAIL" for r in rows))
        eq = read(d / "formulation_equivalence.csv")
        for item in ("A", "B", "C", "K", "M", "N", "Q"):
            check(f"item {item} present in the checkpoint checks", any(r["stage"].startswith(item) or (item == "C" and r["stage"] == "C") for r in eq))
        per = read(d / "calibration_per_batch.csv")
        expected = cfg["n_batches"] * len(cfg["modes"]) * 2 * 3 * len(cfg["f_init"])
        check(f"per-batch rows complete ({len(per)} of {expected})", len(per) == expected)
        check("all six configurations present", {r["config"] for r in per} == set("ABCDEF"))
        check("all gradients finite", all(r["all_finite"] == "True" for r in per))
        check("all losses and gradient norms finite", all(math.isfinite(float(r[k])) for r in per for k in ("gnorm_obs", "gnorm_physics", "loss_physics_total")))
        check("same observation gradient for every formulation and f_init of one batch",
              all(len({x["gnorm_obs"] for x in per if (x["mode"], x["batch"], x["arch"]) == key}) == 1
                  for key in {(r["mode"], r["batch"], r["arch"]) for r in per}))
        corr = read(d / "correction_diagnostics.csv")
        check("correction identity sum_k B_k C_k (float32 physics) <= 1e-4", all(float(r["sum_B_C_relative"]) <= 1e-4 for r in corr))
        check("precision rows present", len(read(d / "precision_comparison.csv")) > 0)
        m = json.loads((d / "checkpoint_matching.json").read_text())["architectures"]
        check("PET and R-PET share backbone weights and predictions",
              m["pet"]["backbone_sha256"] == m["rpet"]["backbone_sha256"] and m["pet"]["prediction_sha256_val01"] == m["rpet"]["prediction_sha256_val01"])

    log.append(f"checks failed: {len(fails)}")
    (d / "validation.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    manifest = {str(f.relative_to(d)).replace("\\", "/"): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(d.rglob("*")) if f.is_file() and f.name != "manifest.json"}
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("\n".join(log))
    if not a.no_archive:
        Path(a.archive_dir).mkdir(parents=True, exist_ok=True)
        arc = Path(a.archive_dir) / f"pe_plan_step_4B1_{platform.node()}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.tar.gz"
        with tarfile.open(arc, "x:gz") as tar:
            tar.add(d, arcname="step_4B1_calibration", filter=lambda t: None if t.name.endswith((".pt", ".npz")) else t)
        print(f"ARCHIVE: {arc}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

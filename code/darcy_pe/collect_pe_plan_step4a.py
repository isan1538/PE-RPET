#!/usr/bin/env python3
"""Check the Step 4A diagnostic output and pack it for review. Read-only on the runs; writes results_table.md,
validation.txt, manifest.json into the output directory and one tar.gz into runs_new/pe_plan/_collected/."""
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
FILES = ("spec_config.json", "status.json", "test_functions.csv", "family_denominator_share.csv", "verification.csv",
         "ground_truth_checks.csv", "models.csv", "reproduction.csv", "model_summary.csv", "per_testfunction.csv",
         "per_field.csv", "coverage_matched.csv", "correction_weak.csv")
N_MODELS, SPLITS = 12, ("train", "val")


def read(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diag_dir", default=str(ROOT / "step_4A" / "diagnostic"))
    p.add_argument("--archive_dir", default=str(ROOT / "_collected"))
    p.add_argument("--smoke", action="store_true", help="test only: skip the reproduction requirement")
    a = p.parse_args(argv)
    d = Path(a.diag_dir)
    log, fails = [], []

    def check(name, ok):
        log.append(f"{'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            fails.append(name)

    need = [f for f in FILES if not (a.smoke and f == "reproduction.csv")]
    for f in need:
        check(f"file present: {f}", (d / f).is_file())
    if not fails:
        check("status complete (not verify-only)", (lambda s: s["state"] == "complete" and not s.get("verify_only"))(json.loads((d / "status.json").read_text())))
        cfg = json.loads((d / "spec_config.json").read_text())
        check("test split never read", cfg["test_split_read"] is False and cfg["splits"] == list(SPLITS))
        if not a.smoke:
            check("no --limit used", cfg["limit"] == 0)
        for f in ("verification.csv", "ground_truth_checks.csv"):
            rows = read(d / f)
            check(f"{f}: no FAIL ({sum(r['status'] == 'PASS' for r in rows)} PASS)", all(r["status"] != "FAIL" for r in rows))
        models = read(d / "models.csv")
        check(f"{N_MODELS} frozen models", len(models) == N_MODELS)
        summary = read(d / "model_summary.csv")
        have = {(r["model"], r["split"]) for r in summary}
        for name in ["true_pressure"] + [m["model"] for m in models]:
            for s in SPLITS:
                check(f"summary rows for {name}/{s}", (name, s) in have)
                check(f"A values saved for {name}/{s}", (d / "A_values" / f"{name}_{s}.npz").is_file())
        core = [r for r in summary if r["estimator"] != "weak_interface_free" and r["estimator"] != "s3_interface_free"]
        check("all source estimates finite (interface-free subsets may be empty)", all(math.isfinite(float(r["f_mean"])) for r in core))
        check("46 valid test functions", all(r["valid"] == "True" for r in read(d / "per_testfunction.csv")))
        corr = read(d / "correction_weak.csv")
        check("D7 identity on frozen corrections <= 1e-10", bool(corr) and all(float(r["d7_identity_max_rel"]) <= 1e-10 for r in corr))
        if not a.smoke:
            rep = read(d / "reproduction.csv")
            check(f"reproduction of saved values: {len(rep)} rows, no FAIL", bool(rep) and all(r["status"] == "PASS" for r in rep))
            check("every model has a reproduction row", {r["model"] for r in rep} == {m["model"] for m in models})

        lines = ["# Step 4A raw results (copied from the CSV files; no ranking, no interpretation)", "",
                 "## Family share of the combined least-squares denominator (geometry only)", "", "| family | n | share |", "|---|---|---|"]
        lines += [f"| {r['family']} | {r['n_functions']} | {float(r['share_of_combined_denominator']):.6f} |" for r in read(d / "family_denominator_share.csv")]
        cols = ["strong_all", "strong_nojump", "weak_G", "weak_L35", "weak_L20", "weak_all", "s3_all"]
        for s in SPLITS:
            lines += ["", f"## Source estimate, mean over fields ({s}); true nominal source = 1", "",
                      "| model | pressure rel L2 | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
            for name in ["true_pressure"] + [m["model"] for m in models]:
                r = {x["estimator"]: x for x in summary if x["model"] == name and x["split"] == s}
                pe = r["strong_all"]["pressure_rel_l2_mean"]
                lines.append(f"| {name} | {float(pe):.6f} | " if pe else f"| {name} | n/a | ")
                lines[-1] += " | ".join(f"{float(r[c]['f_mean']):.6f}" for c in cols) + " |"
        (d / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    log.append(f"checks failed: {len(fails)}")
    (d / "validation.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    manifest = {str(f.relative_to(d)).replace("\\", "/"): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(d.rglob("*")) if f.is_file() and f.name != "manifest.json"}
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    Path(a.archive_dir).mkdir(parents=True, exist_ok=True)
    arc = Path(a.archive_dir) / f"pe_plan_step_4A_{platform.node()}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.tar.gz"
    with tarfile.open(arc, "x:gz") as tar:
        tar.add(d, arcname="step_4A_diagnostic", filter=lambda t: None if "A_values" in t.name else t)
    print("\n".join(log))
    print(f"ARCHIVE: {arc}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

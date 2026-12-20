#!/usr/bin/env python3
"""Collect one PE-RPET plan step into a small archive for review (no weights, no data, no secrets).

Usage (from code/darcy_pe on the GPU host):
  python collect_pe_plan.py --step 1A
Writes runs_new/pe_plan/_collected/pe_plan_step_1A_<host>_<UTC time>.tar.gz and prints a copyable
table plus the validation result. Only extensions .json .csv .txt .log .md .sh .py are archived.

Validation covers completeness, configuration, numerical validity and execution status only. It does
not interpret results. Missing values are reported as missing, never filled in.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
KEEP = {".json", ".csv", ".txt", ".log", ".md", ".sh", ".py"}
SECRET = re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|password\s*[:=]|api[_-]?key\s*[:=])",
                    re.I)
# expected runs: (method, config, seed)
PLAN = {"1A": {"runs": [("pet", "restart_control_wpde0", 0)], "epochs": 60, "updates": 6180,
               "eval_epochs": {0, 1, 3, 6, 60}}}
REF_DIR = ROOT / "runs_new" / "darcy_pe" / "goodstart" / "pet_f0.936_s0"
RUN_FILES = ["run.json", "result.json", "status.json", "command.txt", "f_history.csv", "history.csv",
             "diagnostics.csv", "grad_diag.csv"]
CODE_FILES = ["darcy_pe.py", "darcy_pe_v2.py", "pe_plan_common.py", "pe_plan_preflight.py",
              "run_pe_plan_step1a.sh", "collect_pe_plan.py", "test_pe_plan_step1a.py"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sh(cmd, cwd=None) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {exc}"


def nonfinite_in_json(text: str) -> int:
    bad = []
    json.loads(text, parse_constant=lambda c: bad.append(c))
    return len(bad)


def nonfinite_in_csv(text: str) -> int:
    n = 0
    for row in csv.reader(io.StringIO(text)):
        for cell in row:
            if cell.strip().lower() in ("nan", "inf", "-inf", "infinity", "-infinity"):
                n += 1
    return n


def fmt(x, nd=6):
    if x is None or x == "":
        return "missing"
    try:
        return f"{float(x):.{nd}g}"
    except (TypeError, ValueError):
        return str(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="1A")
    ap.add_argument("--root", default=str(ROOT / "runs_new" / "pe_plan"))
    ap.add_argument("--out_dir", default="")
    a = ap.parse_args()
    if a.step not in PLAN:
        raise SystemExit(f"collector is defined for steps {sorted(PLAN)} only (later steps are not built yet)")
    plan = PLAN[a.step]
    step_dir = Path(a.root) / f"step_{a.step}"
    out_dir = Path(a.out_dir) if a.out_dir else Path(a.root) / "_collected"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = f"pe_plan_step_{a.step}_{platform.node()}_{stamp}"
    files: dict[str, bytes] = {}      # archive path -> bytes
    warnings: list[str] = []
    checks: list[tuple[str, bool, str]] = []

    def add(arc: str, path: Path) -> bool:
        if path.suffix.lower() not in KEEP or not path.exists():
            return False
        data = path.read_bytes()
        if path.suffix.lower() != ".csv" or len(data) < 5_000_000:
            txt = data.decode("utf-8", errors="replace")
            if SECRET.search(txt):
                warnings.append(f"excluded (looks like it contains a secret): {path}")
                return False
        files[f"{name}/{arc}"] = data
        return True

    def check(label: str, ok: bool, detail: str = "") -> None:
        checks.append((label, bool(ok), detail))

    summary_rows, tables = [], []
    for method, config, seed in plan["runs"]:
        rid = f"{method}/{config}/seed_{seed}"
        rdir = step_dir / method / config / f"seed_{seed}"
        present = rdir.exists()
        check(f"[{rid}] run directory exists", present, str(rdir))
        if not present:
            continue
        for f in RUN_FILES:
            ok = add(f"runs/{rid}/{f}", rdir / f)
            check(f"[{rid}] file present: {f}", ok)
        stp = json.loads((rdir / "status.json").read_text(encoding="utf-8")) if (rdir / "status.json").exists() else {}
        check(f"[{rid}] status complete", stp.get("state") == "complete", f"state={stp.get('state')}")
        if (rdir / "result.json").exists() and (rdir / "run.json").exists():
            res = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
            run = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
            for f in RUN_FILES:
                p = rdir / f
                if p.exists():
                    txt = p.read_text(encoding="utf-8", errors="replace")
                    n = nonfinite_in_json(txt) if p.suffix == ".json" else (nonfinite_in_csv(txt) if p.suffix == ".csv" else 0)
                    check(f"[{rid}] no NaN/inf in {f}", n == 0, f"{n} found" if n else "")
            args = run["args"]
            want = {"method": "pet", "w_pde": 0.0, "freeze_f": True, "exclude_jump_cells": False, "f_init": 0.936,
                    "seed": seed, "lr": 5e-5, "epochs": plan["epochs"], "plan_step": a.step,
                    "w_bc": 1.0, "w_data": 1.0, "batch_size": 4, "grad_accum": 2}
            for k, v in want.items():
                check(f"[{rid}] config {k} == {v}", args.get(k) == v, f"got {args.get(k)}")
            diffs = (run.get("comparison_with_reference_run_json") or {}).get("differences", {})
            check(f"[{rid}] reference run.json compared", run.get("comparison_with_reference_run_json") is not None)
            check(f"[{rid}] updates == {plan['updates']}", res.get("updates") == plan["updates"], f"got {res.get('updates')}")
            check(f"[{rid}] evaluation epochs include {sorted(plan['eval_epochs'])}",
                  plan["eval_epochs"] <= set(res.get("evaluation_epochs", [])))
            pe = res.get("parameter_estimation", {})
            check(f"[{rid}] f bitwise unchanged", pe.get("f_bitwise_unchanged") is True)
            check(f"[{rid}] parameter estimation marked unavailable", pe.get("available") is False)
            z = res.get("zero_physics_gradient_check", {})
            check(f"[{rid}] zero physics gradient (max |g_total - g_data+bc| == 0)",
                  z.get("max_over_evaluations_of_max_abs_grad_diff_total_vs_data_bc") == 0.0,
                  json.dumps(z))
            check(f"[{rid}] reloaded checkpoint equals training weights", res.get("final_checkpoint_equals_memory_weights") is True)
            check(f"[{rid}] checkpoint sha256 recorded", bool(run.get("init_checkpoint_sha256")), run.get("init_checkpoint_sha256", ""))
            check(f"[{rid}] data sha256 recorded", bool(run.get("data_sha256")), run.get("data_sha256", ""))
            dirty = run.get("git", {}).get("dirty_files", [])
            if dirty:
                warnings.append(f"[{rid}] git working tree was not clean when the run started: {dirty}")
            if diffs:
                warnings.append(f"[{rid}] differences from the reference run.json (recorded, allowed): "
                                f"{json.dumps(diffs)}")
            # per-run summary row (saved fields only; no derived judgement)
            fin = res["final_checkpoint_diagnostics_computed"]
            row = {"step": a.step, "method": method, "config": config, "seed": seed, "status": stp.get("state"),
                   "updates": res.get("updates"), "epochs_run": res.get("epochs_run"),
                   "f_value_fixed_not_estimate": pe.get("f_value"), "f_estimation_available": pe.get("available"),
                   "f_bitwise_unchanged": pe.get("f_bitwise_unchanged"),
                   "weight_shift_rel_vs_pretrained_computed": res.get("network_relative_weight_shift_vs_pretrained_computed"),
                   "train_seconds_incl_evals": res.get("train_seconds_including_evals"), "eval_seconds": res.get("eval_seconds"),
                   "peak_gpu_memory_gb": res.get("peak_memory_gb"), "git_commit": run.get("git", {}).get("commit"),
                   "init_checkpoint_sha256": run.get("init_checkpoint_sha256"), "data_sha256": run.get("data_sha256")}
            for split in ("val", "test", "train_subset", "train_full"):
                for k in ("pressure_rel_l2", "pressure_unobserved_rel_l2", "pressure_rmse_interface", "pressure_rmse_away",
                          "mean_Lu_all", "mean_Lu_active", "resid_mse_at_f_all", "resid_mse_at_f_active",
                          "true_mean_Lu_all", "true_resid_mse_at_f_all"):
                    row[f"final_{split}_{k}"] = fin[split].get(k)
            summary_rows.append(row)
            # per-evaluation table (diagnostics.csv + grad_diag.csv), raw
            d = list(csv.DictReader((rdir / "diagnostics.csv").open(encoding="utf-8")))
            g = {r["epoch"]: r for r in csv.DictReader((rdir / "grad_diag.csv").open(encoding="utf-8"))}
            val = {r["epoch"]: r for r in d if r["split"] == "val"}
            trn = {r["epoch"]: r for r in d if r["split"] == "train_subset"}
            lines = [f"### {rid}  (physical pressure units; f fixed at {fmt(pe.get('f_value'))}, NOT an estimate)",
                     "| epoch | val rel L2 | val unobs rel L2 | train-subset rel L2 | val rmse interface | val rmse away | "
                     "val mean L_h(u) all | val resid MSE all | true mean L_h(u) all | grad_norm data (w) | grad_norm physics raw | grad_norm physics (w) |",
                     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for ep in sorted(val, key=int):
                v, t, gg = val[ep], trn.get(ep, {}), g.get(ep, {})
                lines.append(f"| {ep} | {fmt(v['pressure_rel_l2'])} | {fmt(v['pressure_unobserved_rel_l2'])} | "
                             f"{fmt(t.get('pressure_rel_l2'))} | {fmt(v['pressure_rmse_interface'])} | {fmt(v['pressure_rmse_away'])} | "
                             f"{fmt(v['mean_Lu_all'])} | {fmt(v['resid_mse_at_f_all'])} | {fmt(v['true_mean_Lu_all'])} | "
                             f"{fmt(gg.get('grad_norm_data_weighted'))} | {fmt(gg.get('grad_norm_pde_raw'))} | "
                             f"{fmt(gg.get('grad_norm_pde_weighted'))} |")
            lines.append("")
            lines.append(f"Final (reloaded final.pt): val rel L2 {fmt(fin['val']['pressure_rel_l2'])}, test rel L2 "
                         f"{fmt(fin['test']['pressure_rel_l2'])}, train-subset {fmt(fin['train_subset']['pressure_rel_l2'])}, "
                         f"train-full {fmt(fin['train_full']['pressure_rel_l2'])}.")
            tables.append("\n".join(lines))
    # launcher outputs, reference run, code
    for p in sorted((step_dir / "_launch").glob("*")) if (step_dir / "_launch").exists() else []:
        add(f"launch/{p.name}", p)
    for f in ("run.json", "result.json", "history.csv", "f_history.csv"):
        add(f"reference_goodstart_pet_f0.936_s0/{f}", REF_DIR / f)
    for f in CODE_FILES:
        add(f"code_snapshot/{f}", HERE / f)
    code_hashes = {f: sha256_file(HERE / f) for f in CODE_FILES if (HERE / f).exists()}
    git = {"commit": sh(["git", "rev-parse", "HEAD"], ROOT), "branch": sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], ROOT),
           "remote": sh(["git", "remote", "-v"], ROOT), "status": sh(["git", "status", "--porcelain"], ROOT).splitlines()}
    env = {"host": platform.node(), "python": sys.version, "platform": platform.platform(),
           "nvidia_smi": sh(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv"])}
    for run_json in step_dir.glob("*/*/seed_*/run.json"):
        try:
            env["torch_in_run"] = json.loads(run_json.read_text(encoding="utf-8"))["environment"]
        except Exception:  # noqa: BLE001
            pass

    # summary csv, table, validation, manifest
    if summary_rows:
        buf = io.StringIO()
        cols = list(summary_rows[0].keys())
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
    manifest = {"archive": name, "step": a.step, "created_utc": stamp, "git": git, "environment": env,
                "expected_runs": [f"{m}/{c}/seed_{s}" for m, c, s in plan["runs"]], "checks_failed": n_fail,
                "warnings": warnings, "code_sha256": code_hashes,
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

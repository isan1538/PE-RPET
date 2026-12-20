#!/usr/bin/env python3
"""Collect one PE-RPET plan step into a small archive for review (no weights, no data, no secrets).

Usage (from code/darcy_pe on the GPU host, standard library only):
  python collect_pe_plan.py --step 1A
  python collect_pe_plan.py --step 1B      # four sweep runs + the Step 1A run as zero-weight reference
Writes runs_new/pe_plan/_collected/pe_plan_step_<ID>_<host>_<UTC time>.tar.gz and prints the validation
list and copyable tables. Only extensions .json .csv .txt .log .md .sh .py are archived.

Validation covers completeness, configuration, numerical validity and execution status only. It does not
interpret results, rank configurations or choose anything. Missing values are reported as missing.
Computed comparisons (epoch-0 equality across runs, agreement with the goodstart reference) are labeled.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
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
REF_DIR = ROOT / "runs_new" / "darcy_pe" / "goodstart" / "pet_f0.936_s0"
RUN_FILES = ["run.json", "result.json", "status.json", "command.txt", "f_history.csv", "history.csv",
             "diagnostics.csv", "grad_diag.csv"]
CODE_FILES = ["darcy_pe.py", "darcy_pe_v2.py", "pe_plan_common.py", "pe_plan_preflight.py",
              "run_pe_plan_step1a.sh", "run_pe_plan_step1b.sh", "collect_pe_plan.py",
              "test_pe_plan_step1a.py", "test_pe_plan_step1b.py"]
EVAL_EPOCHS = {0, 1, 3, 6, 60}
R1A = {"step": "1A", "method": "pet", "config": "restart_control_wpde0", "seed": 0, "w_pde": 0.0, "frozen": True,
       "role": "zero-weight reference (Step 1A, f frozen)"}


def r1b(w: str) -> dict:
    return {"step": "1B", "method": "pet", "config": f"wpde_{w}", "seed": 0, "w_pde": float(w), "frozen": False,
            "role": "sweep (f trainable)"}


PLAN = {"1A": {"runs": [R1A]},
        "1B": {"runs": [R1A] + [r1b(w) for w in ("0.00001", "0.0001", "0.001", "0.01")]}}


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
    return sum(1 for row in csv.reader(io.StringIO(text)) for cell in row
               if cell.strip().lower() in ("nan", "inf", "-inf", "infinity", "-infinity"))


def fmt(x, nd=6):
    if x is None or x == "":
        return "missing"
    try:
        return f"{float(x):.{nd}g}"
    except (TypeError, ValueError):
        return str(x)


def read_csv(p: Path) -> list[dict]:
    return list(csv.DictReader(p.open(encoding="utf-8")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="1A")
    ap.add_argument("--root", default=str(ROOT / "runs_new" / "pe_plan"))
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--reference_dir", default=str(REF_DIR), help="goodstart run folder (run.json, history.csv)")
    ap.add_argument("--expect_epochs", type=int, default=60, help="smoke tests only")
    ap.add_argument("--expect_updates", type=int, default=6180, help="smoke tests only")
    a = ap.parse_args()
    if a.step not in PLAN:
        raise SystemExit(f"collector is defined for steps {sorted(PLAN)} only (later steps are not built yet)")
    ref_dir = Path(a.reference_dir)
    eval_epochs = {e for e in (0, 1, 3, 6) if e <= a.expect_epochs} | {a.expect_epochs}   # full run: 0,1,3,6,60
    root = Path(a.root)
    out_dir = Path(a.out_dir) if a.out_dir else root / "_collected"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = f"pe_plan_step_{a.step}_{platform.node()}_{stamp}"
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
    for spec in PLAN[a.step]["runs"]:
        method, config, seed = spec["method"], spec["config"], spec["seed"]
        rid = f"step_{spec['step']}/{method}/{config}/seed_{seed}"
        rdir = root / f"step_{spec['step']}" / method / config / f"seed_{seed}"
        tag = f"[{config}]"
        present = rdir.exists()
        check(f"{tag} run directory exists", present, str(rdir))
        if not present:
            continue
        for f in RUN_FILES:
            check(f"{tag} file present: {f}", add(f"runs/{rid}/{f}", rdir / f))
        stp = json.loads((rdir / "status.json").read_text(encoding="utf-8")) if (rdir / "status.json").exists() else {}
        check(f"{tag} status complete", stp.get("state") == "complete", f"state={stp.get('state')}")
        if not ((rdir / "result.json").exists() and (rdir / "run.json").exists()):
            continue
        res = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
        run = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        for f in RUN_FILES:
            p = rdir / f
            if p.exists():
                txt = p.read_text(encoding="utf-8", errors="replace")
                n = nonfinite_in_json(txt) if p.suffix == ".json" else (nonfinite_in_csv(txt) if p.suffix == ".csv" else 0)
                check(f"{tag} no NaN/inf in {f}", n == 0, f"{n} found" if n else "")
        args = run["args"]
        want = {"method": "pet", "w_pde": spec["w_pde"], "freeze_f": spec["frozen"], "exclude_jump_cells": False,
                "f_init": 0.936, "seed": seed, "lr": 5e-5, "lr_f": 0.005, "epochs": a.expect_epochs,
                "plan_step": spec["step"], "w_bc": 1.0, "w_data": 1.0, "batch_size": 4, "grad_accum": 2,
                "pde_batch_size": 2 if a.expect_epochs == 60 else args.get("pde_batch_size"), "n_obs": 1000 if a.expect_epochs == 60 else args.get("n_obs"),
                "sensor_seed": 123 if a.expect_epochs == 60 else args.get("sensor_seed")}
        for k, v in want.items():
            check(f"{tag} config {k} == {v}", args.get(k) == v, f"got {args.get(k)}")
        cmp_ref = run.get("comparison_with_reference_run_json")
        check(f"{tag} reference run.json compared", cmp_ref is not None)
        if cmp_ref:
            warnings.append(f"{tag} differences from the goodstart run.json (recorded; allowed set): "
                            f"{sorted(cmp_ref['differences'])}")
        check(f"{tag} updates == {a.expect_updates}", res.get("updates") == a.expect_updates, f"got {res.get('updates')}")
        check(f"{tag} evaluation epochs include {sorted(eval_epochs)}", eval_epochs <= set(res.get("evaluation_epochs", [])))
        pe = res.get("parameter_estimation", {})
        if spec["frozen"]:
            check(f"{tag} f bitwise unchanged", pe.get("f_bitwise_unchanged") is True)
            check(f"{tag} parameter estimation marked unavailable", pe.get("available") is False)
            z = res.get("zero_physics_gradient_check", {})
            check(f"{tag} zero physics gradient (max |g_total - g_data+bc| == 0)",
                  z.get("max_over_evaluations_of_max_abs_grad_diff_total_vs_data_bc") == 0.0, json.dumps(z))
        else:
            check(f"{tag} f trainable and recorded as an estimate", pe.get("available") is True)
            gr = read_csv(rdir / "grad_diag.csv")
            check(f"{tag} weighted physics gradient non-zero at every evaluation",
                  all(float(r["grad_norm_pde_weighted"]) > 0 for r in gr))
            fh = read_csv(rdir / "f_history.csv")
            check(f"{tag} f history has {a.expect_updates} updates logged (every 10 + last)",
                  int(fh[-1]["update"]) == a.expect_updates, f"last update {fh[-1]['update']}")
        check(f"{tag} reloaded checkpoint equals training weights", res.get("final_checkpoint_equals_memory_weights") is True)
        check(f"{tag} checkpoint sha256 recorded", bool(run.get("init_checkpoint_sha256")))
        check(f"{tag} data sha256 recorded", bool(run.get("data_sha256")))
        dirty = run.get("git", {}).get("dirty_files", [])
        if dirty:
            warnings.append(f"{tag} git working tree was not clean when the run started: {dirty}")
        loaded[config] = {"spec": spec, "run": run, "res": res, "dir": rdir}

        fin = res["final_checkpoint_diagnostics_computed"]
        row = {"step": spec["step"], "method": method, "config": config, "seed": seed, "role": spec["role"],
               "w_pde": spec["w_pde"], "status": stp.get("state"), "updates": res.get("updates"),
               "epochs_run": res.get("epochs_run"), "f_initial": 0.936, "f_final": pe.get("f_value"),
               "f_is_estimate": pe.get("available"), "f_abs_diff_vs_nominal_1": pe.get("abs_diff_vs_nominal_f1"),
               "f_pct_diff_vs_nominal_1": pe.get("pct_diff_vs_nominal_f1"),
               "weight_shift_rel_vs_pretrained_computed": res.get("network_relative_weight_shift_vs_pretrained_computed"),
               "train_seconds_incl_evals": res.get("train_seconds_including_evals"), "eval_seconds": res.get("eval_seconds"),
               "peak_gpu_memory_gb": res.get("peak_memory_gb"), "git_commit": run.get("git", {}).get("commit"),
               "init_checkpoint_sha256": run.get("init_checkpoint_sha256"), "data_sha256": run.get("data_sha256")}
        for split in ("val", "test", "train_subset", "train_full"):
            for k in ("pressure_rel_l2", "pressure_unobserved_rel_l2", "pressure_rmse_interface", "pressure_rmse_away",
                      "mean_Lu_all", "mean_Lu_active", "resid_mse_at_f_all", "resid_mse_at_f_active",
                      "true_mean_Lu_all", "true_resid_mse_at_f_all"):
                row[f"final_{split}_{k}"] = fin[split].get(k)
        gr = {r["epoch"]: r for r in read_csv(rdir / "grad_diag.csv")}
        for ep in ("0", str(a.expect_epochs)):
            for k in ("grad_norm_data_weighted", "grad_norm_bc_weighted", "grad_norm_pde_raw", "grad_norm_pde_weighted",
                      "cosine_data_bc_vs_pde"):
                row[f"epoch{ep}_{k}"] = gr.get(ep, {}).get(k)
        summary_rows.append(row)

        d = read_csv(rdir / "diagnostics.csv")
        val = {r["epoch"]: r for r in d if r["split"] == "val"}
        trn = {r["epoch"]: r for r in d if r["split"] == "train_subset"}
        lines = [f"### {config}  (w_pde {spec['w_pde']}, {'f FROZEN at 0.936, not an estimate' if spec['frozen'] else 'f trainable from 0.936'}; "
                 "physical pressure units)",
                 "| epoch | f | val rel L2 | val unobs rel L2 | train-subset rel L2 | val rmse interface | val rmse away | "
                 "val mean L_h(u) all | val resid MSE all | true mean L_h(u) all | grad_norm data (w) | grad_norm physics raw | grad_norm physics (w) |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for ep in sorted(val, key=int):
            v, t, g = val[ep], trn.get(ep, {}), gr.get(ep, {})
            lines.append(f"| {ep} | {fmt(v['f_used'])} | {fmt(v['pressure_rel_l2'])} | {fmt(v['pressure_unobserved_rel_l2'])} | "
                         f"{fmt(t.get('pressure_rel_l2'))} | {fmt(v['pressure_rmse_interface'])} | {fmt(v['pressure_rmse_away'])} | "
                         f"{fmt(v['mean_Lu_all'])} | {fmt(v['resid_mse_at_f_all'])} | {fmt(v['true_mean_Lu_all'])} | "
                         f"{fmt(g.get('grad_norm_data_weighted'))} | {fmt(g.get('grad_norm_pde_raw'))} | "
                         f"{fmt(g.get('grad_norm_pde_weighted'))} |")
        lines.append("")
        lines.append(f"Final (reloaded final.pt): val rel L2 {fmt(fin['val']['pressure_rel_l2'])}, test "
                     f"{fmt(fin['test']['pressure_rel_l2'])}, train-subset {fmt(fin['train_subset']['pressure_rel_l2'])}, "
                     f"train-full {fmt(fin['train_full']['pressure_rel_l2'])}; f final {fmt(pe.get('f_value'))}.")
        tables.append("\n".join(lines))

    # ---- cross-run checks (computed, labeled) -------------------------------------------------------
    if len(loaded) > 1:
        e0 = {c: {sp: [r for r in read_csv(v["dir"] / "diagnostics.csv") if r["epoch"] == "0" and r["split"] == sp][0]["pressure_rel_l2"]
                  for sp in ("val", "train_subset")} for c, v in loaded.items()}
        for sp in ("val", "train_subset"):
            vals = {c: e0[c][sp] for c in e0}
            check(f"[cross-run, computed] epoch-0 {sp} pressure rel L2 identical in all runs (same starting weights)",
                  len(set(vals.values())) == 1, json.dumps(vals))
        shas = {c: v["run"].get("init_checkpoint_sha256") for c, v in loaded.items()}
        check("[cross-run] same pretrained checkpoint sha256 in all runs", len(set(shas.values())) == 1, json.dumps(shas))
        dshas = {c: v["run"].get("data_sha256") for c, v in loaded.items()}
        check("[cross-run] same data sha256 in all runs", len(set(dshas.values())) == 1)
    if a.step == "1B" and "wpde_0.01" in loaded and (ref_dir / "history.csv").exists():
        mine = read_csv(loaded["wpde_0.01"]["dir"] / "history.csv")
        theirs = read_csv(ref_dir / "history.csv")
        refrun = json.loads((ref_dir / "run.json").read_text(encoding="utf-8"))["args"]
        cur = loaded["wpde_0.01"]["run"]["args"]
        differ = sorted(k for k in refrun if k in cur and cur[k] != refrun[k])
        check("[w_pde 0.01 vs goodstart, computed] arguments identical except output_dir (and data/checkpoint paths)",
              set(differ) <= {"output_dir", "data_path", "init_checkpoint", "gpu", "num_workers"}, f"differ: {differ}")
        lines = ["### w_pde 0.01 (Step 1B) vs goodstart reference, epoch means of the first epochs "
                 "(computed comparison; the reference evaluated through DataLoaders at epoch 5, so exact agreement "
                 "is only expected before that)",
                 "| epoch | f (1B) | f (goodstart) | data loss rel diff | bc loss rel diff | physics loss rel diff |",
                 "|---|---|---|---|---|---|"]
        for m, r in zip(mine[:6], theirs[:6]):
            def rd(x, y):
                x, y = float(x), float(y)
                return abs(x - y) / (abs(y) + 1e-300)
            lines.append(f"| {m['epoch']} | {fmt(m['f_value'])} | {fmt(r['f_hat'])} | "
                         f"{fmt(rd(m['data_loss_normalized_raw'], r['data_loss']))} | "
                         f"{fmt(rd(m['bc_loss_physical_raw'], r['bc_loss']))} | "
                         f"{fmt(rd(m['pde_loss_physical_raw'], r['pde_loss']))} |")
        tables.append("\n".join(lines))
        for f in ("run.json", "result.json", "history.csv", "f_history.csv"):
            add(f"reference_goodstart_pet_f0.936_s0/{f}", ref_dir / f)
    # ---- combined raw table, ordered by weight (no ranking) ----------------------------------------
    if len(summary_rows) > 1:
        rows = sorted(summary_rows, key=lambda r: r["w_pde"])
        head = ("| w_pde | f final | f is estimate | |f-1| | val rel L2 | test rel L2 | train-full rel L2 | val mean L_h(u) | "
                "val resid MSE (all cells) | true mean L_h(u) | " + f"last-epoch ({a.expect_epochs}) grad physics (w) | grad data (w) |")
        tl = ["### Final values by physics weight (raw saved/computed values, ordered by w_pde, no ranking)", head,
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            tl.append(f"| {r['w_pde']:g} | {fmt(r['f_final'])} | {r['f_is_estimate']} | {fmt(r['f_abs_diff_vs_nominal_1'])} | "
                      f"{fmt(r['final_val_pressure_rel_l2'])} | {fmt(r['final_test_pressure_rel_l2'])} | "
                      f"{fmt(r['final_train_full_pressure_rel_l2'])} | {fmt(r['final_val_mean_Lu_all'])} | "
                      f"{fmt(r['final_val_resid_mse_at_f_all'])} | {fmt(r['final_val_true_mean_Lu_all'])} | "
                      f"{fmt(r[f'epoch{a.expect_epochs}_grad_norm_pde_weighted'])} | "
                      f"{fmt(r[f'epoch{a.expect_epochs}_grad_norm_data_weighted'])} |")
        tables.insert(0, "\n".join(tl))

    # ---- launcher outputs, code, environment --------------------------------------------------------
    for sd in sorted({f"step_{s['step']}" for s in PLAN[a.step]["runs"]}):
        ld = root / sd / "_launch"
        for p in sorted(ld.glob("*")) if ld.exists() else []:
            add(f"launch/{sd}/{p.name}", p)
    if a.step == "1A":
        for f in ("run.json", "result.json", "history.csv", "f_history.csv"):
            add(f"reference_goodstart_pet_f0.936_s0/{f}", ref_dir / f)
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
        cols = []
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
    manifest = {"archive": name, "step": a.step, "created_utc": stamp, "git": git, "environment": env,
                "expected_runs": [f"step_{s['step']}/{s['method']}/{s['config']}/seed_{s['seed']}" for s in PLAN[a.step]["runs"]],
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

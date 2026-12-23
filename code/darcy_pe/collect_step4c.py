#!/usr/bin/env python3
"""Validate one Step 4C experiment, write raw tables, statistics and diagnostic plots, and pack the compact archive
(no checkpoints, no data files). Tables and plots only; no ranking."""
from __future__ import annotations

import argparse
import math
import platform
import shutil
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_plan_common as pc  # noqa: E402
import step4b2_train as tr  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4c_drive as drive  # noqa: E402

RUN_FILES = ("run.json", "result.json", "status.json", "history.csv", "updates.csv", "diagnostics.csv", "source_estimates.csv",
             "grad_diag.csv", "model_diag.csv", "final_per_field.csv", "final_source_estimates.csv")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
METRICS = ("learned_f", "abs_f_error", "val_pressure_rel_l2", "test_pressure_rel_l2", "val_pressure_unobserved_rel_l2",
           "val_projected_estimate", "val_weak_estimate", "val_strong_estimate")


def stats(values) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    n = len(v)
    if not n:
        return {"n": 0}
    sd = float(v.std(ddof=1)) if n > 1 else None
    half = T95.get(n - 1, 1.96) * sd / math.sqrt(n) if n > 1 else None
    mean = float(v.mean())
    return {"n": n, "mean": mean, "sample_sd": sd, "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "ci95_low": None if half is None else mean - half, "ci95_high": None if half is None else mean + half}


def extract(res: dict) -> dict:
    """One row of final values; reads Step 4C and Step 4B-2 result.json alike."""
    post, f_true = res["post_training_diagnostics"], res.get("f_true", 1.0)
    f = res["learned_source"]["f_value"]
    row = {"learned_f": f, "signed_f_error": f - f_true, "abs_f_error": abs(f - f_true), "pct_f_error": 100 * abs(f - f_true) / f_true}
    for split in ("val", "test", "train_full"):
        d = post[split]
        row.update({f"{split}_pressure_rel_l2": d["pressure_rel_l2"], f"{split}_pressure_unobserved_rel_l2": d["pressure_unobserved_rel_l2"],
                    f"{split}_strong_estimate": d["strong_full"], f"{split}_projected_estimate": d["projected_all"],
                    f"{split}_weak_estimate": d["weak_all"], f"{split}_boundary_pressure_rms": d["boundary_pressure_rms"]})
        for k, v in d.items():
            if any(x in k for x in ("corr", "residual", "_vs_", "identity", "pressure_rmse_interface")):
                row[f"{split}_{k}"] = v
    row.update(train_seconds=res.get("train_seconds_including_diagnostics"), peak_memory_gb=res.get("peak_memory_gb"))
    return row


class Report:
    def __init__(self):
        self.lines, self.failed = [], 0

    def check(self, name, ok):
        self.lines.append(f"{'PASS' if ok else 'FAIL'}  {name}")
        self.failed += not ok

    def note(self, text):
        self.lines.append(f"      {text}")


def load_runs(exp: str, base: Path, root: Path, rep: Report, seeds):
    specs = c4.matrix(exp, seeds)
    reused = {}
    if exp == "A" and (base / "reuse_manifest.json").exists():
        reused = {e["tag"]: e for e in c4.read_json(base / "reuse_manifest.json")["entries"] if e["compatible"]}
    runs, missing = [], []
    for s in specs:
        src = "step_4C"
        d = base / "runs" / s["tag"]
        if s["tag"] in reused:
            src, d = "step_4B2 (reused)", drive.ref_dir(root, s["kind"], s["f_init"])
            rep.check(f"reused {s['tag']}: result.json unchanged since the reuse check", pc.sha256_file(d / "result.json") == reused[s["tag"]]["result_sha256"])
        absent = [f for f in RUN_FILES if not (d / f).is_file()]
        if absent:
            missing.append(f"{s['tag']}: missing {absent[:3]}")
            continue
        runs.append({**s, "dir": d, "source": src, "res": c4.read_json(d / "result.json"), "run": c4.read_json(d / "run.json")})
    rep.check(f"all planned runs are present ({len(runs)}/{len(specs)})", not missing)
    for m in missing:
        rep.note(m)
    return specs, runs, missing


def validate(exp: str, runs, rep: Report, hashes):
    for r in runs:
        res, tag = r["res"], r["tag"]
        hist = c4.read_csv(r["dir"] / "history.csv")
        updates = c4.read_csv(r["dir"] / "updates.csv")
        finite = all(math.isfinite(float(x[k])) for x in updates for k in ("loss_total", "grad_norm_preclip", "f_after"))
        ok = res["status"] == "complete" and res["epochs_run"] == 60 and len(hist) == 60 and len(updates) == res["updates"] == 6180 \
            and res["w_pde"] == c4.KINDS[r["kind"]][3] and finite
        rep.check(f"{tag}: complete, 60 epochs, 6180 updates, approved weight, finite", ok)
        if r["source"] == "step_4C":
            rep.check(f"{tag}: produced by the collected code", r["run"]["identity"]["script_sha256"] == hashes)
        r["picks"] = [x.get("physics_pick_sha256") for x in hist]
        r["history"] = hist
    for seed in sorted({r["seed"] for r in runs}):
        group = [r for r in runs if r["seed"] == seed]
        for key in ("backbone_sha256_at_init", "obs_idx_sha256", "batch_order_sha256", "pretrained_sha256"):
            rep.check(f"seed {seed}: identical {key} in all runs", len({r["run"]["matched"][key] for r in group}) == 1)
        rp = [r for r in group if c4.KINDS[r["kind"]][0] == "rpet"]
        if rp:
            rep.check(f"seed {seed}: identical correction initialisation in all R-PET runs",
                      len({str(r["run"]["matched"]["correction_init_fingerprints_sha256"]) for r in rp}) == 1)
        picks = {tuple(r["picks"]) for r in group if r["picks"] and r["picks"][0]}
        if picks:
            rep.check(f"seed {seed}: identical physics-sample stream in all Step 4C runs", len(picks) == 1)


# ------------------------------------------------------------------------------------ experiment tables
def tables_a(rows, summ: Path):
    out, sens, paired = [], [], []
    keys = sorted({(r["kind"], r["f_init"]) for r in rows})
    for kind, f_init in keys:
        g = [r for r in rows if r["kind"] == kind and r["f_init"] == f_init]
        for m in METRICS:
            out.append({"kind": kind, "name": c4.KINDS[kind][4], "f_init": f_init, "metric": m, **stats([r[m] for r in g])})
    by = {(r["kind"], r["f_init"], r["seed"]): r for r in rows}
    for x, y in (("A", "B"), ("D", "E"), ("A", "D"), ("B", "E")):
        for f_init in c4.F_INITS["A"]:
            for m in ("learned_f", "abs_f_error", "val_pressure_rel_l2", "test_pressure_rel_l2"):
                diffs = {s: by[y, f_init, s][m] - by[x, f_init, s][m] for s in c4.SEEDS_A if (x, f_init, s) in by and (y, f_init, s) in by}
                paired.append({"difference": f"{y} minus {x}", "f_init": f_init, "metric": m, **{f"seed{s}": v for s, v in diffs.items()}, **stats(list(diffs.values()))})
    for kind in c4.KINDS_A:
        lo, hi = c4.F_INITS["A"]
        s_f = {s: abs(by[kind, hi, s]["learned_f"] - by[kind, lo, s]["learned_f"]) for s in c4.SEEDS_A if (kind, lo, s) in by and (kind, hi, s) in by}
        sens.append({"kind": kind, "name": c4.KINDS[kind][4], **{f"seed{s}": v for s, v in s_f.items()}, **stats(list(s_f.values()))})
    c4.write_csv(summ / "seed_statistics.csv", out)
    c4.write_csv(summ / "paired_differences.csv", paired)
    c4.write_csv(summ / "initialization_sensitivity.csv", sens)
    (summ / "statistics_notes.txt").write_text(
        "Fine-tuning seed robustness with a fixed pretrained model (not independent pretraining).\n"
        "95% interval: mean +- t(n-1) * sd / sqrt(n); assumes the seed results are independent and roughly normal.\n"
        "With n = 5 this assumption cannot be tested. The two initial values of one seed are never pooled.\n", encoding="utf-8")


def fit(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    e = y - x
    d = {"n": len(x), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())), "mape_pct": float(100 * np.abs(e / x).mean()),
         "max_relative_error_pct": float(100 * np.abs(e / x).max()), "mean_signed_bias": float(e.mean())}
    if len(x) > 1 and np.ptp(x) > 0:
        slope, inter = np.polyfit(x, y, 1)
        ss = float(((y - y.mean()) ** 2).sum())
        d.update(slope=float(slope), intercept=float(inter), r_squared=1 - float(((y - slope * x - inter) ** 2).sum()) / ss if ss > 0 else None)
    return d


def tables_b(rows, summ: Path):
    out, sens = [], []
    for kind, f_init, seed in sorted({(r["kind"], r["f_init"], r["seed"]) for r in rows}):
        g = [r for r in rows if (r["kind"], r["f_init"], r["seed"]) == (kind, f_init, seed)]
        for label, sub in (("all", g), ("f_true below 1", [r for r in g if r["f_true"] < 1]), ("f_true above 1", [r for r in g if r["f_true"] > 1])):
            if sub:
                out.append({"kind": kind, "name": c4.KINDS[kind][4], "f_init": f_init, "seed": seed, "subset": label,
                            **fit([r["f_true"] for r in sub], [r["learned_f"] for r in sub])})
    by = {(r["kind"], r["f_true"], r["f_init"], r["seed"]): r for r in rows}
    lo, hi = c4.F_INITS["B"]
    for kind, c, _, seed in [k for k in by if k[2] == lo]:
        if (kind, c, hi, seed) in by:
            d = abs(by[kind, c, hi, seed]["learned_f"] - by[kind, c, lo, seed]["learned_f"])
            sens.append({"kind": kind, "f_true": c, "seed": seed, "abs_difference_f": d, "relative_to_f_true": d / c})
    c4.write_csv(summ / "source_recovery_summary.csv", out)
    c4.write_csv(summ / "initialization_sensitivity.csv", sens)
    (summ / "statistics_notes.txt").write_text("The six source values are different problems, not random-seed replicates.\n", encoding="utf-8")


def tables_c(rows, summ: Path):
    sens = []
    by = {(r["kind"], r["epsilon"], r["f_init"], r["seed"]): r for r in rows}
    lo, hi = c4.F_INITS["C"]
    for kind, e, _, seed in [k for k in by if k[2] == lo]:
        if (kind, e, hi, seed) in by:
            sens.append({"kind": kind, "epsilon": e, "seed": seed, "abs_difference_f": abs(by[kind, e, hi, seed]["learned_f"] - by[kind, e, lo, seed]["learned_f"])})
    c4.write_csv(summ / "initialization_sensitivity.csv", sens)
    corr = [{k: v for k, v in r.items() if k in ("tag", "kind", "epsilon", "f_init", "seed") or "corr" in k or "_vs_" in k} for r in rows]
    c4.write_csv(summ / "correction_recovery.csv", corr)


# ------------------------------------------------------------------------------------ plots
def plots(exp: str, rows, runs, summ: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = summ / "plots"
    folder.mkdir(exist_ok=True)
    style = {"A": ("C0", "o"), "B": ("C1", "s"), "D": ("C2", "^"), "E": ("C3", "D"), "U": ("C4", "v")}
    xkey = {"A": "seed", "B": "f_true", "C": "epsilon"}[exp]

    def panels(name, key, ylabel, log=False, kinds=None):
        inits = c4.F_INITS[exp]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        drawn = False
        for ax, f_init in zip(axes, inits):
            for kind in kinds or sorted({r["kind"] for r in rows}):
                pts = sorted((r[xkey], r[key]) for r in rows if r["kind"] == kind and r["f_init"] == f_init and r.get(key) is not None
                             and (exp == "A" or r["seed"] == 0))
                if pts:
                    ax.plot(*zip(*pts), color=style[kind][0], marker=style[kind][1], label=c4.KINDS[kind][4], linestyle="none" if exp == "A" else "-")
                    drawn = True
            ax.set_title(f"f_init = {f_init}")
            ax.set_xlabel(xkey)
            if log:
                ax.set_yscale("log")
        axes[0].set_ylabel(ylabel)
        if drawn:
            axes[0].legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(folder / f"{name}.png", dpi=200)
        plt.close(fig)

    def sensitivity(name, group_key):
        data = c4.read_csv(summ / "initialization_sensitivity.csv") if (summ / "initialization_sensitivity.csv").exists() else []
        fig, ax = plt.subplots(figsize=(6, 4))
        for r_kind in sorted({r["kind"] for r in data}):
            if exp == "A":
                r = next(x for x in data if x["kind"] == r_kind)
                pts = [(s, float(r[f"seed{s}"])) for s in c4.SEEDS_A if r.get(f"seed{s}")]
            else:
                pts = sorted((float(x[group_key]), float(x["abs_difference_f"])) for x in data if x["kind"] == r_kind and x["seed"] == "0")
            if pts:
                ax.plot(*zip(*pts), color=style[r_kind][0], marker=style[r_kind][1], label=c4.KINDS[r_kind][4])
        ax.set_xlabel(group_key)
        ax.set_ylabel("|f(start 2) - f(start 1)|")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / f"{name}.png", dpi=200)
        plt.close(fig)

    c4.write_csv(folder / "plot_data.csv", rows)
    if not rows:
        return
    if exp == "A":
        panels("parameter_error_by_seed", "abs_f_error", "|f - 1|")
        panels("pressure_error_by_seed", "val_pressure_rel_l2", "validation pressure relative L2")
        sensitivity("initialization_sensitivity", "seed")
        st = c4.read_csv(summ / "seed_statistics.csv")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, metric in zip(axes, ("abs_f_error", "val_pressure_rel_l2")):
            sub = [r for r in st if r["metric"] == metric and r.get("mean")]
            ax.bar(range(len(sub)), [float(r["mean"]) for r in sub], yerr=[float(r["sample_sd"] or 0) for r in sub], capsize=3)
            ax.set_xticks(range(len(sub)), [f"{r['kind']} {r['f_init']}" for r in sub], rotation=60, fontsize=8)
            ax.set_title(f"{metric}: mean and standard deviation")
        fig.tight_layout()
        fig.savefig(folder / "mean_and_sd.png", dpi=200)
        plt.close(fig)
    elif exp == "B":
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, f_init in zip(axes, c4.F_INITS["B"]):
            ax.plot([0, 3.2], [0, 3.2], "k--", linewidth=1, label="y = x")
            for kind in c4.KINDS_B:
                pts = sorted((r["f_true"], r["learned_f"]) for r in rows if r["kind"] == kind and r["f_init"] == f_init and r["seed"] == 0)
                if pts:
                    ax.plot(*zip(*pts), color=style[kind][0], marker=style[kind][1], linestyle="none", label=c4.KINDS[kind][4])
            ax.set_title(f"f_init = {f_init}")
            ax.set_xlabel("true source")
            ax.set_ylabel("estimated source")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / "estimated_vs_true.png", dpi=200)
        plt.close(fig)
        panels("relative_error_vs_true", "pct_f_error", "relative source error (%)")
        panels("pressure_error_vs_true", "val_pressure_rel_l2", "validation pressure relative L2")
        sensitivity("initialization_sensitivity_vs_true", "f_true")
    else:
        panels("parameter_error_vs_epsilon", "abs_f_error", "|f - 1|")
        panels("pressure_error_vs_epsilon", "val_pressure_rel_l2", "validation pressure relative L2")
        panels("correction_rmse_vs_epsilon", "val_applied_vs_true_term_rmse", "correction RMSE (val)", kinds=("U", "E"))
        panels("correction_correlation_vs_epsilon", "val_applied_vs_true_term_pearson", "spatial correlation (val)", kinds=("U", "E"))
        panels("residual_before_correction", "val_known_residual_mse", "mean square of L_h u - f", log=True)
        panels("residual_after_correction", "val_corrected_residual_mse", "mean square of L_h u - f + delta", log=True, kinds=("U", "E"))
        correction_maps(runs, folder, plt)


def correction_maps(runs, folder: Path, plt):
    """Predetermined fields (val 0; test 0, 1, 2). One colour scale per figure."""
    maps = {(r["kind"], r["epsilon"], r["f_init"]): np.load(r["dir"] / "correction_maps.npz") for r in runs
            if r["seed"] == 0 and (r["dir"] / "correction_maps.npz").exists()}
    for f_init in c4.F_INITS["C"]:
        for split, ids in c4.MAP_SAMPLES.items():
            for i in ids:
                keys = [(e, k) for e in c4.EPSILONS_C for k in ("U", "E") if (k, e, f_init) in maps]
                if not keys:
                    continue
                vmax = max(np.abs(maps[k, e, f_init][f"{split}{i}_{n}"]).max() for e, k in keys for n in ("target", "learned_applied")) or 1.0
                fig, axes = plt.subplots(len(c4.EPSILONS_C), 5, figsize=(14, 11), squeeze=False)
                for ax in axes.ravel():
                    ax.axis("off")
                for row, e in enumerate(c4.EPSILONS_C):
                    cells = []
                    for k in ("U", "E"):
                        if (k, e, f_init) in maps:
                            z = maps[k, e, f_init]
                            t, d = z[f"{split}{i}_target"], z[f"{split}{i}_learned_applied"]
                            if not cells:
                                cells.append((0, "true -eps q", t))
                            off = 1 if k == "U" else 3
                            cells += [(off, f"{k} learned", d), (off + 1, f"{k} error", d - t)]
                    for col, title, field in cells:
                        im = axes[row, col].imshow(field.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                        axes[row, col].set_title(f"eps={e:g}  {title}", fontsize=8)
                fig.colorbar(im, ax=axes, shrink=0.6)
                fig.savefig(folder / f"correction_maps_{split}{i}_f{f_init}.png", dpi=150)
                plt.close(fig)


def main(exp: str, argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", default=str(c4.exp_dir(exp)))
    p.add_argument("--runs_root", default=str(c4.ROOT))
    p.add_argument("--archive_dir", default=str(c4.ROOT / "_collected"))
    p.add_argument("--seeds", default="")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--no_archive", action="store_true")
    p.add_argument("--smoke", action="store_true", help="test only")
    a = p.parse_args(argv)
    base, root = Path(a.dir), Path(a.runs_root)
    summ = base / "summary"
    summ.mkdir(parents=True, exist_ok=True)
    rep = Report()
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
    specs, runs, missing = load_runs(exp, base, root, rep, seeds)
    hashes = c4.code_hashes()
    status = base / "verify" / "status.json"
    v = c4.read_json(status) if status.exists() else {}
    rep.check("verification passed with the collected code", v.get("state") == "passed" and v.get("script_sha256") == hashes)
    if not a.smoke:
        validate(exp, runs, rep, hashes)
    if exp != "A":
        rep.check("frozen pretrained baseline present", (base / "baseline" / "frozen_summary.csv").is_file())
    rows = [{"tag": r["tag"], "kind": r["kind"], "name": c4.KINDS[r["kind"]][4], "f_init": r["f_init"], "seed": r["seed"], "f_true": r["f_true"],
             "epsilon": r["epsilon"], "source": r["source"], **extract(r["res"])} for r in runs]
    c4.write_csv(summ / "individual_runs.csv", rows)
    histories, grads, est = [], [], []
    for r in runs:
        key = {k: r[k] for k in ("tag", "kind", "f_init", "seed", "f_true", "epsilon")}
        histories += [{**key, **x} for x in c4.read_csv(r["dir"] / "history.csv")]
        grads += [{**key, **x} for x in c4.read_csv(r["dir"] / "grad_diag.csv")]
        est += [{**key, **x} for x in c4.read_csv(r["dir"] / "final_source_estimates.csv")]
    c4.write_csv(summ / "source_trajectories_and_histories.csv", histories)
    c4.write_csv(summ / "gradient_diagnostics.csv", grads)
    c4.write_csv(summ / "source_estimates_final.csv", est)
    c4.write_csv(summ / "runtime.csv", [{k: r[k] for k in ("tag", "source", "train_seconds", "peak_memory_gb")} for r in rows])
    if rows:
        {"A": tables_a, "B": tables_b, "C": tables_c}[exp](rows, summ)
    try:
        plots(exp, rows, runs, summ)
    except Exception as exc:  # noqa: BLE001 - tables stay usable; the validation reports it
        rep.check(f"plots written ({exc!r})", False)
    if (base / "failed_runs.csv").exists():
        shutil.copy2(base / "failed_runs.csv", summ / "failed_runs.csv")
        rep.note("failed_runs.csv lists launcher failures (kept even if a later attempt succeeded)")

    snap = summ / "code_snapshot"
    snap.mkdir(exist_ok=True)
    scripts = list(c4.CODE) + [f"run_step4c_{exp.lower()}.sh", "run_step4c_common.sh", "step4c_drive.py", "collect_step4c.py", f"collect_step4c_{exp.lower()}.py"]
    for name in scripts:
        if (HERE / name).exists():
            shutil.copy2(HERE / name, snap / name)
    manifest = {"created": time.strftime("%F %T"), "host": platform.node(), "experiment": exp, "partial": a.partial, "validation_failed": rep.failed,
                "git": pc.git_info(HERE), "script_sha256": hashes,
                "environment": runs[0]["run"]["environment"] if runs else None,
                "identities": {r["tag"]: {"data_sha256": r["run"]["identity"]["data_sha256"], "pretrained_sha256": r["run"]["identity"]["pretrained_sha256"],
                                          "command": r["run"]["command"]} for r in runs}}
    rep.lines.append(f"checks failed: {rep.failed}")
    (summ / "validation.txt").write_text("\n".join(rep.lines) + "\n", encoding="utf-8")
    files = [f for sub in ("summary", "baseline", "verify", "_launch") for f in (base / sub).rglob("*") if f.is_file() and "replay" not in f.parts]
    files += [f for f in (base / "reuse_manifest.json", base / "failed_runs.csv") if f.exists()]
    for r in runs:
        files += [f for f in r["dir"].iterdir() if f.suffix in (".json", ".csv", ".npz", ".txt")]
    if exp == "C":
        files += [f for f in (base / "generated_data").glob("*") if f.suffix in (".json", ".csv")]
    name = lambda f: str(f.relative_to(root)) if f.is_relative_to(root) else str(Path(f"step_4C_{exp}") / f.relative_to(base))  # noqa: E731
    manifest["files"] = {name(f).replace("\\", "/"): pc.sha256_file(f) for f in files if f.name != "manifest.json" or f.parent != summ}
    tr.atomic_json(summ / "manifest.json", manifest)
    print((summ / "validation.txt").read_text(encoding="utf-8").strip().splitlines()[-1])
    if rep.failed and not a.partial:
        print(f"validation FAILED; see {summ / 'validation.txt'} (use --partial to pack what exists)")
    if not a.no_archive and (not rep.failed or a.partial):
        Path(a.archive_dir).mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        path = Path(a.archive_dir) / f"pe_plan_step_4C_{exp}_{platform.node()}_{stamp}.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            for f in sorted(set(files + [summ / "manifest.json"])):
                tar.add(f, arcname=name(f).replace("\\", "/"))
        print(f"archive: {path}  ({path.stat().st_size / 1e6:.1f} MB)")
    return 1 if rep.failed and not a.partial else 0

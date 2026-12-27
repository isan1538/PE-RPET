#!/usr/bin/env python3
"""Validate one Step 4D stage, write raw tables and plots, and pack the compact archive (no checkpoints, no data).
Tables and plots only: no ranking, no selection.   python collect_step4d.py --stage N [--partial]"""
from __future__ import annotations

import argparse
import math
import os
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
import step4d_common as d  # noqa: E402
import step4d_drive as drive  # noqa: E402

SPLIT_KEYS = ("pressure_rel_l2", "pressure_unobserved_rel_l2", "pressure_common_heldout_rel_l2", "boundary_pressure_rms", "pressure_rmse_interface",
              "strong_full", "projected_all", "weak_all")


class Report:
    def __init__(self):
        self.lines, self.failed = [], 0

    def check(self, name, ok):
        self.lines.append(f"{'PASS' if ok else 'FAIL'}  {name}")
        self.failed += not ok

    def note(self, text):
        self.lines.append(f"      {text}")


def extract(res: dict, splits) -> dict:
    """Flat final values; reads Step 4D and Step 4C result.json."""
    f = res["learned_source"]["f_value"]
    row = {"learned_f": f, "signed_f_error": f - 1.0, "abs_f_error": abs(f - 1.0), "pct_f_error": 100 * abs(f - 1.0)}
    for split in splits:
        x = res["post_training_diagnostics"].get(split)
        if x is None:
            continue
        for k, v in x.items():
            if k in SPLIT_KEYS or any(t in k for t in ("corr", "residual", "rmse_dist", "target", "expected")):
                key = k.replace("applied_vs_true_term", "corr_vs_true").replace("truepressure_corr_vs_true", "corr_truepressure_vs_true")
                row[f"{split}_{key}"] = v
    row.update(train_seconds=res.get("train_seconds_including_diagnostics"), peak_memory_gb=res.get("peak_memory_gb"))
    return row


def read_grad(folder: Path) -> dict:
    rows = c4.read_csv(folder / "grad_diag.csv") if (folder / "grad_diag.csv").exists() else []
    last = max((int(r["epoch"]) for r in rows), default=None)
    out = {}
    for epoch, tag in ((0, "init"), (last, "final")):
        sel = [r for r in rows if epoch is not None and int(r["epoch"]) == epoch and r["mode"] == "eval"]
        for k in ("R_weighted", "cosine_obs_physics", "gnorm_obs", "gnorm_physics_weighted", "gnorm_equation_physics_weighted",
                  "gnorm_coefficients_physics_weighted", "dL_dlogf_weighted"):
            vals = [float(r[k]) for r in sel if r.get(k) not in (None, "")]
            out[f"{tag}_{k}"] = float(np.mean(vals)) if vals else None
    return out


def load_joint(a, base: Path, rep: Report):
    specs = d.matrix(a.stage)
    reused = {}
    for p in sorted(base.glob("reused_runs_part*.csv")):
        reused.update({r["tag"]: r for r in c4.read_csv(p)})
    runs, missing = [], []
    for s in specs:
        folder, source = base / "runs" / s["tag"], f"step_4D_{a.stage}"
        if not (folder / "result.json").exists() and s["tag"] in reused:
            folder = Path(reused[s["tag"]]["source"])
            source = f"reused from {folder.parent.parent.name}"
            rep.check(f"reused {s['tag']}: result.json unchanged since it was accepted", (folder / "result.json").exists()
                      and pc.sha256_file(folder / "result.json") == reused[s["tag"]]["result_sha256"])
        if not (folder / "result.json").exists():
            missing.append(s["tag"])
            continue
        runs.append({**s, "dir": folder, "source": source, "res": c4.read_json(folder / "result.json"), "run": c4.read_json(folder / "run.json")})
    rep.check(f"all planned runs are present ({len(runs)}/{len(specs)})", not missing or a.partial)
    for m in missing:
        rep.note(f"missing {m}")
    for r in runs:
        res = r["res"]
        hist = c4.read_csv(r["dir"] / "history.csv")
        finite = all(math.isfinite(float(x["loss_total"])) for x in c4.read_csv(r["dir"] / "updates.csv"))
        rep.check(f"{r['tag']}: complete, 60 epochs, 6180 updates, finite", a.tiny or (res["status"] == "complete" and res["epochs_run"] == 60
                  and len(hist) == 60 and res["updates"] == 6180 and finite))
        if r["source"] == f"step_4D_{a.stage}":
            rep.check(f"{r['tag']}: produced by the collected code", r["run"]["identity"]["script_sha256"] == d.code_hashes())
    for key in ("backbone_sha256_at_init", "batch_order_sha256", "pretrained_sha256"):
        rep.check(f"identical {key} in all runs", len({r["run"]["matched"][key] for r in runs}) <= 1)
    for n in sorted({r["n_obs"] for r in runs}):
        rep.check(f"n_obs={n}: identical sensors in all runs", len({r["run"]["matched"]["obs_idx_sha256"] for r in runs if r["n_obs"] == n}) <= 1)
    return specs, runs


def load_oracle(a, base: Path, rep: Report):
    specs = drive.specs_for(2)
    runs, missing = [], []
    for s in specs:
        folder = base / "runs" / s["tag"]
        if not (folder / "result.json").exists():
            missing.append(s["tag"])
            continue
        res = c4.read_json(folder / "result.json")
        rep.check(f"{s['tag']}: pressure network and source frozen", res["frozen_network_sha256_before"] == res["frozen_network_sha256_after"]
                  and res["network_updates"] == 0 and res["source_updates"] == 0)
        rep.check(f"{s['tag']}: complete", a.tiny or (res["epochs_run"] == 60 and res["correction_updates"] == 6180))
        runs.append({**s, "dir": folder, "source": "step_4D_2", "res": res, "run": c4.read_json(folder / "run.json")})
    rep.check(f"all planned runs are present ({len(runs)}/{len(specs)})", not missing or a.partial)
    for key in ("correction_init_fingerprints_sha256", "batch_order_sha256"):
        rep.check(f"identical {key} in all runs", len({str(r["run"][key]) for r in runs}) <= 1)
    return specs, runs


def sensitivity(rows) -> list[dict]:
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("model", "mech", "epsilon", "n_obs", "w_pde", "w_reg"))
        groups.setdefault(key, {})[r["f_init"]] = r
    out = []
    for key, g in groups.items():
        if len(g) == 2:
            lo, hi = (g[k] for k in sorted(g))
            out.append({**dict(zip(("model", "mech", "epsilon", "n_obs", "w_pde", "w_reg"), key)), "learned_f_start_low": lo["learned_f"],
                        "learned_f_start_high": hi["learned_f"], "initialization_sensitivity": abs(hi["learned_f"] - lo["learned_f"])})
    return out


# ------------------------------------------------------------------------------------ plots
def map_grid(path: Path, panels, title: str):
    """panels: list of (label, 2-D array, group). Arrays of the same group share one colour range."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not panels:
        return
    cols = min(4, len(panels))
    rows = math.ceil(len(panels) / cols)
    scale = {}
    for _, v, g in panels:
        scale[g] = max(scale.get(g, 0.0), float(np.abs(v).max()))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.0 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (label, v, g) in zip(axes.flat, panels):
        im = ax.imshow(v.T, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-scale[g] or -1, vmax=scale[g] or 1)
        ax.set_title(label, fontsize=8)
        ax.axis("on")
        ax.tick_params(labelsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def lines(path: Path, series, xlabel, ylabel, logx=False, logy=False, title=""):
    """series: {label: [(x, y), ...]}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = {k: [(x, y) for x, y in v if y is not None] for k, v in series.items()}
    if not any(series.values()):
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, pts in series.items():
        if pts:
            x, y = zip(*sorted(pts))
            ax.plot(x, y, marker="o" if len(pts) < 25 else None, markersize=3, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    if logx:
        ax.set_xscale("symlog", linthresh=1e-7) if min(x for v in series.values() for x, _ in v) <= 0 else ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plots_1(base: Path, plots: Path):
    sv = c4.read_csv(base / "singular_values.csv")
    lines(plots / "singular_value_spectrum.png", {f"{m} {f}": [(int(r["index"]), float(r["relative"])) for r in sv if r["matrix"] == m and r["family"] == f]
                                                  for m, f in sorted({(r["matrix"], r["family"]) for r in sv})}, "index", "singular value / largest", logy=True)
    fam = [r for r in c4.read_csv(base / "projection_family_comparison.csv") if r["centring"] == "original_W"]
    lines(plots / "effective_rank_vs_count.png", {"effective rank": [(int(r["functions"]), float(r["effective_rank"])) for r in fam],
                                                  "numerical rank": [(int(r["functions"]), float(r["rank"])) for r in fam]}, "test functions", "rank", logx=True)
    lines(plots / "recovery_error_vs_family.png", {"minimum-norm relative L2": [(int(r["functions"]), float(r["rel_l2"])) for r in fam],
                                                   "unobservable energy fraction": [(int(r["functions"]), 1 - float(r["observable_energy_fraction"])) for r in fam]},
          "test functions", "value", logx=True, title="eps 0.5")
    panels = []
    with np.load(base / "minimum_norm_maps.npz") as z:
        true, rec = z["true"], z["min_norm"]
        panels += [("true correction", true, "c"), ("minimum norm", rec, "c"), ("minimum norm error", rec - true, "c")]
    if (base / "learned_example_maps.npz").exists():
        with np.load(base / "learned_example_maps.npz") as z:
            for k in z.files:
                panels += [(f"learned ({k})", z[k], "c"), (f"learned error ({k})", z[k] - true, "c")]
    map_grid(plots / "correction_maps.png", panels, "eps 0.5, first stored field, one colour range")


def plots_runs(stage: int, runs, rows, plots: Path):
    ex = []
    for r in sorted(runs, key=lambda r: r["tag"]):
        keep = (stage == 2 and r["epsilon"] == 0.5) or (stage != 2 and r["f_init"] == 0.936 and r.get("epsilon") in (0.5, 0.25))
        p = r["dir"] / "correction_maps.npz"
        if not (keep and p.exists()):
            continue
        with np.load(p) as z:
            split = "test" if "test0_learned_applied" in z.files else "val"
            if f"{split}0_learned_applied" not in z.files:
                continue
            label = r["tag"].split("_seed")[0]
            got, target = z[f"{split}0_learned_applied"], z[f"{split}0_target"] if f"{split}0_target" in z.files else None
            if target is not None:
                ex.append((label, r.get("mech", "C1"), r["epsilon"], got, target))
    for mech, eps in sorted({(e[1], e[2]) for e in ex}):
        sel = [e for e in ex if (e[1], e[2]) == (mech, eps)][:11]
        map_grid(plots / f"correction_true_vs_learned_{mech}_eps{eps:.2f}.png",
                 [("true", sel[0][4], "c")] + [(label, got, "c") for label, _, _, got, _ in sel], f"{mech} eps {eps}: fixed field 0")
        map_grid(plots / f"correction_abs_error_{mech}_eps{eps:.2f}.png",
                 [(label, np.abs(got - t), "e") for label, _, _, got, t in sel], f"{mech} eps {eps}: absolute error, fixed field 0")
    if stage == 2:
        hist = {r["tag"]: [(int(x["epoch"]), float(x["corr_vs_true_pearson"])) for x in c4.read_csv(r["dir"] / "diagnostics.csv")
                           if x.get("corr_vs_true_pearson")] for r in runs if r["epsilon"] == 0.5}
        lines(plots / "correction_correlation_trajectories.png", hist, "epoch", "val Pearson correlation", title="eps 0.5")
        lines(plots / "correction_correlation_vs_epsilon.png", {f"D2-{c}": [(r["epsilon"], r.get("val_corr_vs_true_pearson")) for r in rows if r["config"] == c]
                                                               for c in "ABCDE"}, "eps", "val Pearson correlation")
        return
    lines(plots / "source_trajectories.png", {r["tag"].split("_seed")[0]: [(int(x["epoch"]), float(x["f_value"])) for x in c4.read_csv(r["dir"] / "history.csv")]
                                              for r in runs if r["epsilon"] == max(q["epsilon"] for q in runs) and r["n_obs"] == max(q["n_obs"] for q in runs)
                                              and r["w_pde"] == d.W_PDE and r["mech"] == runs[0]["mech"]}, "epoch", "learned f")
    x, logx = {3: ("epsilon", False), 4: ("w_pde", True), 5: ("n_obs", True), 6: ("epsilon", False)}[stage]
    if stage == 4 and len({r["w_reg"] for r in rows}) > 1 and len({r["w_pde"] for r in rows}) == 1:
        x = "w_reg"
    for metric, name in (("val_pressure_rel_l2", "pressure_error"), ("abs_f_error", "source_error"), ("val_corr_vs_true_pearson", "correction_correlation"),
                         ("val_corr_vs_true_rel_l2", "correction_relative_l2")):
        keys = sorted({(r["model"], r["mech"], r["f_init"]) for r in rows})
        lines(plots / f"{name}_vs_{x}.png", {f"{m} {k} f0={f}": [(r[x], r.get(metric)) for r in rows if (r["model"], r["mech"], r["f_init"]) == (m, k, f)]
                                             for m, k, f in keys}, x, metric, logx=logx)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--dir", default="")
    p.add_argument("--collected", default="")
    p.add_argument("--partial", action="store_true", help="allow missing runs (listed in validation.txt)")
    p.add_argument("--tiny", action="store_true", help="smoke test only")
    a = p.parse_args(argv)
    base = Path(a.dir) if a.dir else d.stage_dir(a.stage)
    # the two weight studies of 4D-4 keep separate tables
    summ = base / (f"summary_{os.environ['STUDY']}" if a.stage == 4 and os.environ.get("STUDY") else "summary")
    plots = summ / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    rep = Report()
    status = base / "verify" / "status.json"
    if status.exists():
        v = c4.read_json(status)
        rep.check("verification passed with the collected code", v["state"] == "passed" and (a.stage == 1 or v["script_sha256"] == d.code_hashes()))
    elif a.stage != 1:
        rep.check("verification record present", False)

    rows, runs = [], []
    if a.stage == 1:
        need = ("projection_matrix_info.json", "singular_values.csv", "rank_summary.csv", "projection_family_comparison.csv",
                "theoretical_recovery.csv", "energy_decomposition.csv", "learned_correction_decomposition.csv", "validation.txt")
        for f in need:
            rep.check(f"{f} present", (base / f).exists())
        if (base / "validation.txt").exists():
            rep.check("Step 4D-1 internal checks all passed", ", 0 FAIL" in (base / "validation.txt").read_text(encoding="utf-8").splitlines()[0])
            plots_1(base, plots)
    elif a.stage == 2:
        specs, runs = load_oracle(a, base, rep)
        for r in runs:
            row = {"tag": r["tag"], "config": r["config"], "epsilon": r["epsilon"], "correction_updates": r["res"]["correction_updates"],
                   "parameter_change_norm": r["res"]["parameter_change_norm"], "train_seconds": r["res"]["train_seconds"]}
            for split, x in r["res"]["post_training_diagnostics"].items():
                row.update({f"{split}_{k}": v for k, v in x.items()})
            rows.append(row)
    else:
        specs, runs = load_joint(a, base, rep)
        splits = ("val",) if a.stage == 4 else ("val", "test", "train_full")  # weights are never compared on test fields
        for r in runs:
            key = {k: r[k] for k in ("tag", "model", "mech", "epsilon", "f_init", "n_obs", "w_pde", "w_reg", "seed", "cond", "no_att")}
            tp = r["run"].get("trainable_parameters") or {}
            rows.append({**key, "source": r["source"], **extract(r["res"], splits), **{f"parameters_{k}": v for k, v in tp.items()},
                         "source_updates": r["res"]["updates"], **read_grad(r["dir"])})
        if rows:
            c4.write_csv(summ / "initialization_sensitivity.csv", sensitivity(rows))
    if rows:
        c4.write_csv(summ / "individual_runs.csv", rows)
        c4.write_csv(summ / "correction_recovery.csv", [{k: v for k, v in r.items() if k in ("tag", "config", "model", "mech", "epsilon", "f_init", "n_obs", "w_pde", "w_reg")
                                                         or "corr" in k} for r in rows])
    if runs:
        plots_runs(a.stage, runs, rows, plots)

    snap = summ / "code_snapshot"
    snap.mkdir(exist_ok=True)
    for f in list(HERE.glob("step4d_*.py")) + list(HERE.glob("collect_step4d*.py")) + list(HERE.glob("run_step4d_*.sh")) + [HERE / "STEP4D_design.md"]:
        if f.is_file():
            shutil.copy2(f, snap / f.name)
    (summ / "validation.txt").write_text(f"Step 4D-{a.stage} collection {time.strftime('%F %T')} on {platform.node()}: "
                                         f"{'PASSED' if not rep.failed else f'{rep.failed} FAILED CHECKS'}\n" + "\n".join(rep.lines) + "\n", encoding="utf-8")
    keep = [f for f in base.rglob("*") if f.is_file() and f.suffix not in (".pt", ".tmp", ".lock") and "_locks" not in f.parts
            and "resume" not in f.name and not (f.suffix == ".npz" and any(p.startswith("generated_data") for p in f.parts))
            and ".moved_" not in str(f) and "replay" not in f.parts]
    tr.atomic_json(summ / "manifest.json", {"stage": a.stage, "created": time.strftime("%F %T"), "host": platform.node(), "git": pc.git_info(HERE),
                                            "script_sha256": d.code_hashes(), "partial": a.partial,
                                            "files": {str(f.relative_to(base)).replace("\\", "/"): pc.sha256_file(f) for f in keep if f.name != "manifest.json" or f.parent != summ}})
    collected = Path(a.collected) if a.collected else d.ROOT / "_collected"
    collected.mkdir(parents=True, exist_ok=True)
    archive = collected / f"pe_plan_step_4D_{a.stage}_{platform.node().split('.')[0]}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for f in sorted(set(keep + [summ / "manifest.json"])):
            tar.add(f, arcname=f"step_4D_{a.stage}/{f.relative_to(base).as_posix()}")
    print(f"validation: {'PASSED' if not rep.failed else f'{rep.failed} FAILED'}  ({summ / 'validation.txt'})")
    print(f"archive: {archive}  ({archive.stat().st_size / 1e6:.1f} MB)")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

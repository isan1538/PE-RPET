#!/usr/bin/env python3
"""Validate one Step 4D-X stage, write raw tables and figures, pack the compact archive (no checkpoints, no data).
Tables and figures only: no ranking, no selection.   python collect_step4dx.py --stage 1|2|3 [--partial]"""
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
import collect_step4d as col  # noqa: E402  (Report, map_grid, lines, sensitivity helpers)
import pe_plan_common as pc  # noqa: E402
import step4b2_train as tr  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4dx_common as dx  # noqa: E402
import step4dx_drive as drive  # noqa: E402

KEY = ("tag", "arch", "cross_bias", "epsilon", "f_init", "n_obs", "split", "source")
# source values recovered after training from the frozen predicted pressure (strong / projected / weak diagnostics)
DIAGNOSTIC_SOURCES = ("strong_full", "projected_G", "projected_L35", "projected_L20", "projected_all", "weak_G", "weak_L35", "weak_L20", "weak_all")


def pick(row: dict, *tokens) -> dict:
    return {k: v for k, v in row.items() if k in KEY or k == "learned_f" or any(t in k for t in tokens)}


def read_eval(folder: Path, key: dict) -> tuple[list[dict], list[dict], dict]:
    """(one summary row per split, attention rows, map arrays)."""
    summary = c4.read_json(folder / "summary.json")
    rows = [{**key, "split": split, **values} for split, values in summary["summaries"].items()]
    attention = [{**key, **r} for r in c4.read_csv(folder / "attention.csv")]
    with np.load(folder / "maps.npz") as z:
        maps = {k: z[k] for k in z.files}
    return rows, attention, maps


def load_frozen(a, base: Path, rep, specs, subset: str):
    rows, attention, maps = [], [], {}
    import step4dx_frozen as fz
    missing = []
    for s in specs:
        tag = fz.frozen_tag(s)
        folder = base / "frozen" / tag
        if not (folder / "summary.json").exists():
            missing.append(tag)
            continue
        got = c4.read_json(folder / "summary.json")
        rep.check(f"frozen {tag}: weights unchanged, current code, complete split", got["weights_unchanged"]
                  and got["script_sha256"] == dx.code_hashes() and (a.tiny or got["limit"] == 0))
        key = {"tag": tag, "arch": s["arch"], "cross_bias": s["cross_bias"], "epsilon": s["epsilon"], "n_obs": s["n_obs"], "source": subset}
        r, at, m = read_eval(folder, key)
        rows += r
        attention += at
        maps[tag] = m
    rep.check(f"all frozen {subset} entries present ({len(specs) - len(missing)}/{len(specs)})", not missing or a.partial)
    for m in missing:
        rep.note(f"missing frozen {m}")
    return rows, attention, maps


def load_trained(a, base: Path, rep):
    subset = "all"
    if a.stage == 2 and a.subset == "pilot":
        subset = "pilot"
    specs = drive.specs_for(a.stage, subset)
    reused = {}
    for p in sorted(base.glob("reused_runs_part*.csv")):
        reused.update({r["tag"]: r for r in c4.read_csv(p)})
    rows, attention, maps, runs, missing = [], [], {}, [], []
    for s in specs:
        run, source = base / "runs" / s["tag"], f"step_4D_X{a.stage}"
        if not (run / "result.json").exists() and s["tag"] in reused:
            run = Path(reused[s["tag"]]["source"])
            source = f"reused from {run.parent.parent.name}"
            rep.check(f"reused {s['tag']}: result.json and checkpoint unchanged since accepted",
                      (run / "result.json").exists() and pc.sha256_file(run / "result.json") == reused[s["tag"]]["result_sha256"]
                      and pc.sha256_file(run / "final.pt") == reused[s["tag"]]["final_pt_sha256"])
        ev = base / "evaluations" / s["tag"]
        if not (run / "result.json").exists() or not (ev / "summary.json").exists():
            missing.append(s["tag"] + ("" if (run / "result.json").exists() else " (run)") + " (evaluation)")
            continue
        res, rec = c4.read_json(run / "result.json"), c4.read_json(run / "run.json")
        got = c4.read_json(ev / "summary.json")
        updates = c4.read_csv(run / "updates.csv")
        rep.check(f"{s['tag']}: complete, 60 epochs, 6180 updates, finite", a.tiny or (res["status"] == "complete" and res["epochs_run"] == 60
                  and res["updates"] == 6180 and all(math.isfinite(float(x["loss_total"])) for x in updates)))
        rep.check(f"{s['tag']}: evaluation matches the checkpoint and code", got["final_pt_sha256"] == res["final_pt_sha256"]
                  and got["script_sha256"] == dx.code_hashes() and (a.tiny or got["limit"] == 0))
        if source == f"step_4D_X{a.stage}":
            rep.check(f"{s['tag']}: produced by the collected code", rec["identity"]["script_sha256"] == dx.code_hashes())
            if s["cross_bias"] != "none":
                hist = c4.read_csv(run / "history.csv")
                rep.check(f"{s['tag']}: bias active in every training pass", all(x["cross_passes_with_bias"] == x["cross_passes"] for x in hist))
        key = {"tag": s["tag"], "arch": s["arch"], "cross_bias": s["cross_bias"], "epsilon": s["epsilon"], "f_init": s["f_init"],
               "n_obs": s["n_obs"], "source": source}
        r, at, m = read_eval(ev, key)
        for x in r:
            x["learned_f"] = got["learned_f"]
        rows += r
        attention += at
        maps[s["tag"]] = m
        runs.append({**s, "dir": run, "source": source, "res": res, "run": rec})
    rep.check(f"all planned runs are present and evaluated ({len(runs)}/{len(specs)})", not missing or a.partial)
    for m in missing:
        rep.note(f"missing {m}")
    for k in ("backbone_sha256_at_init", "batch_order_sha256", "pretrained_sha256"):
        rep.check(f"identical {k} in all runs", len({r["run"]["matched"][k] for r in runs}) <= 1)
    for n in sorted({r["n_obs"] for r in runs}):
        rep.check(f"n_obs={n}: identical sensors", len({r["run"]["matched"]["obs_idx_sha256"] for r in runs if r["n_obs"] == n}) <= 1)
    for group, archs in (("PET", ("XA", "XB", "XC")), ("R-PET", ("XD", "XE", "XF"))):
        prints = {str(r["run"]["matched"]["correction_init_fingerprints_sha256"]) for r in runs if r["arch"] in archs}
        rep.check(f"{group}: identical correction initialisation", len(prints) <= 1)
    return specs, runs, rows, attention, maps


def source_table(runs, rows) -> list[dict]:
    by = {(r["tag"], r["split"]): r for r in rows}
    out = []
    for r in runs:
        res = r["res"]
        upd = c4.read_csv(r["dir"] / "updates.csv")
        step = [abs(float(x["f_after"]) - float(x["f_before"])) for x in upd]
        grad = [abs(float(x["log_f_grad_weighted"])) for x in upd]
        val = by.get((r["tag"], "val"), {})
        ls = res["learned_source"]
        out.append({"tag": r["tag"], "arch": r["arch"], "epsilon": r["epsilon"], "n_obs": r["n_obs"], "f_true": 1.0, "f_initial": r["f_init"],
                    "f_learned": ls["f_value"], "abs_error": ls["abs_error"], "pct_error": ls["pct_error"], "signed_bias": ls["signed_error"],
                    "mean_abs_log_f_gradient": float(np.mean(grad)), "final_log_f_gradient": float(upd[-1]["log_f_grad_weighted"]),
                    "mean_abs_f_update": float(np.mean(step)), "total_abs_f_path": float(np.sum(step)),
                    **{f"diagnostic_source_{k}": val.get(k) for k in DIAGNOSTIC_SOURCES}})
    return out


def gradient_table(base: Path, runs) -> list[dict]:
    keys = ("R_weighted", "cosine_obs_physics", "gnorm_obs", "gnorm_physics_weighted", "gnorm_equation_physics_weighted", "dL_dlogf_weighted")
    out = []
    folders = [(p.name, p, "initial_gradients_before_training") for p in sorted((base / "initial_gradients").glob("*")) if p.is_dir()]
    folders += [(r["tag"], r["dir"], r["source"]) for r in runs]
    for tag, folder, source in folders:
        if not (folder / "grad_diag.csv").exists():
            continue
        rows = c4.read_csv(folder / "grad_diag.csv")
        for epoch in sorted({int(x["epoch"]) for x in rows}):
            sel = [x for x in rows if int(x["epoch"]) == epoch and x["mode"] == "eval"]
            vals = {}
            for k in keys:
                v = [float(x[k]) for x in sel if x.get(k) not in (None, "")]
                vals[k] = float(np.mean(v)) if v else None
            out.append({"tag": tag, "source": source, "epoch": epoch, **vals})
    return out


def figures(a, plots: Path, rows, runs, attention, maps):
    val = [r for r in rows if r["split"] == "val"]
    xkey = {1: "epsilon", 2: "epsilon", 3: "n_obs"}[a.stage]
    logx = a.stage == 3
    groups = sorted({(r["arch"], r.get("f_init")) for r in val}, key=str)
    for metric, name in (("pressure_rel_l2", "pressure_error"), ("learned_f", "source_estimate"), ("corr_vs_true_rel_l2", "correction_recovery"),
                         ("corr_vs_true_pearson", "correction_correlation"), ("inference_ms_per_field", "inference_time"),
                         ("inference_peak_memory_gb", "inference_memory")):
        col.lines(plots / f"{name}_vs_{xkey}.png",
                  {f"{arch}" + ("" if f is None else f" f0={f}"): [(r[xkey], r.get(metric)) for r in val if (r["arch"], r.get("f_init")) == (arch, f)]
                   for arch, f in groups}, xkey, metric, logx=logx)
    if attention:
        ent = {}
        for arch in sorted({r["arch"] for r in attention}):
            xs = sorted({r[xkey] for r in attention if r["arch"] == arch})
            ent[arch] = [(x, float(np.mean([float(r["entropy"]) for r in attention if r["arch"] == arch and r[xkey] == x]))) for x in xs]
        col.lines(plots / "attention_entropy_comparison.png", ent, xkey, "mean query-to-sensor entropy (nats)", logx=logx)
    if runs:
        col.lines(plots / "parameter_trajectories.png",
                  {r["tag"].split("_n")[0]: [(int(x["epoch"]), float(x["f_value"])) for x in c4.read_csv(r["dir"] / "history.csv")]
                   for r in runs if r["epsilon"] == max(q["epsilon"] for q in runs) and r["n_obs"] == max(q["n_obs"] for q in runs)},
                  "epoch", "learned f")
        col.lines(plots / "epoch_time.png",
                  {r["tag"].split("_n")[0]: [(int(x["epoch"]), float(x["seconds"])) for x in c4.read_csv(r["dir"] / "history.csv")] for r in runs},
                  "epoch", "seconds per epoch")
    attention_figures(a, plots, maps, runs)


def attention_figures(a, plots: Path, maps: dict, runs):
    """Predetermined: validation field 0, the three fixed query points, eps 0.5 (and f0 = 0.936), largest sensor count.
    One colour range per panel group, so architectures are directly comparable."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chosen = {}
    for tag, m in maps.items():
        if "_eps0.50" not in tag or (a.stage != 1 and "_f0.936" not in tag) or (a.stage != 2 and "_n1000" not in tag):
            continue
        chosen[tag[:2]] = m
    if not chosen:
        return
    archs = sorted(chosen)
    for where in ("smooth", "interface", "boundary"):
        for kind, label in (("weights", "attention weight"), ("bias", "physics bias (logit)"), ("difference", "weight minus the no-bias model")):
            values = {}
            for arch in archs:
                m = chosen[arch]
                if f"attn_val0_{where}_weights" not in m:
                    continue
                if kind == "difference":
                    base = {"XB": "XA", "XC": "XA", "XE": "XD", "XF": "XD"}.get(arch)
                    if base not in chosen:
                        continue
                    values[arch] = m[f"attn_val0_{where}_weights"] - chosen[base][f"attn_val0_{where}_weights"]
                else:
                    values[arch] = m[f"attn_val0_{where}_{kind}"]
            if not values:
                continue
            top = max(float(np.abs(v).max()) for v in values.values()) or 1.0
            fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            for arch, v in values.items():
                ax = axes[0 if arch in ("XA", "XB", "XC") else 1][{"XA": 0, "XB": 1, "XC": 2, "XD": 0, "XE": 1, "XF": 2}[arch]]
                m = chosen[arch]
                xy, q = m["attn_val0_sensor_xy"], m["attn_val0_query_xy"][("smooth", "interface", "boundary").index(where)]
                signed = kind != "weights"
                im = ax.scatter(xy[:, 0], xy[:, 1], c=v, s=7, cmap="RdBu_r" if signed else "viridis", vmin=-top if signed else 0, vmax=top)
                ax.plot(q[0], q[1], "k*", markersize=10)
                ax.set_title(f"{arch} {dx.ARCHS[arch][2]}", fontsize=8)
                ax.axis("on")
                ax.set_aspect("equal")
                ax.tick_params(labelsize=6)
                fig.colorbar(im, ax=ax, fraction=0.046)
            fig.suptitle(f"{label}, {where} query (star), validation field 0, eps 0.5, mean over heads", fontsize=10)
            fig.tight_layout()
            fig.savefig(plots / f"attention_{kind}_{where}.png", dpi=180)
            plt.close(fig)
    # correction spatial maps (R-PET architectures only)
    panels = []
    for arch in archs:
        m = chosen[arch]
        if "val0_learned_applied" in m:
            if not panels and "val0_target" in m:
                panels.append(("true correction", m["val0_target"], "c"))
            panels.append((arch, m["val0_learned_applied"], "c"))
    col.map_grid(plots / "correction_maps.png", panels, "validation field 0, eps 0.5, one colour range")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--subset", choices=["pilot", "all"], default="all")
    p.add_argument("--dir", default="")
    p.add_argument("--collected", default="")
    p.add_argument("--partial", action="store_true", help="allow missing entries (listed in validation.txt)")
    p.add_argument("--tiny", action="store_true", help="smoke test only")
    a = p.parse_args(argv)
    base = Path(a.dir) if a.dir else dx.stage_dir(a.stage)
    summ = base / ("summary_pilot" if a.stage == 2 and a.subset == "pilot" else "summary")
    plots = summ / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    rep = col.Report()
    status = base / "verify" / "status.json"
    verification = []
    if status.exists():
        v = c4.read_json(status)
        rep.check("verification passed with the collected code", v["state"] == "passed" and v["script_sha256"] == dx.code_hashes())
        verification = c4.read_csv(base / "verify" / "verification.csv")
        if a.stage >= 2:
            rep.note(f"epoch-1 replay of Step 4C-C: {'reproduced' if v.get('replay', {}).get('ok') else 'NOT reproduced (4C-C runs are not reused)'}")
    else:
        rep.check("verification record present", False)

    runs = []
    if a.stage == 1:
        rows, attention, maps = load_frozen(a, base, rep, drive.specs_for(1), "frozen")
        rep.note("at the pretrained checkpoint the corrections are zero, so XD/XE/XF predict exactly like XA/XB/XC")
    else:
        _, runs, rows, attention, maps = load_trained(a, base, rep)
        if a.stage == 3:
            frows, fatt, _ = load_frozen(a, base, rep, drive.frozen_specs(3), "frozen_baseline")
            c4.write_csv(summ / "frozen_baseline.csv", frows)
            c4.write_csv(summ / "frozen_baseline_attention.csv", fatt)

    if rows:
        c4.write_csv(summ / "model_comparison.csv", rows)
        c4.write_csv(summ / "pressure_reconstruction.csv", [pick(r, "pressure") for r in rows])
        c4.write_csv(summ / "physics_residuals.csv", [{k: v for k, v in pick(r, "residual", "projected_rmse", "projected_rel", "identity").items() if k not in DIAGNOSTIC_SOURCES} for r in rows])
        c4.write_csv(summ / "correction_recovery.csv", [pick(r, "corr", "target", "expected", "identity") for r in rows])
        c4.write_csv(summ / "computational_cost.csv",
                     [{**pick(r, "_ms_", "memory"), **next(({"train_seconds": q["res"].get("train_seconds_including_diagnostics"),
                                                             "train_peak_memory_gb": q["res"].get("peak_memory_gb"),
                                                             "median_epoch_seconds": float(np.median([float(x["seconds"]) for x in c4.read_csv(q["dir"] / "history.csv")])),
                                                             **{f"parameters_{k}": v for k, v in (q["res"].get("trainable_parameters") or {}).items()},
                                                             "parameters_added_by_cross_bias": 0}
                                                            for q in runs if q["tag"] == r["tag"]), {})} for r in rows])
    uncounted = [r["tag"] for r in runs if not r["res"].get("trainable_parameters")]
    if uncounted:
        rep.note(f"parameter counts left blank, the reused run did not record them: {', '.join(uncounted)}")
    if attention:
        c4.write_csv(summ / "cross_attention_statistics.csv", attention)
    if runs:
        src = source_table(runs, rows)
        c4.write_csv(summ / "source_estimation.csv", src)
        c4.write_csv(summ / "gradient_comparison.csv", gradient_table(base, runs))
        pairs = {}
        for r in src:
            pairs.setdefault((r["arch"], r["epsilon"], r["n_obs"]), {})[r["f_initial"]] = r["f_learned"]
        c4.write_csv(summ / "initialization_sensitivity.csv",
                     [{"arch": k[0], "epsilon": k[1], "n_obs": k[2], "f_learned_start_0.936": v[0.936], "f_learned_start_2.0": v[2.0],
                       "initialization_sensitivity": abs(v[2.0] - v[0.936])} for k, v in pairs.items() if len(v) == 2])
        history = []
        for r in runs:
            if (r["dir"] / "attention.csv").exists():
                history += [{"tag": r["tag"], "arch": r["arch"], **x} for x in c4.read_csv(r["dir"] / "attention.csv")]
        if history:
            c4.write_csv(summ / "cross_attention_training_history.csv", history)
        else:
            rep.note("no per-epoch attention history (only reused runs, which did not record it)")
    c4.write_csv(summ / "verification.csv", verification)
    figures(a, plots, rows, runs, attention, maps)

    snap = summ / "code_snapshot"
    snap.mkdir(exist_ok=True)
    for f in list(HERE.glob("step4dx_*.py")) + list(HERE.glob("collect_step4dx*.py")) + list(HERE.glob("run_step4dx_*.sh")) + [HERE / "STEP4DX_design.md"]:
        if f.is_file():
            shutil.copy2(f, snap / f.name)
    (summ / "validation.txt").write_text(f"Step 4D-X{a.stage} {'pilot ' if summ.name == 'summary_pilot' else ''}collection {time.strftime('%F %T')} on "
                                         f"{platform.node()}: {'PASSED' if not rep.failed else f'{rep.failed} FAILED CHECKS'}\n" + "\n".join(rep.lines) + "\n",
                                         encoding="utf-8")
    keep = [f for f in base.rglob("*") if f.is_file() and f.suffix not in (".pt", ".tmp", ".lock") and "_locks" not in f.parts
            and "resume" not in f.name and ".moved_" not in str(f) and not any(x.startswith("replay") for x in f.relative_to(base).parts)]
    tr.atomic_json(summ / "manifest.json", {"stage": f"4D-X{a.stage}", "subset": a.subset, "created": time.strftime("%F %T"), "host": platform.node(),
                                            "git": pc.git_info(HERE), "script_sha256": dx.code_hashes(), "partial": a.partial,
                                            "files": {f.relative_to(base).as_posix(): pc.sha256_file(f) for f in keep
                                                      if not (f.name == "manifest.json" and f.parent == summ)}})
    collected = Path(a.collected) if a.collected else c4.ROOT / "_collected"
    collected.mkdir(parents=True, exist_ok=True)
    name = f"pe_plan_step_4D_X{a.stage}_{platform.node().split('.')[0]}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.tar.gz"
    archive = collected / name
    with tarfile.open(archive, "w:gz") as tar:
        for f in sorted(set(keep + [summ / "manifest.json"])):
            tar.add(f, arcname=f"step_4D_X{a.stage}/{f.relative_to(base).as_posix()}")
    with tarfile.open(archive, "r:gz") as tar:  # the archive must be readable and complete
        complete = len(tar.getmembers()) == len(set(keep + [summ / "manifest.json"]))
    print(f"validation: {'PASSED' if not rep.failed else f'{rep.failed} FAILED'}  ({summ / 'validation.txt'})")
    print(f"archive: {archive}  ({archive.stat().st_size / 1e6:.1f} MB){'' if complete else '  INCOMPLETE'}")
    return 1 if rep.failed or not complete else 0


if __name__ == "__main__":
    raise SystemExit(main())

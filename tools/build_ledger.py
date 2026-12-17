"""Rebuild results/ledger.csv from the saved checkpoints.

    python tools/build_ledger.py

Needs torch + numpy. It also writes `run.json` (saved arguments) beside each
checkpoint and `re_history.csv` for inverse runs, so both can be read without torch.
Only the checkpoints' own contents and provenance/ are used. Nothing is retrained.
"""
import csv
import glob
import json
import os
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRUE_RE = 100.0  # Raissi cylinder wake, nu = 0.01


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def load_provenance():
    with open(os.path.join(ROOT, "provenance", "migration_manifest.csv"), encoding="utf-8") as f:
        manifest = {r["new"]: r for r in csv.DictReader(f)}
    with open(os.path.join(ROOT, "provenance", "adapt_history_RPET.json"), encoding="utf-8") as f:
        history = json.load(f)
    return manifest, history


def artifact_commit(entry, history):
    """Commit in which this exact checkpoint first appeared in the ADAPT repository."""
    origin = entry.get("original", "")
    if origin.startswith("git:"):
        commit = origin.split(":")[1]
        return next((h for h in history if h["commit"] == commit), None)
    old = origin.replace("\\", "/").split("/ADAPT/RPET/")[-1]
    return next((h for h in history if old in h["changed"]), None)


def script_for(path, args, commit):
    date = commit["date"] if commit else ""
    if "pinn0703" in path:
        return "PINNs_navier_stokes_0707.py"
    if args.get("mode") == "pinn":
        return "PINN_NS.py"
    if "/forward/" in path or "/multiseed/" in path:
        return "RPET_PE_0622.py"
    if date >= "2026-05-31T20:30":
        return "RPET_PE_0531.py"
    if args.get("estimate_Re"):
        return "RPET_NS_parameter_estimator*.py (exact file not recorded)"
    return "RPET_NS.py"


def main():
    manifest, history = load_provenance()
    paths = sorted(glob.glob(os.path.join(ROOT, "results", "**", "*.pt"), recursive=True))
    rows, seen = [], {}
    for p in paths:
        if p.endswith(("_best.pt", "_final.pt")):
            continue
        path = rel(p)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        args = ck.get("args", {}) or {}
        hist = ck.get("history", {}) or {}
        folder, stem = os.path.dirname(p), os.path.splitext(os.path.basename(p))[0]
        metrics_file = os.path.join(folder, stem + "_metrics.npy")
        metrics = ck.get("metrics")
        if os.path.exists(metrics_file):
            metrics = np.load(metrics_file, allow_pickle=True).item()
        else:
            metrics_file = p if metrics else None
        metrics = metrics or {}
        commit = artifact_commit(manifest.get(path, {}), history)
        script = script_for(path, args, commit)
        is_0707 = "pinn0703" in path
        inverse = bool(args.get("estimate_Re")) or is_0707
        steps_done = int(ck.get("step") or (hist.get("step") or [0])[-1])
        steps_asked = args.get("steps", 20000 if is_0707 else None)

        re_final = re_init = err = drift = None
        if inverse:
            trace = hist.get("Re_est", [])
            re_final = float(metrics.get("Re_est_final") or metrics.get("Re_est") or trace[-1])
            re_init = args.get("Re_init", 20.0)
            err = abs(re_final - TRUE_RE) / TRUE_RE * 100
            if len(trace) > 5:
                drift = float(trace[-1]) - float(trace[int(0.8 * (len(trace) - 1))])
            with open(os.path.join(folder, "re_history.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["step", "Re_est", "nu_est"])
                w.writerows(zip(hist["step"], trace, hist["nu_est"]))
        with open(os.path.join(folder, "run.json"), "w") as f:
            json.dump(dict(checkpoint=stem + ".pt", saved_step=steps_done, args=args or None,
                           note=None if args else "this script saved no args"), f, indent=1)

        mode = args.get("mode", "pinn0707")
        if not inverse:
            trainable = "network weights only (Re fixed)"
        elif mode == "residual":
            trainable = "Re + network + correction nets (delta, residual attention)"
        else:
            trainable = "Re + network"
        status = "complete"
        if steps_asked and steps_done < steps_asked and not is_0707:
            status = f"partial ({steps_done} of {steps_asked} steps saved)"
        key = (tuple(np.round(hist.get("loss", [])[-5:], 12)), steps_done, mode, args.get("n_train"))
        duplicate = seen.get(key, "") if hist.get("loss") else ""
        seen.setdefault(key, path)

        def m(name, digits=5):
            v = metrics.get(name)
            return "" if v is None else round(float(v), digits)

        rows.append(dict(
            run=path, kind="inverse" if inverse else "forward", status=status,
            same_run_as=duplicate, script_inferred=script,
            artifact_commit=commit["commit"] if commit else "",
            artifact_date=commit["date"] if commit else "",
            script_blob=(commit or {}).get("scripts", {}).get(script, ""),
            mode=mode, trainable=trainable, reference_Re=TRUE_RE,
            Re_initial=re_init if inverse else "",
            Re_assumed_fixed="" if inverse else args.get("Re", ""),
            Re_estimated="" if re_final is None else round(re_final, 4),
            Re_abs_error_pct="" if err is None else round(err, 3),
            Re_change_last_20pct_of_log="" if drift is None else round(drift, 4),
            n_train=args.get("n_train", 500 if "n500" in path else 100 if "n100" in path else ""),
            n_colloc=args.get("n_colloc", ""), steps=steps_done, warmup=args.get("warmup", ""),
            seed=args.get("seed", ""),
            residual_attention="" if not args else not args.get("disable_residual_attention", True),
            physics_bias="" if not args else not args.get("disable_known_physics_bias", True),
            rel_l2_u=m("rel_l2_u"), rel_l2_v=m("rel_l2_v"), rel_l2_p=m("rel_l2_p"),
            rel_l2_avg=m("rel_l2_avg"), psnr_avg=m("psnr_avg", 3),
            known_pde_residual="" if metrics.get("known_pde_residual", metrics.get("pde_residual")) is None
            else float(f"{metrics.get('known_pde_residual', metrics.get('pde_residual')):.4e}"),
            metrics_source=rel(metrics_file) if metrics_file else "",
        ))
    out = os.path.join(ROOT, "results", "ledger.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", rel(out), len(rows), "rows,", sum(r["kind"] == "inverse" for r in rows), "inverse")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Collect result.json files of a darcy_pe run folder into a table and plot f_hat(update).

Usage: python summarize_darcy_pe.py <run_folder>   ->  <run_folder>/analysis/{runs.csv,summary.md,f_history.png}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


def main(root: Path) -> None:
    rows = []
    for res in sorted(root.glob("*/result.json")):
        r = json.loads(res.read_text())
        rows.append({
            "run": res.parent.name, "method": r["method"], "seed": r["seed"], "f_init": r["f_init"],
            "f_hat": r["f_hat"], "err_pct_vs_1": r["f_err_pct_vs_nominal"],
            "f_star": r["f_star_train_all_cells"], "err_pct_vs_f_star": r["f_err_pct_vs_f_star"],
            "f_ls_pred_val": r["val"]["f_ls_from_prediction"],
            "val_rel_l2": r["val"]["relative_l2"],
            "test_rel_l2": r.get("test", {}).get("relative_l2", float("nan")),
            "val_pde_mse": r["val"]["pde_residual_mse_at_f_hat"],
            "hours": r["train_seconds"] / 3600,
        })
    if not rows:
        print(f"no result.json under {root}")
        return
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    with (out / "runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    lines = ["# Darcy source-term estimation (truth f = 1)", "",
             f"f* (least-squares f of the true training fields, same stencil) = {rows[0]['f_star']:.4f}", "",
             "| method | f_init | n | f_hat mean ± sd | err % vs 1 | val rel L2 | test rel L2 |",
             "|---|---|---|---|---|---|---|"]
    for m in sorted({r["method"] for r in rows}):
        for f0 in sorted({r["f_init"] for r in rows if r["method"] == m}):
            g = [r for r in rows if r["method"] == m and r["f_init"] == f0]
            fh = np.array([r["f_hat"] for r in g])
            lines.append(f"| {m} | {f0} | {len(g)} | {fh.mean():.4f} ± {fh.std():.4f} | "
                         f"{np.mean([r['err_pct_vs_1'] for r in g]):.2f} | "
                         f"{np.mean([r['val_rel_l2'] for r in g]):.4f} | "
                         f"{np.nanmean([r['test_rel_l2'] for r in g]):.4f} |")
    lines += ["", "Per run: `runs.csv`. sd = population standard deviation over seeds."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"pet": "tab:blue", "rpet": "tab:red"}
    for r in rows:
        h = np.genfromtxt(root / r["run"] / "f_history.csv", delimiter=",", names=True)
        ax.plot(h["update"], h["f_hat"], color=colors.get(r["method"], "k"), lw=1, alpha=0.8,
                label=r["method"].upper())
    ax.axhline(1.0, color="k", ls="--", lw=1, label="true f = 1")
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys())
    ax.set_xlabel("optimizer update"); ax.set_ylabel("estimated f")
    ax.set_title("Darcy source-term estimation: PET vs R-PET")
    fig.tight_layout(); fig.savefig(out / "f_history.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

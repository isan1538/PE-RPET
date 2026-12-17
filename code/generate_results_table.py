import os
import glob
import numpy as np
import argparse
from scipy import stats


def load_metrics(pattern):
    vals = []
    for path in sorted(glob.glob(pattern)):
        m = np.load(path, allow_pickle=True).item()
        vals.append(m)
    return vals


def arr(vals, key):
    return np.array([v[key] for v in vals], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./results_multiseed")
    ap.add_argument("--out", type=str, default="results_table.tex")
    args = ap.parse_args()

    configs = {
        "PET_certain": "pet_certain_seed*",
        "PET_uncertain": "pet_uncertain_seed*",
        "RPET_certain": "rpet_certain_seed*",
        "RPET_uncertain": "rpet_uncertain_seed*",
    }

    data = {}
    for name, pat in configs.items():
        pattern = os.path.join(args.root, pat, "ckpt_metrics.npy")
        vals = load_metrics(pattern)
        data[name] = {
            "rel_l2": arr(vals, "rel_l2_avg"),
            "psnr": arr(vals, "psnr_avg"),
            "pde": arr(vals, "corrected_pde_residual"),
        }

    print(f"{'Model':<14}{'Condition':<12}{'n':<4}{'Rel-L2 (mean±std)':<24}{'PSNR (mean±std)':<20}{'PDE (mean±std)'}")
    for name in configs:
        r = data[name]
        n = len(r["rel_l2"])
        print(f"{name.split('_')[0]:<14}{name.split('_')[1]:<12}{n:<4}"
              f"{r['rel_l2'].mean():.4f}±{r['rel_l2'].std():.4f}      "
              f"{r['psnr'].mean():.2f}±{r['psnr'].std():.2f}        "
              f"{r['pde'].mean():.4e}±{r['pde'].std():.4e}")

    print()
    ratio_summary = {}
    for model in ["PET", "RPET"]:
        cert = data[f"{model}_certain"]["rel_l2"]
        unc = data[f"{model}_uncertain"]["rel_l2"]
        n = min(len(cert), len(unc))
        ratios = unc[:n] / cert[:n]
        ratio_summary[model] = ratios
        print(f"{model} degradation ratio: mean={ratios.mean():.4f} std={ratios.std():.4f} "
              f"n={n} per-seed={ratios.round(4).tolist()}")

    pet_r = ratio_summary["PET"]
    rpet_r = ratio_summary["RPET"]
    n = min(len(pet_r), len(rpet_r))
    t_stat, p_val = stats.ttest_rel(pet_r[:n], rpet_r[:n])
    w_stat, w_p = stats.wilcoxon(pet_r[:n], rpet_r[:n])
    print(f"\nPaired t-test (PET ratio vs RPET ratio): t={t_stat:.4f}, p={p_val:.4f}")
    print(f"Wilcoxon signed-rank: W={w_stat:.4f}, p={w_p:.4f}")

    rows = []
    for name in configs:
        r = data[name]
        model, cond = name.split("_")
        rows.append((model, cond, r["rel_l2"], r["psnr"], r["pde"]))

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Multi-seed results ($n=5$) at $n_{\mathrm{train}}=500$. "
                 r"Mean$\pm$std over seeds $\{0,1,2,3,4\}$.}")
    lines.append(r"\label{tab:multiseed}")
    lines.append(r"\begin{tabular}{llccc}")
    lines.append(r"\toprule")
    lines.append(r"Model & Condition & Rel-L2 ($\downarrow$) & PSNR (dB, $\uparrow$) & PDE residual ($\downarrow$) \\")
    lines.append(r"\midrule")
    for model, cond, rel_l2, psnr, pde in rows:
        lines.append(
            f"{model} & {cond} & "
            f"{rel_l2.mean():.4f} $\\pm$ {rel_l2.std():.4f} & "
            f"{psnr.mean():.2f} $\\pm$ {psnr.std():.2f} & "
            f"{pde.mean():.2e} $\\pm$ {pde.std():.2e} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"PET & degradation ratio & \\multicolumn{{3}}{{c}}{{{pet_r.mean():.3f} $\\pm$ {pet_r.std():.3f}}} \\\\"
    )
    lines.append(
        f"R-PET & degradation ratio & \\multicolumn{{3}}{{c}}{{{rpet_r.mean():.3f} $\\pm$ {rpet_r.std():.3f}}} \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    with open(args.out, "w") as f:
        f.write("\n".join(lines))
    print(f"\nSaved LaTeX table to {args.out}")


if __name__ == "__main__":
    main()

import os
import glob
import numpy as np
import argparse


def load_metrics(pattern):
    vals = []
    for path in sorted(glob.glob(pattern)):
        m = np.load(path, allow_pickle=True).item()
        vals.append(m)
    return vals


def summarize(vals, key):
    arr = np.array([v[key] for v in vals], dtype=float)
    return arr.mean(), arr.std(), arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./results_multiseed")
    args = ap.parse_args()

    configs = {
        "PET_certain": "pet_certain_seed*",
        "PET_uncertain": "pet_uncertain_seed*",
        "RPET_certain": "rpet_certain_seed*",
        "RPET_uncertain": "rpet_uncertain_seed*",
    }

    results = {}
    for name, pat in configs.items():
        pattern = os.path.join(args.root, pat, "ckpt_metrics.npy")
        vals = load_metrics(pattern)
        if len(vals) == 0:
            print(f"{name}: no results found for pattern {pattern}")
            continue
        rel_l2_mean, rel_l2_std, rel_l2_arr = summarize(vals, "rel_l2_avg")
        psnr_mean, psnr_std, _ = summarize(vals, "psnr_avg")
        pde_key = "corrected_pde_residual"
        pde_mean, pde_std, _ = summarize(vals, pde_key)
        results[name] = {
            "n": len(vals),
            "rel_l2_mean": rel_l2_mean,
            "rel_l2_std": rel_l2_std,
            "rel_l2_arr": rel_l2_arr,
            "psnr_mean": psnr_mean,
            "psnr_std": psnr_std,
            "pde_mean": pde_mean,
            "pde_std": pde_std,
        }
        print(f"{name} (n={len(vals)}): "
              f"Rel-L2={rel_l2_mean:.6f}±{rel_l2_std:.6f} | "
              f"PSNR={psnr_mean:.2f}±{psnr_std:.2f} dB | "
              f"PDE={pde_mean:.4e}±{pde_std:.4e}")

    print()
    for model in ["PET", "RPET"]:
        cname, uname = f"{model}_certain", f"{model}_uncertain"
        if cname not in results or uname not in results:
            continue
        cert_arr = results[cname]["rel_l2_arr"]
        unc_arr = results[uname]["rel_l2_arr"]
        n = min(len(cert_arr), len(unc_arr))
        ratios = unc_arr[:n] / cert_arr[:n]
        print(f"{model} degradation ratio (uncertain/certain): "
              f"mean={ratios.mean():.4f}, std={ratios.std():.4f}, "
              f"per-seed={ratios.round(4).tolist()}")


if __name__ == "__main__":
    main()

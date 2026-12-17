"""Plot the estimated Reynolds number from an R-PET final output checkpoint (.pt).

Usage:
    python plot_re_estimate.py path/to/final_output.pt --true_re 100 --U 1.0 --D 1.0

The script is defensive about checkpoint layout. It looks for, in order:
  1. A training history of Re estimates:        're_history', 'Re_history'
  2. A history of nu (or log_nu) estimates:     'nu_history', 'log_nu_history'
     -> converted to Re via Re = U * D / nu
  3. A single learned parameter in the model state dict: 'log_nu' or 'nu'
     -> plotted as a single point with the true value for reference.

If none are found it prints the checkpoint keys so you can see what is inside.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().ravel()
    return np.asarray(x).ravel()


def search_key(d, candidates):
    """Case-insensitive search for the first matching key in a (possibly nested) dict."""
    if not isinstance(d, dict):
        return None
    lower = {k.lower(): k for k in d.keys() if isinstance(k, str)}
    for c in candidates:
        if c.lower() in lower:
            return d[lower[c.lower()]]
    # one level of nesting (e.g. ckpt['history']['re'])
    for v in d.values():
        if isinstance(v, dict):
            hit = search_key(v, candidates)
            if hit is not None:
                return hit
    return None


def extract_re_curve(ckpt, U, D):
    """Return (re_array, steps_or_None, label) or (None, None, None)."""
    # Preferred: the training history dict, e.g. ckpt['history']['Re_est']
    hist = None
    for key in ckpt:
        if isinstance(key, str) and key.lower() in ("history", "hist", "log", "logs"):
            if isinstance(ckpt[key], dict):
                hist = ckpt[key]
                break

    steps = None
    if hist is not None:
        steps = search_key(hist, ["step", "steps", "iter", "epoch"])
        steps = to_numpy(steps) if steps is not None else None

        re_hist = search_key(hist, ["Re_est", "re_est", "Re", "re_history", "re_est_history"])
        if re_hist is not None and not isinstance(re_hist, dict):
            return to_numpy(re_hist), steps, "Estimated Re (history['Re_est'])"

        nu_hist = search_key(hist, ["nu_est", "nu", "nu_history"])
        if nu_hist is not None and not isinstance(nu_hist, dict):
            return U * D / to_numpy(nu_hist), steps, "Estimated Re = U·D/ν (from ν history)"

    re_hist = search_key(ckpt, ["Re_est", "re_est", "re_history", "Re_history", "re_est_history", "re"])
    if re_hist is not None and not isinstance(re_hist, dict):
        return to_numpy(re_hist), steps, "Estimated Re (logged history)"

    nu_hist = search_key(ckpt, ["nu_history", "nu_est_history"])
    if nu_hist is not None:
        nu = to_numpy(nu_hist)
        return U * D / nu, steps, "Estimated Re = U·D/ν (from ν history)"

    lognu_hist = search_key(ckpt, ["log_nu_history", "lognu_history"])
    if lognu_hist is not None:
        nu = np.exp(to_numpy(lognu_hist))
        return U * D / nu, steps, "Estimated Re = U·D/exp(log ν)"

    # fall back: single learned parameter inside a state dict
    state = search_key(ckpt, ["model_state_dict", "state_dict", "model"])
    if isinstance(state, dict):
        for k, v in state.items():
            kl = k.lower()
            if kl.endswith("log_nu") or kl == "log_nu":
                nu = float(np.exp(to_numpy(v)[0]))
                return np.array([U * D / nu]), None, f"Final estimate from '{k}'"
            if kl.endswith(".nu") or kl == "nu":
                nu = float(to_numpy(v)[0])
                return np.array([U * D / nu]), None, f"Final estimate from '{k}'"
    return None, None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", help="Path to the final output .pt file")
    p.add_argument("--true_re", type=float, default=100.0, help="Ground-truth Re for reference line")
    p.add_argument("--U", type=float, default=1.0, help="Characteristic velocity")
    p.add_argument("--D", type=float, default=1.0, help="Characteristic length (cylinder diameter)")
    p.add_argument("--out", default="re_estimate_log.png", help="Output figure path")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected a dict checkpoint, got {type(ckpt)}")

    re_curve, steps, label = extract_re_curve(ckpt, args.U, args.D)
    if re_curve is None:
        print("Could not find an Re / nu history. Top-level keys in the checkpoint:")
        for k in ckpt.keys():
            print(f"  - {k}")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))

    if len(re_curve) > 1:
        if steps is not None and len(steps) >= len(re_curve):
            x = np.asarray(steps)[: len(re_curve)]
            ax.set_xlabel("Training step")
        else:
            x = np.arange(1, len(re_curve) + 1)
            ax.set_xlabel("Logged checkpoint index")
        ax.plot(x, re_curve, lw=1.8, color="tab:blue", label=label)
    else:
        ax.scatter([1], re_curve, s=60, color="tab:blue", zorder=3, label=label)
        ax.set_xticks([1])
        ax.set_xlabel("Final checkpoint")

    ax.axhline(args.true_re, color="tab:red", ls="--", lw=1.2,
               label=f"True Re = {args.true_re:g}")

    final_re = float(re_curve[-1])
    err_pct = 100.0 * (final_re - args.true_re) / args.true_re
    ax.annotate(f"final Re = {final_re:.2f}  ({err_pct:+.1f}%)",
                xy=(0.98, 0.05), xycoords="axes fraction",
                ha="right", va="bottom", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

    ax.set_yscale("log")
    ax.set_ylabel("Estimated Re (log scale)")
    ax.set_title("R-PET inverse problem: Reynolds number estimate")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"Final estimated Re: {final_re:.4f}  (error {err_pct:+.2f}% vs Re={args.true_re:g})")
    print(f"Figure saved to {args.out}")
    plt.show()


if __name__ == "__main__":
    main()

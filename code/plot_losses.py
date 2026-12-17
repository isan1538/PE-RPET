"""Plot total loss, loss_data, and loss_uv during R-PET training.

Two input modes (auto-detected by file extension):

  1. Checkpoint (.pt): expects the saved dict to contain lists/arrays named
     'loss_history', 'loss_data_history', 'loss_uv_history'
     (and optionally 'loss_steps' for the x-axis).

  2. Console log (.txt/.log): parses lines such as
        step 2000 | loss: 1.23e-03 | loss_data: 4.5e-04 | loss_uv: 7.8e-04
     The regex is case-insensitive and tolerant of ':' or '=' separators.

Usage:
    python plot_losses.py PE_Res110/rpet_ns_110.pt
    python plot_losses.py train_log.txt --out losses.png
"""

import argparse
import re

import matplotlib.pyplot as plt
import numpy as np


FLOAT = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"


def to_numpy(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().ravel()
    except ImportError:
        pass
    return np.asarray(x, dtype=float).ravel()


def load_from_checkpoint(path):
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected a dict checkpoint, got {type(ckpt)}")

    # Prefer a nested history dict: ckpt['history'] = {'step': [...], 'loss': [...], ...}
    hist = None
    for key in ckpt:
        if isinstance(key, str) and key.lower() in ("history", "hist", "log", "logs"):
            if isinstance(ckpt[key], dict):
                hist = ckpt[key]
                break
    source = hist if hist is not None else ckpt

    def grab(*names):
        lower = {k.lower(): k for k in source if isinstance(k, str)}
        for n in names:
            if n.lower() in lower:
                return to_numpy(source[lower[n.lower()]])
        return None

    steps = grab("step", "steps", "loss_steps", "log_steps", "iter", "epoch")

    if hist is not None:
        # Plot every loss-like series found in the history dict.
        skip = {"step", "steps", "iter", "epoch", "lr", "time"}
        curves = {}
        for k, v in hist.items():
            if not isinstance(k, str) or k.lower() in skip:
                continue
            if "loss" in k.lower():
                curves[k] = to_numpy(v)
        if not curves:
            print(f"Found a history dict but no loss-like keys. Keys inside: {list(hist.keys())}")
            raise SystemExit(1)
        print(f"History keys found: {list(hist.keys())}")
        return curves, steps

    curves = {
        "loss": grab("loss_history", "total_loss_history", "loss"),
        "loss_data": grab("loss_data_history", "data_loss_history", "loss_data"),
        "loss_uv": grab("loss_uv_history", "uv_loss_history", "loss_uv"),
    }

    if all(v is None for v in curves.values()):
        print("No loss histories found. Top-level keys in the checkpoint:")
        for k in ckpt:
            print(f"  - {k}")
        raise SystemExit(1)
    return curves, steps


def load_from_log(path):
    pat_step = re.compile(r"(?:step|iter|epoch)[\s:=]+(\d+)", re.I)
    pats = {
        "loss": re.compile(r"(?<![_a-z])loss[\s:=]+" + FLOAT, re.I),
        "loss_data": re.compile(r"loss[_ ]?data[\s:=]+" + FLOAT, re.I),
        "loss_uv": re.compile(r"loss[_ ]?uv[\s:=]+" + FLOAT, re.I),
    }
    steps, data = [], {k: [] for k in pats}
    with open(path) as f:
        for line in f:
            hits = {k: p.search(line) for k, p in pats.items()}
            if not any(hits.values()):
                continue
            m_step = pat_step.search(line)
            steps.append(int(m_step.group(1)) if m_step else len(steps))
            for k, m in hits.items():
                data[k].append(float(m.group(1)) if m else np.nan)

    if not steps:
        raise SystemExit(f"No loss lines matched in {path}. "
                         "Check the line format or adjust the regexes at the top of the script.")
    curves = {k: np.asarray(v) for k, v in data.items() if not np.all(np.isnan(v))}
    return curves, np.asarray(steps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", help="Checkpoint (.pt) or training log (.txt/.log)")
    p.add_argument("--out", default="loss_curves.png", help="Output figure path")
    p.add_argument("--linear", action="store_true", help="Use linear y-axis instead of log")
    args = p.parse_args()

    if args.path.endswith(".pt") or args.path.endswith(".pth"):
        curves, steps = load_from_checkpoint(args.path)
    else:
        curves, steps = load_from_log(args.path)

    styles = {
        "loss": dict(color="black", lw=2.0, label="Total loss"),
        "total_loss": dict(color="black", lw=2.0, label="Total loss"),
        "loss_data": dict(color="tab:blue", lw=1.6, label=r"$\mathcal{L}_{\mathrm{data}}$"),
        "loss_uv": dict(color="tab:orange", lw=1.6, label=r"$\mathcal{L}_{uv}$"),
    }

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, y in curves.items():
        if y is None:
            continue
        x = steps[: len(y)] if steps is not None and len(steps) >= len(y) \
            else np.arange(1, len(y) + 1)
        mask = np.isfinite(y)
        ax.plot(np.asarray(x)[mask], y[mask],
                **styles.get(name.lower(), dict(lw=1.4, label=name)))

    if not args.linear:
        ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss" + ("" if args.linear else " (log scale)"))
    ax.set_title("R-PET training losses")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"Figure saved to {args.out}")
    plt.show()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Standard PINN for 2D Navier-Stokes on the cylinder-wake benchmark, with
optional Re/nu estimation. Same outputs/structure as RPET_PE_0531.py but
using a plain feedforward PINN architecture instead of R-PET.

Example:
CUDA_VISIBLE_DEVICES=0 python PINN_NS.py --Re 150 --n_train 500 --n_colloc 5000 --steps 20000 --print_every 500 --eval_every 500 --seed 0 --out_dir ./results/pinn_uncertain --save_path ./results/pinn_uncertainnew/ckpt.pt

CUDA_VISIBLE_DEVICES=1 python PINN_NS.py --Re 100 --n_train 500 --n_colloc 5000 --steps 20000 --print_every 500 --eval_every 500 --seed 0 --out_dir ./results/pinn_certainnew --save_path ./results/pinn_certainnew/ckpt.pt
"""

import os
import math
import time
import argparse
import numpy as np

import torch
import torch.nn.functional as F

from utils import (
    set_seed, to_device, ensure_dir, CylinderWakeData,
    ns_residuals_direct, plot_results
)
from pinn_model import PINNConfig, PINNModelNS
from rpet_utils import _ns_residuals_tensor_nu


def estimate_flops_pinn(cfg: PINNConfig, n_train: int, n_colloc: int) -> int:
    Nq = n_train + n_colloc
    flops = Nq * 2 * cfg.d_in * cfg.width
    for _ in range(cfg.depth - 1):
        flops += Nq * 2 * cfg.width * cfg.width
    flops += Nq * 2 * cfg.width * cfg.d_out
    return flops


@torch.no_grad()
def predict_full_snapshot(model, data: CylinderWakeData, device, t_index: int, batch_query: int = 8192):
    model.eval()
    xyt_all, uvp_all = data.snapshot(t_index)
    xyt = to_device(xyt_all, device)

    outs = []
    for i in range(0, xyt.shape[0], batch_query):
        outs.append(model(xyt[i:i + batch_query]))
    uvp_pred = torch.cat(outs, dim=0)
    return xyt_all, uvp_all, uvp_pred.detach().cpu().numpy()


def eval_full_snapshot_pinn(model, data: CylinderWakeData, device, t_index: int,
                             nu: float, batch_query: int = 8192,
                             residual_batch_size: int = 1000):
    model.eval()
    xyt_all, uvp_all, uvp_pred_np = predict_full_snapshot(
        model, data, device, t_index, batch_query=batch_query
    )
    uvp_true = to_device(uvp_all, device)
    uvp_pred = to_device(uvp_pred_np, device)

    mse_u = F.mse_loss(uvp_pred[:, 0], uvp_true[:, 0]).item()
    mse_v = F.mse_loss(uvp_pred[:, 1], uvp_true[:, 1]).item()
    mse_p = F.mse_loss(uvp_pred[:, 2], uvp_true[:, 2]).item()
    mse_total = (mse_u + mse_v + mse_p) / 3.0

    xyt = to_device(xyt_all, device)
    residual_losses = []

    for i in range(0, xyt.shape[0], residual_batch_size):
        xyt_batch = xyt[i:i + residual_batch_size].detach().clone().requires_grad_(True)

        with torch.enable_grad():
            uvp_batch = model(xyt_batch)
            r_u, r_v, r_c = ns_residuals_direct(uvp_batch, xyt_batch, nu)
            loss = r_u.square().mean() + r_v.square().mean() + r_c.square().mean()

        residual_losses.append(loss.item())
        del uvp_batch, r_u, r_v, r_c, loss, xyt_batch

    if device.type == "cuda":
        torch.cuda.empty_cache()

    pde_val = float(np.mean(residual_losses))
    return {
        "mse_u": mse_u,
        "mse_v": mse_v,
        "mse_p": mse_p,
        "mse_total": mse_total,
        "pde": pde_val,
        "known_pde": pde_val,
        "delta_norm": 0.0,
        "uvp_pred": uvp_pred_np,
        "uvp_true": uvp_all,
        "x": xyt_all[:, 0],
        "y": xyt_all[:, 1],
    }


def train(args):
    device = torch.device(args.device)
    set_seed(args.seed)

    data = CylinderWakeData(args.data_path, seed=args.seed)

    def _logit(x):
        x = torch.clamp(torch.as_tensor(x, device=device, dtype=torch.float32), 1e-6, 1 - 1e-6)
        return torch.log(x / (1 - x))

    if args.estimate_Re:
        if args.random_Re_init:
            lo = math.log(args.Re_min)
            hi = math.log(args.Re_max)
            Re0 = math.exp(lo + (hi - lo) * torch.rand((), device=device).item())
        else:
            Re0 = args.Re_init
        Re0 = float(np.clip(Re0, args.Re_min + 1e-6, args.Re_max - 1e-6))
        frac0 = (Re0 - args.Re_min) / (args.Re_max - args.Re_min)
        raw_Re = torch.nn.Parameter(_logit(frac0))

        def current_Re_nu():
            Re_est = args.Re_min + (args.Re_max - args.Re_min) * torch.sigmoid(raw_Re)
            nu_est = 1.0 / Re_est
            return Re_est, nu_est

        Re_init_print, nu_init_print = current_Re_nu()
        nu = float(nu_init_print.detach().cpu())
    else:
        raw_Re = None

        def current_Re_nu():
            Re_fixed = torch.tensor(args.Re, device=device, dtype=torch.float32)
            return Re_fixed, 1.0 / Re_fixed

        nu = 1.0 / args.Re

    xyt_train, uvp_train = data.get_fixed_training_set(args.n_train)
    xyt_train = to_device(xyt_train, device).requires_grad_(True)
    uvp_train = to_device(uvp_train, device)

    cfg = PINNConfig(d_in=3, d_out=3, width=args.width, depth=args.depth)
    model = PINNModelNS(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    flops_fwd = estimate_flops_pinn(cfg, args.n_train, args.n_colloc)

    print("\n" + "=" * 80)
    print("Standard PINN for 2D Navier-Stokes")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Data: {args.data_path} | N={data.N} | T={data.T}")
    print(f"Initial/Re input: Re={args.Re} | initial nu={nu:.6f}")
    if args.estimate_Re:
        print(f"Estimating Re in [{args.Re_min}, {args.Re_max}] | init Re={float(Re_init_print.detach().cpu()):.4f}")
    print(f"Training points: {args.n_train} | Collocation points: {args.n_colloc}")
    print(f"Network: width={args.width}, depth={args.depth}")
    print(f"Loss weights: data={args.w_data}, p={args.w_p}, pde={args.w_pde}, cont={args.w_cont}")
    print(f"Steps={args.steps}, LR={args.lr}, Parameters={n_params:,}")
    print(f"Estimated FLOPs/forward: {flops_fwd/1e9:.3f} GFLOPs")
    print("=" * 80 + "\n")

    opt_params = [{"params": model.parameters(), "lr": args.lr, "weight_decay": args.weight_decay}]
    if args.estimate_Re:
        opt_params.append({"params": [raw_Re], "lr": args.lr_Re, "weight_decay": 0.0})
    optim = torch.optim.AdamW(opt_params)

    def lr_lambda(step):
        if step < args.warmup:
            return step / max(args.warmup, 1)
        prog = (step - args.warmup) / max(args.steps - args.warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    history = {
        "step": [], "loss": [], "loss_data": [], "data_uv": [], "data_p": [],
        "pde": [], "known_pde": [], "cont": [], "lr": [],
        "eval_step": [], "eval_mse": [], "eval_pde": [], "eval_known_pde": [],
        "step_time_s": [], "train_error": [], "Re_est": [], "nu_est": [],
    }

    best_eval = float("inf")
    t0 = time.time()

    for step in range(1, args.steps + 1):
        step_t0 = time.time()
        model.train()
        optim.zero_grad(set_to_none=True)

        xyt_c, _ = data.sample(args.n_colloc)
        xyt_col = to_device(xyt_c, device).requires_grad_(True)

        pred_obs = model(xyt_train)
        loss_u = F.mse_loss(pred_obs[:, 0:1], uvp_train[:, 0:1])
        loss_v = F.mse_loss(pred_obs[:, 1:2], uvp_train[:, 1:2])
        loss_p = F.mse_loss(pred_obs[:, 2:3], uvp_train[:, 2:3])
        loss_data_uv = loss_u + loss_v

        pred_col = model(xyt_col)

        Re_est, nu_est = current_Re_nu()

        r_u, r_v, r_c = _ns_residuals_tensor_nu(pred_col, xyt_col, nu_est)
        loss_pde = r_u.square().mean() + r_v.square().mean()
        loss_cont = r_c.square().mean()

        loss = (
            args.w_data * loss_data_uv
            + args.w_p * loss_p
            + args.w_pde * loss_pde
            + args.w_cont * loss_cont
        )

        loss.backward()
        params_to_clip = list(model.parameters())
        if args.estimate_Re and raw_Re is not None:
            params_to_clip.append(raw_Re)
        torch.nn.utils.clip_grad_norm_(params_to_clip, args.grad_clip)
        optim.step()
        sched.step()

        step_elapsed = time.time() - step_t0

        if step % args.print_every == 0 or step == 1:
            lr_now = sched.get_last_lr()[0]
            print(
                f"[{step:06d}] data_uv={loss_data_uv.item():.3e} | p={loss_p.item():.3e} | "
                f"pde={loss_pde.item():.3e} | cont={loss_cont.item():.3e} | "
                f"Re_est={float(Re_est.detach().cpu()):.4f} | nu_est={float(nu_est.detach().cpu()):.6f} | "
                f"lr={lr_now:.2e} | step_time={step_elapsed:.2f}s"
            )
            history["step"].append(step)
            history["loss"].append(loss.item())
            history["train_error"].append(loss.item())
            history["loss_data"].append((args.w_data * loss_data_uv).item())
            history["data_uv"].append(loss_data_uv.item())
            history["data_p"].append(loss_p.item())
            history["pde"].append(loss_pde.item())
            history["known_pde"].append(loss_pde.item())
            history["cont"].append(loss_cont.item())
            history["lr"].append(lr_now)
            history["step_time_s"].append(step_elapsed)
            history["Re_est"].append(float(Re_est.detach().cpu()))
            history["nu_est"].append(float(nu_est.detach().cpu()))

        if step % args.eval_every == 0 or step == args.steps:
            res = eval_full_snapshot_pinn(
                model, data, device, args.eval_t_index,
                float(current_Re_nu()[1].detach().cpu()),
                residual_batch_size=args.residual_batch_size,
            )
            print(
                f"         EVAL t={args.eval_t_index} | MSE={res['mse_total']:.3e} "
                f"(u={res['mse_u']:.3e}, v={res['mse_v']:.3e}, p={res['mse_p']:.3e}) | "
                f"PDE={res['pde']:.3e} | Re_est={float(current_Re_nu()[0].detach().cpu()):.4f}"
            )
            history["eval_step"].append(step)
            history["eval_mse"].append(res["mse_total"])
            history["eval_pde"].append(res["pde"])
            history["eval_known_pde"].append(res["known_pde"])

            if res["mse_total"] < best_eval and args.save_path:
                best_eval = res["mse_total"]
                ensure_dir(args.save_path)
                torch.save({
                    "model": model.state_dict(),
                    "cfg": cfg.__dict__,
                    "step": step,
                    "eval_mse": best_eval,
                    "args": vars(args),
                    "Re_est": float(current_Re_nu()[0].detach().cpu()) if args.estimate_Re else args.Re,
                    "nu_est": float(current_Re_nu()[1].detach().cpu()),
                }, args.save_path.replace(".pt", "_best.pt"))
                print("         ✓ Saved best checkpoint")

        if args.save_path and step % args.save_every == 0:
            ensure_dir(args.save_path)
            torch.save({
                "model": model.state_dict(),
                "cfg": cfg.__dict__,
                "step": step,
                "history": history,
                "args": vars(args),
                "Re_est": float(current_Re_nu()[0].detach().cpu()) if args.estimate_Re else args.Re,
                "nu_est": float(current_Re_nu()[1].detach().cpu()),
            }, args.save_path)

    history["_total_train_time_min"] = (time.time() - t0) / 60.0
    print(f"\nDone! Best MSE={best_eval:.3e}, Time={history['_total_train_time_min']:.1f} min")
    if args.estimate_Re:
        print(f"Estimated Re={float(current_Re_nu()[0].detach().cpu()):.6f}, nu={float(current_Re_nu()[1].detach().cpu()):.8f}")

    if args.save_path:
        ensure_dir(args.save_path)
        torch.save({
            "model": model.state_dict(),
            "cfg": cfg.__dict__,
            "step": args.steps,
            "history": history,
            "args": vars(args),
            "Re_est": float(current_Re_nu()[0].detach().cpu()) if args.estimate_Re else args.Re,
            "nu_est": float(current_Re_nu()[1].detach().cpu()),
        }, args.save_path.replace(".pt", "_final.pt"))
        print("Saved final checkpoint")

    res = eval_full_snapshot_pinn(
        model, data, device, args.eval_t_index,
        float(current_Re_nu()[1].detach().cpu()),
        residual_batch_size=args.residual_batch_size,
    )
    if args.plot:
        plot_results(res, history, args)
        if args.estimate_Re:
            plot_re_history(history, args)

    return model, history, res


def plot_re_history(history, args):
    if not history.get("Re_est"):
        return

    import matplotlib.pyplot as plt

    os.makedirs(args.out_dir, exist_ok=True)
    steps = history["step"]
    Re_est = history["Re_est"]
    nu_est = history["nu_est"]

    plt.figure(figsize=(7, 5))
    plt.plot(steps, Re_est, label="Estimated Re")
    plt.axhline(args.true_Re, linestyle="--", label=f"True Re = {args.true_Re:g}")
    plt.xlabel("Training Step")
    plt.ylabel("Reynolds Number")
    plt.title("Reynolds Number Estimation During Training")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    re_path = os.path.join(args.out_dir, "re_estimation_curve.png")
    plt.savefig(re_path, dpi=300)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(steps, nu_est, label="Estimated nu")
    plt.axhline(1.0 / args.true_Re, linestyle="--", label=f"True nu = {1.0 / args.true_Re:.6f}")
    plt.xlabel("Training Step")
    plt.ylabel("Viscosity nu")
    plt.title("Viscosity Estimation During Training")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    nu_path = os.path.join(args.out_dir, "nu_estimation_curve.png")
    plt.savefig(nu_path, dpi=300)
    plt.close()

    print(f"Saved Re estimation plot to: {re_path}")
    print(f"Saved nu estimation plot to: {nu_path}")


def compute_final_metrics(model, history, res, args):
    uvp_pred = res["uvp_pred"]
    uvp_true = res["uvp_true"]

    rel_l2_u = np.linalg.norm(uvp_pred[:, 0] - uvp_true[:, 0], 2) / np.linalg.norm(uvp_true[:, 0], 2)
    rel_l2_v = np.linalg.norm(uvp_pred[:, 1] - uvp_true[:, 1], 2) / np.linalg.norm(uvp_true[:, 1], 2)
    rel_l2_p = np.linalg.norm(uvp_pred[:, 2] - uvp_true[:, 2], 2) / np.linalg.norm(uvp_true[:, 2], 2)

    def calculate_psnr(pred, true):
        mse = np.mean((pred - true) ** 2)
        if mse == 0:
            return float("inf")
        max_val = np.max(np.abs(true))
        return 20 * np.log10(max_val / np.sqrt(mse))

    psnr_u = calculate_psnr(uvp_pred[:, 0], uvp_true[:, 0])
    psnr_v = calculate_psnr(uvp_pred[:, 1], uvp_true[:, 1])
    psnr_p = calculate_psnr(uvp_pred[:, 2], uvp_true[:, 2])

    metrics = {
        "n_params": sum(p.numel() for p in model.parameters()),
        "rel_l2_u": rel_l2_u,
        "rel_l2_v": rel_l2_v,
        "rel_l2_p": rel_l2_p,
        "rel_l2_avg": (rel_l2_u + rel_l2_v + rel_l2_p) / 3.0,
        "psnr_u": psnr_u,
        "psnr_v": psnr_v,
        "psnr_p": psnr_p,
        "psnr_avg": (psnr_u + psnr_v + psnr_p) / 3.0,
        "corrected_pde_residual": res["pde"],
        "known_pde_residual": res["known_pde"],
        "missing_physics_norm": res["delta_norm"],
        "train_error": history["train_error"][-1] if history["train_error"] else None,
        "avg_step_time_s": float(np.mean(history["step_time_s"])) if history["step_time_s"] else None,
        "mse_total": res["mse_total"],
    }
    return metrics


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", type=str, default="../cylinder_nektar_wake.mat")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--Re", type=float, default=100.0, help="Fixed Re, or the nominal/true Re for comparison when --estimate_Re is off")
    ap.add_argument("--true_Re", type=float, default=100.0, help="True Re only used for plotting/reference line")
    ap.add_argument("--estimate_Re", action="store_true", help="Learn Reynolds number from data/PDE residual")
    ap.add_argument("--Re_init", type=float, default=20.0)
    ap.add_argument("--random_Re_init", action="store_true")
    ap.add_argument("--Re_min", type=float, default=1.0)
    ap.add_argument("--Re_max", type=float, default=300.0)
    ap.add_argument("--lr_Re", type=float, default=1e-3)

    ap.add_argument("--mode", type=str, default="pinn")
    ap.add_argument("--n_train", type=int, default=2500)
    ap.add_argument("--n_colloc", type=int, default=5000)

    ap.add_argument("--w_data", type=float, default=1.0)
    ap.add_argument("--w_p", type=float, default=1.0)
    ap.add_argument("--w_pde", type=float, default=1.0)
    ap.add_argument("--w_cont", type=float, default=1.0)

    ap.add_argument("--width", type=int, default=200)
    ap.add_argument("--depth", type=int, default=8)

    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--grad_clip", type=float, default=1.0)

    ap.add_argument("--print_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_t_index", type=int, default=100)
    ap.add_argument("--residual_batch_size", type=int, default=1000)
    ap.add_argument("--plot", action="store_true", default=True)
    ap.add_argument("--no_plot", action="store_false", dest="plot")
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--save_path", type=str, default="checkpoints/pinn_ns_default.pt")
    ap.add_argument("--out_dir", type=str, default="outputs_pinn")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ensure_dir(args.save_path)
    os.makedirs(args.out_dir, exist_ok=True)

    model, history, res = train(args)
    metrics = compute_final_metrics(model, history, res, args)
    if history.get("Re_est"):
        metrics["Re_est_final"] = history["Re_est"][-1]
        metrics["nu_est_final"] = history["nu_est"][-1]

    print("\n" + "=" * 80)
    print("FINAL PINN METRICS")
    print("=" * 80)
    print(f"Parameters:              {metrics['n_params']:,}")
    if "Re_est_final" in metrics:
        print(f"Estimated Re:            {metrics['Re_est_final']:.6f}")
        print(f"Estimated nu:            {metrics['nu_est_final']:.8f}")
    print(f"Rel-L2 avg:              {metrics['rel_l2_avg']:.6f}")
    print(f"Rel-L2 u/v/p:            {metrics['rel_l2_u']:.6f} / {metrics['rel_l2_v']:.6f} / {metrics['rel_l2_p']:.6f}")
    print(f"PSNR avg:                {metrics['psnr_avg']:.2f} dB")
    print(f"PDE residual:            {metrics['corrected_pde_residual']:.6e}")
    if metrics["avg_step_time_s"] is not None:
        print(f"Avg step time:           {metrics['avg_step_time_s']:.3f} s")
    print("=" * 80 + "\n")

    if args.save_path:
        metrics_path = args.save_path.replace(".pt", "_metrics.npy")
        np.save(metrics_path, metrics, allow_pickle=True)
        print(f"Saved metrics to: {metrics_path}")
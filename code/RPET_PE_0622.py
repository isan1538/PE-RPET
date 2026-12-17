#!/usr/bin/env python3

"""
Same as RPET_NS_0531.py, just the running examples are changed to check the RPET power under certain-uncertain PDE condition.

# ============ CERTAIN PDE (Re = 100, true) ============
# NN — certain
CUDA_VISIBLE_DEVICES=0 python RPET_PE_0622.py --mode pure --w_pde 0 --w_cont 0 --w_delta_reg 0 --disable_known_physics_bias --disable_residual_attention --Re 100 --n_train 500 --n_colloc 5000 --steps 20000 --print_every 500 --eval_every 500 --seed 0 --out_dir ./results/nn_certain --save_path ./results/nn_certain/ckpt.pt

# PINNs - Certain
CUDA_VISIBLE_DEVICES=0 python RPET_PE_0622.py --mode pure --disable_known_physics_bias --disable_residual_attention --Re 100 --n_train 500 --n_colloc 5000 --steps 20000 --print_every 500 --eval_every 500 --seed 0 --out_dir ./results/pinn_certain --save_path ./results/pinn_certain/ckpt.pt


# PET — certain
CUDA_VISIBLE_DEVICES=1 python RPET_PE_0622.py --mode physics --Re 100 --alpha 1.0 --n_train 500 --n_colloc 5000 --steps 20000 --print_every 500 --eval_every 500 --seed 0 --out_dir ./results/pet_certain --save_path ./results/pet_certain/ckpt.pt

# R-PET — certain
CUDA_VISIBLE_DEVICES=0 python RPET_PE_0622.py --mode residual --Re 100 --alpha 1.0 --beta_residual_attn 0.1 --n_train 500 --n_colloc 5000 --steps 20000 --print_every 500 --eval_every 500 --seed 0 --out_dir ./results/rpet_certain --save_path ./results/rpet_certain/ckpt.pt



# ============ UNCERTAIN PDE (model assumes Re = 150, data stays true Re=100) ============
# NN — uncertain
CUDA_VISIBLE_DEVICES=1 python RPET_PE_0622.py --mode pure --w_pde 0 --w_cont 0 --w_delta_reg 0 --disable_known_physics_bias --disable_residual_attention --Re 150 --n_train 500 --n_colloc 5000 --steps 20000 --print_every 500 --eval_every 500 --seed 0 --out_dir ./results/nn_uncertain --save_path ./results/nn_uncertain/ckpt.pt

# PINNs — uncertain
CUDA_VISIBLE_DEVICES=1 python RPET_PE_0622.py --mode pure --disable_known_physics_bias --disable_residual_attention --Re 150 --n_train 500 --n_colloc 5000 --steps 20000 --print_every 500 --eval_every 500 --seed 0 --out_dir ./results/pinn_uncertain --save_path ./results/pinn_uncertain/ckpt.pt

# PET — uncertain
CUDA_VISIBLE_DEVICES=0 python RPET_PE_0622.py --mode physics --Re 150 --alpha 1.0 --n_train 500 --n_colloc 5000 --steps 20000 --print_every 500 --eval_every 500 --seed 0 --out_dir ./results/pet_uncertain --save_path ./results/pet_uncertain/ckpt.pt

# R-PET — uncertain
CUDA_VISIBLE_DEVICES=1 python RPET_PE_0622.py --mode residual --Re 150 --alpha 1.0 --beta_residual_attn 0.1 --n_train 500 --n_colloc 5000 --steps 20000 --print_every 500 --eval_every 500 --seed 0 --out_dir ./results/rpet_uncertain --save_path ./results/rpet_uncertain/ckpt.pt
"""

import os
import math
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F

import torch
import torch.nn.functional as F
 
from utils import (
    set_seed, to_device, ensure_dir, CylinderWakeData,
    ns_residuals_direct, plot_results
)
from rpet_model import RPETConfig, RPETModelNS
from rpet_utils import ns_residuals_direct_with_missing, _ns_residuals_tensor_nu


# =============================================================================
# FLOPs Estimation, approximate and compatible with PET
# =============================================================================
def estimate_flops_rpet(cfg: RPETConfig, n_ctx: int, n_query: int) -> int:
    flops = 0
    d = cfg.n_embd
    P = n_ctx + 1
    Nq = n_query

    flops += n_ctx * 2 * cfg.d_patch * d
    flops += n_ctx * 2 * cfg.d_pos * d

    for _ in range(cfg.n_layer):
        flops += P * 2 * d * (3 * d)
        flops += 2 * P * P * d
        flops += P * 2 * d * d
        flops += P * 2 * d * (4 * d)
        flops += P * 2 * (4 * d) * d

    query_dim = 128
    flops += Nq * 2 * cfg.d_pos * query_dim
    flops += Nq * 2 * query_dim * query_dim
    flops += Nq * 2 * query_dim * d
    flops += n_ctx * 2 * d * d
    flops += n_ctx * 2 * d * d
    flops += 2 * Nq * n_ctx * d
    flops += Nq * 2 * d * d

    inr_width = 128
    inr_depth = 4
    hyper_in = d + d
    hyper_hidden = 256
    hyper_out = inr_depth * (3 * inr_width)
    flops += Nq * 2 * hyper_in * hyper_hidden
    flops += Nq * 2 * hyper_hidden * hyper_hidden
    flops += Nq * 2 * hyper_hidden * hyper_out
    flops += Nq * 2 * query_dim * inr_width
    for _ in range(inr_depth - 2):
        flops += Nq * 2 * inr_width * inr_width
    flops += Nq * 2 * inr_width * 3

    # Missing physics net and residual-attention overhead, approximate.
    h = cfg.residual_hidden
    flops += Nq * (2 * 11 * h + 2 * h * h + 2 * h * h + 2 * h * 2)
    flops += n_ctx * (2 * (cfg.d_pos + cfg.d_patch) * h + 2 * h * h + 2 * h * (h // 2))
    flops += n_ctx * n_ctx * (2 * (h + 5) * h + 2 * h * h + 2 * h)
    return flops


# =============================================================================
# Evaluation
# =============================================================================
@torch.no_grad()
def predict_full_snapshot(model, data: CylinderWakeData, device, t_index: int, batch_query: int = 8192):
    model.eval()
    xyt_all, uvp_all = data.snapshot(t_index)
    ctx_pos = to_device(xyt_all, device).unsqueeze(0)
    ctx_feats = to_device(uvp_all[:, 0:2], device).unsqueeze(0)

    # Encode context once.
    C, cglob = model.encode_context(ctx_feats, ctx_pos)

    outs = []
    for i in range(0, ctx_pos.shape[1], batch_query):
        outs.append(model.decode_from_context(C, cglob, ctx_pos[:, i:i + batch_query, :]))
    uvp_pred = torch.cat(outs, dim=1).squeeze(0)
    return xyt_all, uvp_all, uvp_pred.detach().cpu().numpy()


def eval_full_snapshot_rpet(model, data: CylinderWakeData, device, t_index: int,
                            nu: float, batch_query: int = 8192,
                            residual_batch_size: int = 1000,
                            corrected_pde: bool = True):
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

    ctx_pos = to_device(xyt_all, device).unsqueeze(0)
    ctx_feats = to_device(uvp_all[:, 0:2], device).unsqueeze(0)
    residual_losses, known_residual_losses, delta_norms = [], [], []

    # Encode context once, under no_grad, then reuse for every residual chunk.
    # The encoder holds the expensive O(P^2) residual-attention pairwise MLP,
    # so re-running it per chunk on the autograd tape was the OOM source.
    with torch.no_grad():
        C_full, cglob_full = model.encode_context(ctx_feats, ctx_pos)
    C_full = C_full.detach()
    cglob_full = cglob_full.detach()

    for i in range(0, ctx_pos.shape[1], residual_batch_size):
        # Only the query coords need grad — the context is fixed.
        xyt_batch = ctx_pos[:, i:i + residual_batch_size, :].detach().clone().requires_grad_(True)

        with torch.enable_grad():
            uvp_batch = model.decode_from_context(C_full, cglob_full, xyt_batch)
            r_u, r_v, r_c = ns_residuals_direct(uvp_batch, xyt_batch, nu)
            known_loss = r_u.square().mean() + r_v.square().mean() + r_c.square().mean()

            if corrected_pde and model.mode == "residual":
                delta = model.missing_terms_from_prediction(uvp_batch, xyt_batch)
                r_u = r_u + delta[..., 0:1]
                r_v = r_v + delta[..., 1:2]
                delta_norms.append(delta.square().mean().item())
            else:
                delta_norms.append(0.0)

            corr_loss = r_u.square().mean() + r_v.square().mean() + r_c.square().mean()

        # Detach to scalar before storing; free the chunk graph.
        known_residual_losses.append(known_loss.item())
        residual_losses.append(corr_loss.item())
        del uvp_batch, r_u, r_v, r_c, known_loss, corr_loss, xyt_batch

    # Encoder cache can be released before returning.
    del C_full, cglob_full
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "mse_u": mse_u,
        "mse_v": mse_v,
        "mse_p": mse_p,
        "mse_total": mse_total,
        "pde": float(np.mean(residual_losses)),
        "known_pde": float(np.mean(known_residual_losses)),
        "delta_norm": float(np.mean(delta_norms)),
        "uvp_pred": uvp_pred_np,
        "uvp_true": uvp_all,
        "x": xyt_all[:, 0],
        "y": xyt_all[:, 1],
    }


# =============================================================================
# Training
# =============================================================================
def train(args):
    device = torch.device(args.device)
    set_seed(args.seed)

    data = CylinderWakeData(args.data_path, seed=args.seed)

    # -------------------------------------------------------------------------
    # Optional inverse-problem parameterization:
    # Re is constrained to [Re_min, Re_max] using a sigmoid transform.
    # The trainable variable is unconstrained, but the physical Re remains valid.
    # nu_est = 1/Re_est is then used inside the Navier--Stokes residual.
    # -------------------------------------------------------------------------
    def _logit(x):
        x = torch.clamp(torch.as_tensor(x, device=device, dtype=torch.float32), 1e-6, 1 - 1e-6)
        return torch.log(x / (1 - x))

    if args.estimate_Re:
        if args.random_Re_init:
            # Log-uniform random initialization is better than uniform for scale parameters.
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

    cfg = RPETConfig()
    cfg.d_patch = 2
    cfg.d_pos = 3
    cfg.n_embd = args.n_embd
    cfg.n_head = args.n_head
    cfg.n_layer = args.n_layer
    cfg.dropout = args.dropout
    cfg.use_gradient_checkpointing = args.use_checkpointing
    cfg.nu_bar = nu
    cfg.alpha = 0.0 if args.mode == "pure" else args.alpha
    cfg.beta_residual_attn = args.beta_residual_attn
    cfg.residual_hidden = args.residual_hidden
    cfg.residual_bias_clip = args.residual_bias_clip
    cfg.use_residual_attention = not args.disable_residual_attention
    cfg.use_known_physics_bias = not args.disable_known_physics_bias

    model = RPETModelNS(cfg, out_dim=3, mode=args.mode).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    flops_fwd = estimate_flops_rpet(cfg, args.n_train, args.n_colloc)

    print("\n" + "=" * 80)
    print("R-PET for 2D Navier-Stokes with learned missing physics")
    print("=" * 80)
    print(f"Mode: {args.mode}")
    print(f"Device: {device}")
    print(f"Data: {args.data_path} | N={data.N} | T={data.T}")
    print(f"Initial/Re input: Re={args.Re} | initial nu={nu:.6f}")
    if args.estimate_Re:
        print(f"Estimating Re in [{args.Re_min}, {args.Re_max}] | init Re={float(Re_init_print.detach().cpu()):.4f}")
    print(f"Training points: {args.n_train} | Collocation points: {args.n_colloc}")
    print(f"Known physics bias alpha: {cfg.alpha}")
    print(f"Residual attention beta: {cfg.beta_residual_attn}")
    print(f"Loss weights: data={args.w_data}, p={args.w_p}, pde={args.w_pde}, cont={args.w_cont}, delta_reg={args.w_delta_reg}")
    print(f"Steps={args.steps}, LR={args.lr}, Parameters={n_params:,}")
    print(f"Estimated FLOPs/forward: {flops_fwd/1e9:.3f} GFLOPs")
    print("=" * 80 + "\n")

    opt_params = [{"params": model.parameters(), "lr": args.lr, "weight_decay": args.weight_decay}]
    if args.estimate_Re:
        # Usually a slightly larger LR helps the scalar parameter move early.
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
        "pde": [], "known_pde": [], "cont": [], "delta_reg": [], "lr": [],
        "eval_step": [], "eval_mse": [], "eval_pde": [], "eval_known_pde": [],
        "step_time_s": [], "train_error": [], "Re_est": [], "nu_est": [],
    }

    best_eval = float("inf")
    t0 = time.time()

    for step in range(1, args.steps + 1):
        step_t0 = time.time()
        model.train()
        optim.zero_grad(set_to_none=True)

        ctx_pos = xyt_train.unsqueeze(0)
        ctx_feats = uvp_train[:, 0:2].unsqueeze(0)
        obs_uvp = uvp_train.unsqueeze(0)

        xyt_c, _ = data.sample(args.n_colloc)
        xyt_col = to_device(xyt_c, device).unsqueeze(0).requires_grad_(True)

        pred_obs = model(ctx_feats, ctx_pos, ctx_pos)
        loss_u = F.mse_loss(pred_obs[..., 0:1], obs_uvp[..., 0:1])
        loss_v = F.mse_loss(pred_obs[..., 1:2], obs_uvp[..., 1:2])
        loss_p = F.mse_loss(pred_obs[..., 2:3], obs_uvp[..., 2:3])
        loss_data_uv = loss_u + loss_v

        pred_col = model(ctx_feats, ctx_pos, xyt_col)

        Re_est, nu_est = current_Re_nu()
        # Keep the physics attention bias consistent with the current estimate.
        # This update is not part of the gradient path; the residual loss below carries
        # the gradient for parameter estimation.
        model.cfg.nu_bar = float(nu_est.detach().cpu())

        # Fix #2: use gradient-safe wrapper so nu_est (a live tensor when
        # estimate_Re=True) stays on the autograd tape even if the underlying
        # ns_residuals_direct calls float(nu) internally.
        r_u_known, r_v_known, r_c = _ns_residuals_tensor_nu(pred_col, xyt_col, nu_est)
        known_pde_loss = r_u_known.square().mean() + r_v_known.square().mean()

        if args.mode == "residual":
            r_u_corr, r_v_corr, r_c, delta = ns_residuals_direct_with_missing(
                pred_col, xyt_col, nu_est, model
            )
            loss_pde = r_u_corr.square().mean() + r_v_corr.square().mean()
            loss_delta_reg = delta.square().mean()
        else:
            loss_pde = known_pde_loss
            loss_delta_reg = torch.tensor(0.0, device=device)

        loss_cont = r_c.square().mean()
        loss = (
            args.w_data * loss_data_uv
            + args.w_p * loss_p
            + args.w_pde * loss_pde
            + args.w_cont * loss_cont
            + args.w_delta_reg * loss_delta_reg
        )

        loss.backward()
        # Fix #1: clip gradients for *all* optimized tensors, including the
        # scalar raw_Re parameter which lives outside model.parameters().
        # Without this, large early PDE residuals can push raw_Re to the
        # boundary of [Re_min, Re_max] (sigmoid saturation) in the first
        # few hundred steps, from which recovery is very slow.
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
                f"known_pde={known_pde_loss.item():.3e} | corr_pde={loss_pde.item():.3e} | "
                f"cont={loss_cont.item():.3e} | delta_reg={loss_delta_reg.item():.3e} | "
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
            history["known_pde"].append(known_pde_loss.item())
            history["cont"].append(loss_cont.item())
            history["delta_reg"].append(loss_delta_reg.item())
            history["lr"].append(lr_now)
            history["step_time_s"].append(step_elapsed)
            history["Re_est"].append(float(Re_est.detach().cpu()))
            history["nu_est"].append(float(nu_est.detach().cpu()))

        if step % args.eval_every == 0 or step == args.steps:
            res = eval_full_snapshot_rpet(
                model, data, device, args.eval_t_index, float(current_Re_nu()[1].detach().cpu()),
                residual_batch_size=args.residual_batch_size,
                corrected_pde=(args.mode == "residual"),
            )
            print(
                f"         EVAL t={args.eval_t_index} | MSE={res['mse_total']:.3e} "
                f"(u={res['mse_u']:.3e}, v={res['mse_v']:.3e}, p={res['mse_p']:.3e}) | "
                f"known_PDE={res['known_pde']:.3e} | corrected_PDE={res['pde']:.3e} | "
                f"delta_norm={res['delta_norm']:.3e} | Re_est={float(current_Re_nu()[0].detach().cpu()):.4f}"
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

    res = eval_full_snapshot_rpet(
        model, data, device, args.eval_t_index, float(current_Re_nu()[1].detach().cpu()),
        residual_batch_size=args.residual_batch_size,
        corrected_pde=(args.mode == "residual"),
    )
    if args.plot:
        plot_results(res, history, args)
        plot_re_history(history, args)

    return model, history, res


def plot_re_history(history, args):
    """Plot estimated Reynolds number and viscosity during training."""
    if not history.get("Re_est"):
        return

    import matplotlib.pyplot as plt

    os.makedirs(args.out_dir, exist_ok=True)
    steps = history["step"]
    Re_est = history["Re_est"]
    nu_est = history["nu_est"]

    # Re curve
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

    # nu curve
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
    ap.add_argument("--Re_init", type=float, default=20.0, help="Initial guess for Re when estimating")
    ap.add_argument("--random_Re_init", action="store_true", help="Use random log-uniform initial Re in [Re_min, Re_max]")
    ap.add_argument("--Re_min", type=float, default=1.0)
    ap.add_argument("--Re_max", type=float, default=300.0)
    ap.add_argument("--lr_Re", type=float, default=1e-3, help="Learning rate for the scalar Re parameter")
    ap.add_argument("--alpha", type=float, default=1.0, help="Known physics bias strength")
    ap.add_argument("--beta_residual_attn", type=float, default=0.1, help="Learned residual-attention strength")
    ap.add_argument("--residual_hidden", type=int, default=256)
    ap.add_argument("--residual_bias_clip", type=float, default=5.0)
    ap.add_argument("--disable_residual_attention", action="store_true")
    ap.add_argument("--disable_known_physics_bias", action="store_true")

    ap.add_argument("--mode", type=str, default="residual", choices=["residual", "physics", "pure"])
    ap.add_argument("--n_train", type=int, default=2500)
    ap.add_argument("--n_colloc", type=int, default=5000)

    ap.add_argument("--w_data", type=float, default=1.0,
                    help="Data loss weight. For inverse Re estimation the data loss is the "
                         "primary signal anchoring the model; keep this >= w_pde (default 1.0). "
                         "The original default of 0.1 was too weak for parameter estimation.")
    ap.add_argument("--w_p", type=float, default=1.0)
    ap.add_argument("--w_pde", type=float, default=1.0)
    ap.add_argument("--w_cont", type=float, default=1.0)
    ap.add_argument("--w_delta_reg", type=float, default=1e-4,
                    help="Regularization preventing the learned residual from replacing all known physics")

    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--use_checkpointing", action="store_true")

    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--grad_clip", type=float, default=1.0)

    ap.add_argument("--print_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_t_index", type=int, default=100)
    ap.add_argument("--residual_batch_size", type=int, default=1000)
    ap.add_argument("--plot", action="store_true", default=True)
    ap.add_argument("--no_plot", action="store_false", dest="plot")
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--save_path", type=str, default="checkpoints/rpet_ns_default.pt")
    ap.add_argument("--out_dir", type=str, default="outputs_rpet")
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
    print("FINAL R-PET METRICS")
    print("=" * 80)
    print(f"Parameters:              {metrics['n_params']:,}")
    if "Re_est_final" in metrics:
        print(f"Estimated Re:            {metrics['Re_est_final']:.6f}")
        print(f"Estimated nu:            {metrics['nu_est_final']:.8f}")
    print(f"Rel-L2 avg:              {metrics['rel_l2_avg']:.6f}")
    print(f"Rel-L2 u/v/p:            {metrics['rel_l2_u']:.6f} / {metrics['rel_l2_v']:.6f} / {metrics['rel_l2_p']:.6f}")
    print(f"PSNR avg:                {metrics['psnr_avg']:.2f} dB")
    print(f"Known PDE residual:      {metrics['known_pde_residual']:.6e}")
    print(f"Corrected PDE residual:  {metrics['corrected_pde_residual']:.6e}")
    print(f"Missing physics norm:    {metrics['missing_physics_norm']:.6e}")
    if metrics["avg_step_time_s"] is not None:
        print(f"Avg step time:           {metrics['avg_step_time_s']:.3f} s")
    print("=" * 80 + "\n")

    if args.save_path:
        metrics_path = args.save_path.replace(".pt", "_metrics.npy")
        np.save(metrics_path, metrics, allow_pickle=True)
        print(f"Saved metrics to: {metrics_path}")

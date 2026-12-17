#!/usr/bin/env python3
"""
PINNs for Navier-Stokes  (Sparse Reconstruction)
=================================================

As 0703.py, modified to match RPET paper


Physics-Informed Neural Network that maps (x, y, t) -> (u, v, p) directly,
trained on sparse observations + PDE collocation residuals.

Matches the evaluation framework of siren_navier_stokes_1214.py and
pat_train_navier_stokes_0221.py:
  - Same dataset  (cylinder_nektar_wake.mat)
  - Same metrics  (Rel-L2, PSNR, PDE residual, MSE per component)
  - Same FLOPs accounting convention  (MACs x2, fwd only reported)
  - Same step-time / total-train-time tracking
  - Same checkpoint format  (model, step, history, metrics)
  - Same final metrics print block layout

Usage
-----
python PINNs_navier_stokes_0707.py --Re 100 --true_Re 100 --estimate_Re --Re_init 20 --Re_min 1 --Re_max 300 --n_train 100 --n_colloc 5000 --steps 20000 --seed 0 --data_path ../cylinder_nektar_wake.mat --save_path ./results/pinn0703_sparsity_n100_seed0/ckpt.pt
"""

import os
import math
import time
import argparse
import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed: int = 0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# FLOPs Estimation
# =============================================================================

def estimate_flops(hidden_dim: int, n_layers: int, n_query: int) -> int:
    """
    Estimate FLOPs for one PINN forward pass.

    Architecture:
        Linear(3 -> H) + activation          [input layer]
        (n_layers - 1) x Linear(H -> H) + activation  [hidden layers]
        Linear(H -> 3)                        [output layer]

    MACs counted as 2 FLOPs each (multiply-accumulate convention).

    Args:
        hidden_dim : width H of each layer
        n_layers   : number of hidden layers (excluding output)
        n_query    : number of query / collocation points (batch)

    Returns:
        Total FLOPs (int)
    """
    flops = 0
    # Input layer: 3 -> H
    flops += n_query * 2 * 3 * hidden_dim
    # Hidden layers: H -> H  (n_layers - 1 additional hidden layers)
    for _ in range(n_layers - 1):
        flops += n_query * 2 * hidden_dim * hidden_dim
    # Output layer: H -> 3
    flops += n_query * 2 * hidden_dim * 3
    return flops


# =============================================================================
# Model
# =============================================================================

class FCBlock(nn.Module):
    """One fully-connected layer + activation."""
    def __init__(self, in_features: int, out_features: int,
                 activation: str = "tanh"):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        nn.init.xavier_uniform_(self.linear.weight,
                                gain=nn.init.calculate_gain(activation))
        nn.init.zeros_(self.linear.bias)

        if activation == "tanh":
            self.act = nn.Tanh()
        elif activation == "sin":
            self.act = Sin()
        elif activation == "swish":
            self.act = nn.SiLU()
        elif activation == "gelu":
            self.act = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x):
        return self.act(self.linear(x))


class Sin(nn.Module):
    """Sine activation (used when --activation sin)."""
    def forward(self, x):
        return torch.sin(x)


class PINN(nn.Module):
    """
    Fully-connected PINN:  (x, y, t) -> (u, v, p).

    Supports tanh (classic), sin, swish, gelu activations.
    Input is optionally normalised to [-1, 1] using stored statistics.
    """

    def __init__(self, hidden_dim: int = 256, n_layers: int = 6,
                 activation: str = "tanh"):
        super().__init__()

        layers = [FCBlock(3, hidden_dim, activation)]
        for _ in range(n_layers - 1):
            layers.append(FCBlock(hidden_dim, hidden_dim, activation))
        self.hidden = nn.Sequential(*layers)

        self.out = nn.Linear(hidden_dim, 3)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        # Input normalisation statistics (set via register_buffer after data load)
        self.register_buffer("xyt_mean", torch.zeros(3))
        self.register_buffer("xyt_std",  torch.ones(3))

    def set_normalisation(self, xyt_np: np.ndarray):
        """Compute and store mean/std from training coordinates."""
        mean = xyt_np.mean(axis=0).astype(np.float32)
        std  = xyt_np.std(axis=0).astype(np.float32) + 1e-8
        self.xyt_mean.copy_(torch.from_numpy(mean))
        self.xyt_std.copy_(torch.from_numpy(std))

    def normalise(self, xyt: torch.Tensor) -> torch.Tensor:
        return (xyt - self.xyt_mean) / self.xyt_std

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyt : (..., 3)  raw (x, y, t) coordinates
        Returns:
            out : (..., 3)  predicted (u, v, p)
        """
        h = self.normalise(xyt)
        h = self.hidden(h)
        return self.out(h)


# =============================================================================
# Dataset
# =============================================================================

class CylinderWakeData:
    """Loader for cylinder_nektar_wake.mat — identical to SIREN/PAT version."""

    def __init__(self, mat_path: str, seed: int = 0):
        data = scipy.io.loadmat(mat_path)
        self.U_star = data["U_star"]   # (N, 2, T)
        self.p_star = data["p_star"]   # (N, T)
        self.X_star = data["X_star"]   # (N, 2)
        self.t_star = data["t"]        # (T, 1)

        self.N = self.X_star.shape[0]
        self.T = self.t_star.shape[0]

        # Flatten all space-time points
        XX = np.tile(self.X_star[:, 0:1], (1, self.T))   # (N, T)
        YY = np.tile(self.X_star[:, 1:2], (1, self.T))
        TT = np.tile(self.t_star, (1, self.N)).T          # (N, T)

        self.x = XX.flatten()[:, None]
        self.y = YY.flatten()[:, None]
        self.t = TT.flatten()[:, None]
        self.u = self.U_star[:, 0, :].flatten()[:, None]
        self.v = self.U_star[:, 1, :].flatten()[:, None]
        self.p = self.p_star.flatten()[:, None]

        self.NT = self.x.shape[0]
        self.rng = np.random.RandomState(seed)

    def get_training_data(self, n_train: int):
        """Random sparse sample across all space-time."""
        idx = self.rng.choice(self.NT, n_train, replace=False)
        xyt = np.concatenate([self.x[idx], self.y[idx], self.t[idx]], axis=1)
        uvp = np.concatenate([self.u[idx], self.v[idx], self.p[idx]], axis=1)
        return xyt, uvp

    def get_collocation_points(self, n_colloc: int):
        """Fresh random collocation sample (for PDE residual)."""
        idx = self.rng.choice(self.NT, n_colloc, replace=False)
        xyt = np.concatenate([self.x[idx], self.y[idx], self.t[idx]], axis=1)
        return xyt

    def get_snapshot(self, t_idx: int):
        """Full spatial snapshot at a single time index."""
        x = self.X_star[:, 0:1]
        y = self.X_star[:, 1:2]
        t = np.full_like(x, self.t_star[t_idx, 0])
        u = self.U_star[:, 0, t_idx:t_idx + 1]
        v = self.U_star[:, 1, t_idx:t_idx + 1]
        p = self.p_star[:, t_idx:t_idx + 1]
        xyt = np.concatenate([x, y, t], axis=1)
        uvp = np.concatenate([u, v, p], axis=1)
        return xyt, uvp


# =============================================================================
# PDE Residuals  (Navier-Stokes, incompressible 2-D)
# =============================================================================

def ns_residuals(uvp: torch.Tensor, xyt: torch.Tensor, nu: float):
    """
    Compute NS momentum + continuity residuals via autograd.

    Args:
        uvp : (N, 3) predicted (u, v, p)  — must have grad_fn through xyt
        xyt : (N, 3) input coords with requires_grad=True
        nu  : kinematic viscosity (1/Re)

    Returns:
        r_u, r_v, r_c  each (N, 1)
    """
    u = uvp[..., 0:1]
    v = uvp[..., 1:2]
    p = uvp[..., 2:3]

    def grad1(f):
        return torch.autograd.grad(
            f, xyt, grad_outputs=torch.ones_like(f),
            create_graph=True, retain_graph=True
        )[0]

    gu = grad1(u);   u_x, u_y, u_t = gu[..., 0:1], gu[..., 1:2], gu[..., 2:3]
    gv = grad1(v);   v_x, v_y, v_t = gv[..., 0:1], gv[..., 1:2], gv[..., 2:3]
    gp = grad1(p);   p_x, p_y      = gp[..., 0:1], gp[..., 1:2]

    u_xx = grad1(u_x)[..., 0:1]
    u_yy = grad1(u_y)[..., 1:2]
    v_xx = grad1(v_x)[..., 0:1]
    v_yy = grad1(v_y)[..., 1:2]

    r_u = u_t + u * u_x + v * u_y + p_x - nu * (u_xx + u_yy)
    r_v = v_t + u * v_x + v * v_y + p_y - nu * (v_xx + v_yy)
    r_c = u_x + v_y

    return r_u, r_v, r_c


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def _predict(model: PINN, xyt: torch.Tensor,
             batch: int = 8192) -> np.ndarray:
    """Chunked forward pass to avoid OOM on large snapshots."""
    parts = []
    for i in range(0, xyt.shape[0], batch):
        parts.append(model(xyt[i:i + batch]).cpu().numpy())
    return np.concatenate(parts, axis=0)


def eval_full_snapshot(model: PINN, xyt_test: torch.Tensor,
                       uvp_test_np: np.ndarray,
                       nu: float,
                       residual_batch_size: int = 1000) -> dict:
    """
    Full evaluation on a spatial snapshot.

    Computes MSE, Rel-L2, PSNR, and PDE residual —
    identical interface to the SIREN version.
    """
    model.eval()

    pred = _predict(model, xyt_test)   # (N, 3)  numpy
    true = uvp_test_np                 # (N, 3)  numpy

    # --- per-component MSE ---
    mse_u = float(np.mean((pred[:, 0] - true[:, 0]) ** 2))
    mse_v = float(np.mean((pred[:, 1] - true[:, 1]) ** 2))
    mse_p = float(np.mean((pred[:, 2] - true[:, 2]) ** 2))
    mse_total = (mse_u + mse_v + mse_p) / 3.0

    # --- Relative L2 ---
    def rel_l2(p, t):
        return float(np.linalg.norm(p - t, 2) / (np.linalg.norm(t, 2) + 1e-10))

    rel_l2_u   = rel_l2(pred[:, 0], true[:, 0])
    rel_l2_v   = rel_l2(pred[:, 1], true[:, 1])
    rel_l2_p   = rel_l2(pred[:, 2], true[:, 2])
    rel_l2_avg = (rel_l2_u + rel_l2_v + rel_l2_p) / 3.0

    # --- PSNR ---
    def psnr(p, t):
        mse = np.mean((p - t) ** 2)
        if mse == 0:
            return float('inf')
        return float(20 * np.log10(np.max(np.abs(t)) / (np.sqrt(mse) + 1e-10)))

    psnr_u   = psnr(pred[:, 0], true[:, 0])
    psnr_v   = psnr(pred[:, 1], true[:, 1])
    psnr_p   = psnr(pred[:, 2], true[:, 2])
    psnr_avg = (psnr_u + psnr_v + psnr_p) / 3.0

    # --- PDE residuals (batched) ---
    N = xyt_test.shape[0]
    residual_losses = []
    device = xyt_test.device

    with torch.enable_grad():
        for i in range(0, N, residual_batch_size):
            xyt_b = (xyt_test[i:i + residual_batch_size]
                     .clone().detach().requires_grad_(True))
            uvp_b = model(xyt_b)
            r_u, r_v, r_c = ns_residuals(uvp_b, xyt_b, nu)
            res_loss = (r_u.square().mean() +
                        r_v.square().mean() +
                        r_c.square().mean()).item()
            residual_losses.append(res_loss)
            del xyt_b, uvp_b
            torch.cuda.empty_cache()

    pde_residual = float(np.mean(residual_losses))

    return {
        "mse_u": mse_u, "mse_v": mse_v, "mse_p": mse_p, "mse_total": mse_total,
        "rel_l2_u": rel_l2_u, "rel_l2_v": rel_l2_v, "rel_l2_p": rel_l2_p,
        "rel_l2_avg": rel_l2_avg,
        "psnr_u": psnr_u, "psnr_v": psnr_v, "psnr_p": psnr_p, "psnr_avg": psnr_avg,
        "pde_residual": pde_residual,
        "uvp_pred": pred,
        "uvp_true": true,
    }


# =============================================================================
# Plotting
# =============================================================================

def plot_results(res: dict, history: dict, args, save_dir: str):
    """Training curves + prediction / error maps, matching SIREN layout."""
    os.makedirs(save_dir, exist_ok=True)

    # --- 1. Training curves ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.semilogy(history["step"], history["loss"])
    ax.set_title("Total Loss")
    ax.set_xlabel("Step")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.semilogy(history["step"], history["data_loss"], label="Data")
    ax.semilogy(history["step"], history["pde_loss"],  label="PDE")
    ax.set_title("Loss Components")
    ax.set_xlabel("Step")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.semilogy(history["step"], history["test_mse"])
    ax.set_title("Test MSE")
    ax.set_xlabel("Step")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.text(0.5, 0.5,
            f"Final Test MSE:\n{history['test_mse'][-1]:.3e}",
            ha='center', va='center', fontsize=14,
            transform=ax.transAxes)
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    # --- 2. Prediction / error maps ---
    x        = res["x"]
    y        = res["y"]
    uvp_true = res["uvp_true"]
    uvp_pred = res["uvp_pred"]

    xu = np.unique(np.round(x, 10))
    yu = np.unique(np.round(y, 10))
    nx, ny = len(xu), len(yu)

    try:
        x_to_i = {v: i for i, v in enumerate(xu)}
        y_to_j = {v: j for j, v in enumerate(yu)}

        def to_grid(values):
            grid = np.full((ny, nx), np.nan)
            for xi, yi, val in zip(np.round(x, 10), np.round(y, 10), values):
                grid[y_to_j[yi], x_to_i[xi]] = val
            return grid

        is_grid = True
    except Exception:
        is_grid = False

    fig, axes = plt.subplots(3, 3, figsize=(14, 10))

    for i, var in enumerate(['u', 'v', 'p']):
        true_val = uvp_true[:, i]
        pred_val = uvp_pred[:, i]
        err_val  = np.abs(pred_val - true_val)

        if is_grid:
            extent = [xu.min(), xu.max(), yu.min(), yu.max()]
            for col, (grid, title, cmap) in enumerate([
                (to_grid(true_val), f'{var} (True)',      'viridis'),
                (to_grid(pred_val), f'{var} (Pred)',      'viridis'),
                (to_grid(err_val),  f'{var} (Abs Error)', 'hot'),
            ]):
                ax = axes[i, col]
                im = ax.imshow(grid, origin='lower', aspect='auto',
                               extent=extent, cmap=cmap,
                               interpolation='bilinear')
                ax.set_title(title)
                ax.set_xlabel('x')
                ax.set_ylabel('y')
                plt.colorbar(im, ax=ax)
        else:
            for col, (vals, title, cmap) in enumerate([
                (true_val, f'{var} (True)',      'viridis'),
                (pred_val, f'{var} (Pred)',      'viridis'),
                (err_val,  f'{var} (Abs Error)', 'hot'),
            ]):
                ax = axes[i, col]
                sc = ax.scatter(x, y, c=vals, s=3, cmap=cmap)
                ax.set_title(title)
                ax.set_xlabel('x')
                ax.set_ylabel('y')
                plt.colorbar(sc, ax=ax)

    plt.suptitle(
        f"PINN | MSE={res['mse_total']:.3e} | t_index={args.test_t_idx}",
        y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'predictions.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved plots to {save_dir}/")


# =============================================================================
# Training
# =============================================================================

def train_pinn(args):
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

        nu = float(current_Re_nu()[1].detach().cpu())
    else:
        raw_Re = None

        def current_Re_nu():
            Re_fixed = torch.tensor(args.Re, device=device, dtype=torch.float32)
            return Re_fixed, 1.0 / Re_fixed

        nu = 1.0 / args.Re

    # ---- fixed sparse training observations ----
    xyt_train_np, uvp_train_np = data.get_training_data(args.n_train)
    xyt_train = torch.tensor(xyt_train_np, dtype=torch.float32, device=device)
    uvp_train = torch.tensor(uvp_train_np, dtype=torch.float32, device=device)

    # ---- test / evaluation snapshot ----
    xyt_test_np, uvp_test_np = data.get_snapshot(args.test_t_idx)
    xyt_test = torch.tensor(xyt_test_np, dtype=torch.float32, device=device)
    uvp_test = torch.tensor(uvp_test_np, dtype=torch.float32, device=device)

    # ---- model ----
    model = PINN(hidden_dim=args.hidden_dim,
                 n_layers=args.n_layers,
                 activation=args.activation).to(device)
    model.set_normalisation(xyt_train_np)

    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=args.lr,
                                 weight_decay=args.weight_decay)
    if args.estimate_Re:
        optimizer.add_param_group({"params": [raw_Re], "lr": args.lr_Re, "weight_decay": 0.0})

    # Optional cosine decay
    if args.use_lr_decay:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.steps, eta_min=args.lr * 0.01)
    else:
        scheduler = None

    # ---- counts / FLOPs ----
    n_params = sum(p.numel() for p in model.parameters())
    flops_per_fwd  = estimate_flops(args.hidden_dim, args.n_layers, args.n_train)
    flops_per_step = flops_per_fwd * 3   # rough backward ≈ 2x forward

    print(f"\n{'='*80}")
    print("PINN for 2D Navier-Stokes  (Sparse Reconstruction)")
    print(f"{'='*80}")
    print(f"Device:            {device}")
    print(f"Re={args.Re}  ->  nu={nu:.6f}")
    if args.estimate_Re:
        print(f"Estimating Re in [{args.Re_min}, {args.Re_max}] | init Re={float(current_Re_nu()[0].detach().cpu()):.4f}")
    print(f"Training points:   {args.n_train}  (fixed sparse observations)")
    print(f"Collocation pts:   {args.n_colloc}  (sampled each step)")
    print(f"Test snapshot:     t_idx={args.test_t_idx}")
    print(f"Architecture:      FC  hidden_dim={args.hidden_dim}, "
          f"n_layers={args.n_layers}, activation={args.activation}")
    print(f"Loss weights:      w_data={args.w_data}, w_pde={args.w_pde}")
    print(f"Model parameters:  {n_params:,}")
    print(f"FLOPs/fwd (est.):  {flops_per_fwd  / 1e9:.3f} GFLOPs")
    print(f"FLOPs/step (est.): {flops_per_step / 1e9:.3f} GFLOPs")
    print(f"Steps: {args.steps}  |  LR: {args.lr}")
    print(f"{'='*80}\n")

    history = {
        "step": [], "loss": [], "data_loss": [], "pde_loss": [],
        "test_mse": [], "step_time_s": [], "Re_est": [], "nu_est": [],
    }
    best_test  = float('inf')
    t0         = time.time()

    for step in range(1, args.steps + 1):
        step_t0 = time.time()
        model.train()
        optimizer.zero_grad()

        # ---- data loss on sparse observations ----
        pred_obs  = model(xyt_train)
        loss_data = F.mse_loss(pred_obs, uvp_train)

        # ---- PDE residual loss on collocation points ----
        if args.w_pde > 0:
            xyt_col_np = data.get_collocation_points(args.n_colloc)
            xyt_col    = torch.tensor(xyt_col_np, dtype=torch.float32,
                                      device=device).requires_grad_(True)
            pred_col   = model(xyt_col)
            Re_cur, nu_cur = current_Re_nu()
            r_u, r_v, r_c = ns_residuals(pred_col, xyt_col, nu_cur)
            loss_pde  = (r_u.square().mean() +
                         r_v.square().mean() +
                         r_c.square().mean())
        else:
            loss_pde = torch.tensor(0.0, device=device)

        loss = args.w_data * loss_data + args.w_pde * loss_pde

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        step_elapsed = time.time() - step_t0

        if step % args.print_every == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                test_mse = F.mse_loss(model(xyt_test), uvp_test).item()
            model.train()

            Re_now, nu_now = current_Re_nu()
            Re_now = float(Re_now.detach().cpu())
            nu_now = float(nu_now.detach().cpu())

            lr_now = optimizer.param_groups[0]['lr']
            print(f"[{step:06d}] loss={loss.item():.3e} | "
                  f"data={loss_data.item():.3e} | pde={loss_pde.item():.3e} | "
                  f"test_mse={test_mse:.3e} | Re_est={Re_now:.4f} | "
                  f"nu_est={nu_now:.6f} | lr={lr_now:.2e} | "
                  f"step_time={step_elapsed:.2f}s")

            history["step"].append(step)
            history["loss"].append(loss.item())
            history["data_loss"].append(loss_data.item())
            history["pde_loss"].append(loss_pde.item())
            history["test_mse"].append(test_mse)
            history["step_time_s"].append(step_elapsed)
            history["Re_est"].append(Re_now)
            history["nu_est"].append(nu_now)

            if test_mse < best_test:
                best_test = test_mse
                if args.save_path:
                    os.makedirs(
                        os.path.dirname(args.save_path) or ".", exist_ok=True)
                    torch.save({
                        'model':    model.state_dict(),
                        'step':     step,
                        'test_mse': best_test,
                        'history':  history,
                        'Re_est':   Re_now,
                        'nu_est':   nu_now,
                    }, args.save_path)

    total_train_time_s   = time.time() - t0
    total_train_time_min = total_train_time_s / 60.0
    print(f"\nDone!  Best test MSE: {best_test:.3e} | "
          f"Total train time: {total_train_time_min:.1f} min")

    # ==========================================================================
    # Final evaluation
    # ==========================================================================
    model.eval()
    Re_final, nu_final = current_Re_nu()
    Re_final = float(Re_final.detach().cpu())
    nu_final = float(nu_final.detach().cpu())
    res = eval_full_snapshot(
        model, xyt_test, uvp_test_np, nu_final,
        residual_batch_size=args.residual_batch_size)

    avg_step_time_s = (float(np.mean(history["step_time_s"]))
                       if history["step_time_s"] else None)

    metrics = {
        'n_params':               n_params,
        'flops_forward_GFLOPs':   flops_per_fwd / 1e9,
        'total_train_time_min':   total_train_time_min,
        'avg_step_time_s':        avg_step_time_s,
        'rel_l2_u':               res['rel_l2_u'],
        'rel_l2_v':               res['rel_l2_v'],
        'rel_l2_p':               res['rel_l2_p'],
        'rel_l2_avg':             res['rel_l2_avg'],
        'psnr_u':                 res['psnr_u'],
        'psnr_v':                 res['psnr_v'],
        'psnr_p':                 res['psnr_p'],
        'psnr_avg':               res['psnr_avg'],
        'pde_residual':           res['pde_residual'],
        'mse_u':                  res['mse_u'],
        'mse_v':                  res['mse_v'],
        'mse_p':                  res['mse_p'],
        'mse_total':              res['mse_total'],
        'train_error':            history['loss'][-1] if history['loss'] else None,
        'Re_est':                 Re_final,
        'nu_est':                 nu_final,
    }

    # ---- print block (matches PAT / SIREN layout exactly) ----
    print(f"\n{'='*80}")
    print("FINAL EVALUATION METRICS")
    print(f"{'='*80}")
    print(f"Parameters:            {metrics['n_params']:,}")
    print(f"FLOPs (fwd):           {metrics['flops_forward_GFLOPs']:.3f} GFLOPs")
    print(f"Total train time:      {metrics['total_train_time_min']:.1f} min")
    if avg_step_time_s is not None:
        print(f"Avg step time:         {avg_step_time_s:.3f} s/step")
    print(f"\nRel-L2 (u):            {metrics['rel_l2_u']:.6f}")
    print(f"Rel-L2 (v):            {metrics['rel_l2_v']:.6f}")
    print(f"Rel-L2 (p):            {metrics['rel_l2_p']:.6f}")
    print(f"Rel-L2 (avg):          {metrics['rel_l2_avg']:.6f}")
    print(f"\nPSNR (u):              {metrics['psnr_u']:.2f} dB")
    print(f"PSNR (v):              {metrics['psnr_v']:.2f} dB")
    print(f"PSNR (p):              {metrics['psnr_p']:.2f} dB")
    print(f"PSNR (avg):            {metrics['psnr_avg']:.2f} dB")
    print(f"\nPDE Residual:          {metrics['pde_residual']:.6e}")
    if args.estimate_Re:
        print(f"Estimated Re:          {metrics['Re_est']:.6f}")
        print(f"Estimated nu:          {metrics['nu_est']:.8f}")
    if metrics['train_error'] is not None:
        print(f"Train Error (final):   {metrics['train_error']:.6e}")
    print(f"MSE (u/v/p/total):     "
          f"{metrics['mse_u']:.3e} / {metrics['mse_v']:.3e} / "
          f"{metrics['mse_p']:.3e} / {metrics['mse_total']:.3e}")
    print(f"{'='*80}\n")

    # ---- save metrics into checkpoint ----
    if args.save_path and os.path.isfile(args.save_path):
        ckpt = torch.load(args.save_path)
        ckpt['metrics'] = metrics
        torch.save(ckpt, args.save_path)
        print(f"Saved metrics to checkpoint: {args.save_path}")

    # ---- plots ----
    save_dir = os.path.join(
        os.path.dirname(args.save_path) or ".", 'pinn_plots')
    plot_results({
        'x':        xyt_test[:, 0].cpu().numpy(),
        'y':        xyt_test[:, 1].cpu().numpy(),
        'uvp_true': uvp_test_np,
        'uvp_pred': res['uvp_pred'],
        'mse_total': metrics['mse_total'],
    }, history, args, save_dir)

    return model, history, metrics


# =============================================================================
# Args
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser(
        description="PINN for 2D Navier-Stokes sparse reconstruction")

    # Data
    ap.add_argument("--data_path",  type=str,   default="./cylinder_nektar_wake.mat")
    ap.add_argument("--device",     type=str,   default="cuda")
    ap.add_argument("--seed",       type=int,   default=0)

    # Physics
    ap.add_argument("--Re",         type=float, default=100.0,
                    help="Reynolds number; nu = 1/Re")
    ap.add_argument("--estimate_Re", action="store_true")
    ap.add_argument("--Re_init",    type=float, default=20.0)
    ap.add_argument("--random_Re_init", action="store_true")
    ap.add_argument("--Re_min",     type=float, default=1.0)
    ap.add_argument("--Re_max",     type=float, default=300.0)
    ap.add_argument("--lr_Re",      type=float, default=1e-3)

    # Data sampling
    ap.add_argument("--n_train",    type=int,   default=2500,
                    help="Sparse observation points (fixed throughout training)")
    ap.add_argument("--n_colloc",   type=int,   default=5000,
                    help="PDE collocation points sampled each step")
    ap.add_argument("--test_t_idx", type=int,   default=100,
                    help="Time index for evaluation snapshot")

    # Architecture
    ap.add_argument("--hidden_dim", type=int,   default=256,
                    help="Width of each hidden layer")
    ap.add_argument("--n_layers",   type=int,   default=6,
                    help="Number of hidden layers")
    ap.add_argument("--activation", type=str,   default="tanh",
                    choices=["tanh", "sin", "swish", "gelu"],
                    help="Hidden-layer activation function")

    # Loss weights
    ap.add_argument("--w_data",     type=float, default=1.0,
                    help="Weight on data (observation) MSE loss")
    ap.add_argument("--w_pde",      type=float, default=1.0,
                    help="Weight on PDE residual loss")

    # Optimisation
    ap.add_argument("--steps",         type=int,   default=5000)
    ap.add_argument("--lr",            type=float, default=1e-3)
    ap.add_argument("--weight_decay",  type=float, default=1e-4)
    ap.add_argument("--grad_clip",     type=float, default=1.0)
    ap.add_argument("--use_lr_decay",  action="store_true", default=False,
                    help="Enable cosine LR decay")

    # Logging / saving
    ap.add_argument("--print_every",          type=int, default=100)
    ap.add_argument("--residual_batch_size",  type=int, default=1000,
                    help="Batch size for PDE residual evaluation (avoids OOM)")
    ap.add_argument("--save_path", type=str,
                    default="checkpoints/pinn_ns.pt")

    return ap.parse_args()


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    args = parse_args()
    train_pinn(args)
#!/usr/bin/env python3
"""
Discrepancy-Augmented PAT for 2D Navier-Stokes (Cylinder Wake)
===============================================================
PARAMETER ESTIMATION VARIANT — viscosity ν is learnable.

The wrapper model now exposes ν̂ = softplus(rho), a positive learnable scalar.
The PDE residual reads
    F(u; ν̂) + Δ(x,y,t)    (ADAPT, --delta_on)
    F(u; ν̂)               (PET,   --delta_off)
Δ is structured by R_smooth + R_loc + R_orth as before.

To exercise the identifiability story you can inject a *known* model
misspecification term f(x,y,t) that the model is NOT informed about, via
--miss_strength.  The residual the model minimises stays the same, but the
true physics is now  F(u; ν_true) + f = 0, so PET's ν̂ will drift to absorb f
while ADAPT's ν̂ + Δ split should keep ν̂ near ν_true.

Usage
-----
ADAPT, learn ν, no injected misspecification:
  python train_paramest.py --delta_on --n_train 2500 --steps 8000 \\
      --nu_init 0.005 --device cuda

PET, learn ν, no misspecification (baseline):
  python train_paramest.py --delta_off --n_train 2500 --steps 8000 \\
      --nu_init 0.005 --device cuda

ADAPT with injected misspecification (the headline experiment):
  python train_paramest.py --delta_on --miss_strength 0.05 \\
      --steps 8000 --nu_init 0.005 --device cuda

Set --delta_off to recover pure PET parameter estimation.
"""

import os
import math
import time
import argparse
import random
import numpy as np
import scipy.io

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from utils import CylinderWakeData, to_device, set_seed, ensure_dir

from model import (
    PATConfig, LayerNorm, PhysSelfAttention, PATBlock,
    CrossAttention, SIRENLayer, FiLMHyper,
)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-output FiLM-SIREN  (same as training script, kept self-contained)
# ─────────────────────────────────────────────────────────────────────────────
class FiLMSIRENMulti(nn.Module):
    def __init__(self, in_dim, width, depth, omega0,
                 hyper_in_dim, hyper_hidden, out_dim=3):
        super().__init__()
        self.hyper = FiLMHyper(hyper_in_dim, hyper_hidden, depth, width)
        layers = [SIRENLayer(in_dim, width, omega0=omega0, is_first=True)]
        for _ in range(depth - 2):
            layers.append(SIRENLayer(width, width, omega0=omega0, is_first=False))
        self.layers = nn.ModuleList(layers)
        self.final = nn.Linear(width, out_dim)
        with torch.no_grad():
            self.final.weight.uniform_(
                -math.sqrt(6 / width) / omega0,
                 math.sqrt(6 / width) / omega0)

    def forward(self, x, g, cglob):
        B, Nq, _ = x.shape
        g_in = torch.cat([g, cglob.expand(B, Nq, -1)], dim=-1)
        gammas, betas, omegas = self.hyper(g_in)
        h = self.layers[0](x)
        for i, layer in enumerate(self.layers[1:], start=1):
            h = gammas[i] * h + betas[i]
            h = torch.sin(omegas[i] * layer.linear(h))
        return self.final(h)


# ─────────────────────────────────────────────────────────────────────────────
# PAT backbone  (2D NS, 'physics' / 'pure' / 'streamfunction')
# ─────────────────────────────────────────────────────────────────────────────
class PATModelNS(nn.Module):
    def __init__(self, cfg: PATConfig, out_dim: int = 3, mode: str = 'direct'):
        super().__init__()
        self.cfg  = cfg
        self.mode = mode
        if mode == 'streamfunction':
            out_dim = 2

        self.patch_embed = nn.Linear(cfg.d_patch, cfg.n_embd, bias=cfg.bias)
        self.pos_enc     = nn.Linear(cfg.d_pos,   cfg.n_embd, bias=cfg.bias)
        self.cls         = nn.Parameter(torch.randn(1, 1, cfg.n_embd) * 0.02)

        self.blocks  = nn.ModuleList([
            PATBlock(cfg.n_embd, cfg.n_head, cfg.dropout, cfg.bias,
                     cfg.use_gradient_checkpointing)
            for _ in range(cfg.n_layer)])
        self.ln_ctx  = LayerNorm(cfg.n_embd, bias=cfg.bias)

        query_dim = 128
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_pos, query_dim), nn.GELU(),
            nn.Linear(query_dim, query_dim))
        self.cross = CrossAttention(
            q_dim=query_dim, ctx_dim=cfg.n_embd, out_dim=cfg.n_embd,
            n_head=cfg.n_head, bias=cfg.bias, dropout=cfg.dropout)
        self.inr = FiLMSIRENMulti(
            in_dim=query_dim, width=128, depth=4, omega0=30.0,
            hyper_in_dim=cfg.n_embd + cfg.n_embd, hyper_hidden=256,
            out_dim=out_dim)

        self.register_buffer("neg_inf",       torch.tensor(float("-inf")))
        self.register_buffer("neg_inf_value", torch.tensor(-1e9))

    # ------------------------------------------------------------------
    def diffusion_bias_2d(self, ctx_pos: torch.Tensor) -> torch.Tensor:
        if self.mode == 'pure' or self.cfg.alpha == 0.0:
            B, P, _ = ctx_pos.shape
            return torch.zeros(B, 1, P, P, device=ctx_pos.device)
        B, P, _ = ctx_pos.shape
        x = ctx_pos[..., 0:1]
        y = ctx_pos[..., 1:2]
        t = ctx_pos[..., 2:3]
        r2 = (x - x.transpose(1,2))**2 + (y - y.transpose(1,2))**2
        dt = t - t.transpose(1,2)
        nu = torch.clamp(torch.tensor(self.cfg.nu_bar, device=ctx_pos.device), min=1e-8)
        safe_dt = torch.clamp(dt, min=1e-6)
        logG = (-torch.log(torch.clamp(4*math.pi*nu*safe_dt, min=1e-10))
                - torch.clamp(r2, min=1e-10) / torch.clamp(4*nu*safe_dt, min=1e-10))
        logG = torch.clamp(logG, min=-50, max=50)
        logG = torch.where(dt > 0, self.cfg.alpha * logG, self.neg_inf)
        return logG.unsqueeze(1)

    # ------------------------------------------------------------------
    def encode_context(self, ctx_feats, ctx_pos):
        B, P, _ = ctx_feats.shape
        e   = self.patch_embed(ctx_feats) + self.pos_enc(ctx_pos)
        cls = self.cls.expand(B, -1, -1)
        C   = torch.cat([cls, e], dim=1)

        gamma      = self.diffusion_bias_2d(ctx_pos)
        gamma_full = gamma.new_zeros(B, 1, P+1, P+1)
        gamma_full[:, :, 1:, 1:] = gamma

        for blk in self.blocks:
            C = blk(C, gamma_bias=gamma_full)
        C = self.ln_ctx(C)
        return C[:, 1:, :], C[:, :1, :]          # C_ctx, cglob

    # ------------------------------------------------------------------
    def forward(self, ctx_feats, ctx_pos, xyt_q):
        C, cglob = self.encode_context(ctx_feats, ctx_pos)
        phi = self.ff(xyt_q)
        g   = self.cross(phi, C)
        return self.inr(phi, g, cglob), cglob     # (out, cglob)


# ─────────────────────────────────────────────────────────────────────────────
# Discrepancy network
# ─────────────────────────────────────────────────────────────────────────────
class DiscrepancyNet(nn.Module):
    """
    Lightweight MLP that predicts Delta(x,y,t) for each NS component.

    Architecture choices that encode physical priors:
      * ReLU activations  -> low-frequency bias  (no SIREN spectral richness)
      * Half the width/depth of the main INR     -> limited capacity prior
      * Conditioned on cglob                     -> instance-adaptivity
      * Output multiplied by chi(x,y,t)          -> spatial localization
    
    Output: Delta of shape (B, Nq, 3) matching (u,v,p).
    """
    def __init__(self, pos_dim: int = 3, glob_dim: int = 256,
                 hidden: int = 64, depth: int = 3, out_dim: int = 3,
                 sigma: float = 0.3):
        super().__init__()
        self.sigma   = sigma
        in_dim       = pos_dim + glob_dim

        layers = [nn.Linear(in_dim, hidden), nn.Tanh()]
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, out_dim)]
        self.net = nn.Sequential(*layers)

        # Small init so Delta starts near zero
        with torch.no_grad():
            for m in self.net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.1)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    def localization_window(self, xyt: torch.Tensor,
                            x_bounds=(1.0, 8.0),
                            y_bounds=(-2.0, 2.0)) -> torch.Tensor:
        """
        chi(x,y,t) in [0,1]: small near domain boundaries, ~1 in interior.
        We use 1 - exp(-d^2 / sigma^2) so chi->0 at the boundary.
        Only spatial boundaries are used (t=0 boundary not available in
        the cylinder wake dataset layout, so we skip it).
        """
        x = xyt[..., 0:1]
        y = xyt[..., 1:2]
        dx_lo = (x - x_bounds[0]).clamp(min=0.)
        dx_hi = (x_bounds[1] - x).clamp(min=0.)
        dy_lo = (y - y_bounds[0]).clamp(min=0.)
        dy_hi = (y_bounds[1] - y).clamp(min=0.)
        d2 = (dx_lo**2 + dx_hi**2 + dy_lo**2 + dy_hi**2)
        chi = 1.0 - torch.exp(-d2 / (self.sigma**2))
        return chi                                # (B, Nq, 1)

    # ------------------------------------------------------------------
    def forward(self, xyt_q: torch.Tensor, cglob: torch.Tensor) -> torch.Tensor:
        """
        xyt_q : (B, Nq, 3)
        cglob : (B, 1, n_embd)
        returns Delta: (B, Nq, 3)
        """
        B, Nq, _ = xyt_q.shape
        g = cglob.expand(B, Nq, -1)              # (B, Nq, n_embd)
        inp = torch.cat([xyt_q, g], dim=-1)      # (B, Nq, 3+n_embd)
        delta = self.net(inp)                    # (B, Nq, 3)
        chi   = self.localization_window(xyt_q) # (B, Nq, 1)
        return chi * delta


# ─────────────────────────────────────────────────────────────────────────────
# Full model: PAT backbone + discrepancy branch
# ─────────────────────────────────────────────────────────────────────────────
class LearnableViscosity(nn.Module):
    """
    Learnable, positive scalar viscosity.   ν̂ = softplus(ρ).

    The softplus parametrisation guarantees ν̂ > 0 without hard clipping,
    so gradients flow cleanly even when ν̂ is far from the truth.  At init,
    ρ is set so that softplus(ρ) ≈ nu_init.
    """
    def __init__(self, nu_init: float = 0.01):
        super().__init__()
        # softplus(x) = log(1+e^x);  invert: x = log(e^y − 1)
        # Use a numerically safe inverse for y small/large.
        y = max(float(nu_init), 1e-6)
        if y < 20.0:
            rho_init = math.log(math.expm1(y))
        else:
            rho_init = y                # softplus ≈ identity for large y
        self.rho = nn.Parameter(torch.tensor(rho_init, dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return F.softplus(self.rho)


class PATDiscrepancyNS(nn.Module):
    def __init__(self, cfg: PATConfig, mode: str = 'physics',
                 disc_hidden: int = 64, disc_depth: int = 3,
                 disc_sigma: float = 0.3, delta_off: bool = False,
                 learn_nu: bool = True, nu_init: float = 0.01):
        """
        delta_off=True   →  Pure PET (no Δ branch).  Forward returns Δ=0.
        delta_off=False  →  ADAPT (full discrepancy-augmented PAT).
        learn_nu=True    →  ν̂ is a learnable scalar parameter (parameter
                            estimation mode).  ν̂ is used only in the PDE
                            residual; the attention-bias ν̄ is still
                            cfg.nu_bar, a fixed architectural prior.
        learn_nu=False   →  ν is fixed at nu_init throughout.
        """
        super().__init__()
        self.delta_off = delta_off
        self.learn_nu  = learn_nu
        self.backbone  = PATModelNS(cfg, out_dim=3, mode=mode)
        if delta_off:
            self.disc = None
        else:
            self.disc = DiscrepancyNet(
                pos_dim  = cfg.d_pos,
                glob_dim = cfg.n_embd,
                hidden   = disc_hidden,
                depth    = disc_depth,
                sigma    = disc_sigma,
            )
        if learn_nu:
            self.viscosity = LearnableViscosity(nu_init=nu_init)
        else:
            self.register_buffer("_nu_fixed",
                                 torch.tensor(float(nu_init)))
            self.viscosity = None

    # ------------------------------------------------------------------
    @property
    def nu_hat(self) -> torch.Tensor:
        """Current viscosity estimate (tensor)."""
        return self.viscosity() if self.learn_nu else self._nu_fixed

    # ------------------------------------------------------------------
    def forward(self, ctx_feats, ctx_pos, xyt_q):
        """Returns (uvp_pred, delta, cglob).  delta is a zero tensor when
        the Δ branch is disabled."""
        uvp, cglob = self.backbone(ctx_feats, ctx_pos, xyt_q)
        if self.delta_off:
            B, Nq, _ = xyt_q.shape
            delta = torch.zeros(B, Nq, 3, device=xyt_q.device, dtype=uvp.dtype)
        else:
            delta = self.disc(xyt_q, cglob)
        return uvp, delta, cglob


# ─────────────────────────────────────────────────────────────────────────────
# NS residuals (direct mode)
# ─────────────────────────────────────────────────────────────────────────────
def ns_derivatives(uvp: torch.Tensor, xyt: torch.Tensor):
    """
    Compute all NS derivatives in one pass. Returns a dict that callers can
    reuse to form residuals (clean or augmented) and parameter sensitivities
    without redundant autograd calls.

    Keys: u, v, p, du_dx, du_dy, du_dt, dv_dx, dv_dy, dv_dt, dp_dx, dp_dy,
          d2u_dx2, d2u_dy2, d2v_dx2, d2v_dy2, lap_u, lap_v
    """
    u = uvp[..., 0:1]
    v = uvp[..., 1:2]
    p = uvp[..., 2:3]

    def grad(f):
        return torch.autograd.grad(
            f, xyt, grad_outputs=torch.ones_like(f),
            retain_graph=True, create_graph=True)[0]

    grads_u = grad(u)
    du_dx, du_dy, du_dt = grads_u[..., 0:1], grads_u[..., 1:2], grads_u[..., 2:3]

    grads_v = grad(v)
    dv_dx, dv_dy, dv_dt = grads_v[..., 0:1], grads_v[..., 1:2], grads_v[..., 2:3]

    grads_p = grad(p)
    dp_dx, dp_dy = grads_p[..., 0:1], grads_p[..., 1:2]

    # Second-order (Laplacian components)
    d2u_dx2 = torch.autograd.grad(
        du_dx, xyt, grad_outputs=torch.ones_like(du_dx),
        retain_graph=True, create_graph=True)[0][..., 0:1]
    d2u_dy2 = torch.autograd.grad(
        du_dy, xyt, grad_outputs=torch.ones_like(du_dy),
        retain_graph=True, create_graph=True)[0][..., 1:2]
    d2v_dx2 = torch.autograd.grad(
        dv_dx, xyt, grad_outputs=torch.ones_like(dv_dx),
        retain_graph=True, create_graph=True)[0][..., 0:1]
    d2v_dy2 = torch.autograd.grad(
        dv_dy, xyt, grad_outputs=torch.ones_like(dv_dy),
        retain_graph=True, create_graph=True)[0][..., 1:2]

    return {
        "u": u, "v": v, "p": p,
        "du_dx": du_dx, "du_dy": du_dy, "du_dt": du_dt,
        "dv_dx": dv_dx, "dv_dy": dv_dy, "dv_dt": dv_dt,
        "dp_dx": dp_dx, "dp_dy": dp_dy,
        "d2u_dx2": d2u_dx2, "d2u_dy2": d2u_dy2,
        "d2v_dx2": d2v_dx2, "d2v_dy2": d2v_dy2,
        "lap_u": d2u_dx2 + d2u_dy2,
        "lap_v": d2v_dx2 + d2v_dy2,
    }


def ns_residuals_from_derivs(d: dict, nu, delta: torch.Tensor = None):
    """
    Form NS residuals from a precomputed derivative dict.

        r_u = du/dt + u*du/dx + v*du/dy + dp/dx - nu*Lap(u)  [+ delta_u]
        r_v = dv/dt + u*dv/dx + v*dv/dy + dp/dy - nu*Lap(v)  [+ delta_v]
        r_c = du/dx + dv/dy

    `nu` may be a Python float (fixed viscosity) OR a 0-D torch.Tensor
    (learnable viscosity for parameter estimation).  Broadcasting handles
    both cases identically — the multiplication d["lap_u"] * nu just works.

    If delta is None, returns the *clean* residual F(u; nu).
    Continuity is never augmented.
    """
    u, v = d["u"], d["v"]
    r_u = (d["du_dt"] + u * d["du_dx"] + v * d["du_dy"] + d["dp_dx"]
           - nu * d["lap_u"])
    r_v = (d["dv_dt"] + u * d["dv_dx"] + v * d["dv_dy"] + d["dp_dy"]
           - nu * d["lap_v"])
    if delta is not None:
        r_u = r_u + delta[..., 0:1]
        r_v = r_v + delta[..., 1:2]
    r_c = d["du_dx"] + d["dv_dy"]
    return r_u, r_v, r_c


def ns_residuals_augmented(uvp: torch.Tensor, delta: torch.Tensor,
                           xyt: torch.Tensor, nu: float):
    """
    Backward-compat wrapper: computes all derivatives and returns the
    discrepancy-augmented residuals. Prefer ns_derivatives + ns_residuals_from_derivs
    in the training loop to avoid recomputing 2nd-order grads in reg_orth.
    """
    d = ns_derivatives(uvp, xyt)
    return ns_residuals_from_derivs(d, nu, delta=delta)


# ─────────────────────────────────────────────────────────────────────────────
# Structured discrepancy regularizers
# ─────────────────────────────────────────────────────────────────────────────
def reg_smooth(delta: torch.Tensor, xyt: torch.Tensor) -> torch.Tensor:
    """
    Penalize spatio-temporal gradients of Delta to enforce low-frequency bias.
    R_smooth = mean( ||grad_xy(Delta)||^2 + (dDelta/dt)^2 )
    """
    loss = torch.tensor(0.0, device=delta.device)
    for c in range(delta.shape[-1]):
        d = delta[..., c:c+1]
        g = torch.autograd.grad(
            d, xyt, grad_outputs=torch.ones_like(d),
            retain_graph=True, create_graph=True)[0]
        loss = loss + (g**2).mean()
    return loss / delta.shape[-1]


def reg_loc(delta: torch.Tensor) -> torch.Tensor:
    """Energy penalty; combined with the chi window -> boundary confinement."""
    return (delta**2).mean()


def reg_orth_from_derivs(delta: torch.Tensor, derivs: dict) -> torch.Tensor:
    """
    Parameter-sensitivity orthogonality w.r.t. nu, computed from a precomputed
    derivative dict (avoids recomputing 2nd-order autograd).

        s(x,t; nu) = dF(u; nu)/dnu  =  -Lap(u)   for the momentum equations.
        Penalty   = ( mean_j [s_j * delta_j] )^2  summed over u and v.

    NB: this is the (mean-of-product)^2 surrogate, not the full L^2 inner-
    product squared. It is sufficient to break the (delta, nu) identifiability
    degeneracy when delta has zero mean of its component along s, which is
    exactly the parametric ambiguity we want to remove.
    """
    s_u = -derivs["lap_u"]                # (B, Nq, 1)
    s_v = -derivs["lap_v"]
    proj_u = (s_u * delta[..., 0:1]).mean()
    proj_v = (s_v * delta[..., 1:2]).mean()
    return proj_u ** 2 + proj_v ** 2


def reg_orth(delta: torch.Tensor, xyt: torch.Tensor,
             uvp: torch.Tensor, nu_scalar: torch.Tensor = None) -> torch.Tensor:
    """
    Backward-compat wrapper. Recomputes 2nd-order derivatives — prefer
    reg_orth_from_derivs in the training loop. nu_scalar is unused
    (sensitivity is analytic: dF/dnu = -Lap(u)).
    """
    derivs = ns_derivatives(uvp, xyt)
    return reg_orth_from_derivs(delta, derivs)


# ─────────────────────────────────────────────────────────────────────────────
# Injected model misspecification  f(x,y,t)
# ─────────────────────────────────────────────────────────────────────────────
def injected_forcing(xyt: torch.Tensor, strength: float):
    """
    Returns (f_u, f_v): a smooth, spatially-localised body force that the
    *true* physics contains but the model is NOT informed about.  When
    `strength == 0`, no misspecification is injected and (f_u, f_v) are zero.

    Form: f = strength * exp(-((x-2)^2 + y^2)/2) * (sin(t), cos(t))

    This pattern is:
      - localised near the cylinder wake (x≈2, y≈0), where physically a
        body-force/closure error would live;
      - smooth in (x,y,t) so it's representable by a low-frequency Δ;
      - rotational (sin/cos with t) so it can't be trivially absorbed by ν.
    """
    if strength == 0.0:
        zero = torch.zeros_like(xyt[..., 0:1])
        return zero, zero
    x = xyt[..., 0:1]
    y = xyt[..., 1:2]
    t = xyt[..., 2:3]
    envelope = torch.exp(-((x - 2.0) ** 2 + y ** 2) / 2.0)
    f_u = strength * envelope * torch.sin(t)
    f_v = strength * envelope * torch.cos(t)
    return f_u, f_v



@torch.no_grad()
def eval_full_snapshot(model: PATDiscrepancyNS, data: CylinderWakeData,
                       device, t_index: int, nu_true: float,
                       batch_query: int = 8192,
                       residual_batch_size: int = 1000):
    """
    Evaluate the model on a full snapshot.

    nu_true is passed only for logging the relative error |ν̂ − ν_true|/ν_true.
    The PDE residuals reported here use the model's current estimate ν̂.
    """
    model.eval()
    nu_hat = float(model.nu_hat.item())
    xyt_all, uvp_all = data.snapshot(t_index)
    N = xyt_all.shape[0]

    ctx_pos  = to_device(xyt_all, device).unsqueeze(0)
    ctx_feat = to_device(uvp_all[:, 0:2], device).unsqueeze(0)
    xyt_q    = to_device(xyt_all, device).unsqueeze(0)

    preds = []
    deltas = []
    for i in range(0, N, batch_query):
        uvp_i, d_i, _ = model(ctx_feat, ctx_pos, xyt_q[:, i:i+batch_query])
        preds.append(uvp_i)
        deltas.append(d_i)

    uvp_pred  = torch.cat(preds,  dim=1).squeeze(0)
    delta_pred = torch.cat(deltas, dim=1).squeeze(0)
    uvp_true  = to_device(uvp_all, device)

    mse_u = F.mse_loss(uvp_pred[:,0], uvp_true[:,0]).item()
    mse_v = F.mse_loss(uvp_pred[:,1], uvp_true[:,1]).item()
    mse_p = F.mse_loss(uvp_pred[:,2], uvp_true[:,2]).item()
    mse_total = (mse_u + mse_v + mse_p) / 3.

    # PDE residuals use the model's current ν̂ — that's what we care about
    # during parameter estimation.
    nu_hat_tensor = model.nu_hat.detach()
    residual_aug = []
    residual_clean = []
    use_cuda = (torch.device(device).type == "cuda"
                if not isinstance(device, torch.device) else device.type == "cuda")
    with torch.enable_grad():
        for i in range(0, N, residual_batch_size):
            xyt_b = xyt_q[:, i:i+residual_batch_size].clone().requires_grad_(True)
            uvp_b, d_b, _ = model(ctx_feat, ctx_pos, xyt_b)
            derivs = ns_derivatives(uvp_b, xyt_b)
            r_u_a, r_v_a, r_c = ns_residuals_from_derivs(derivs, nu_hat_tensor, delta=d_b)
            r_u_c, r_v_c, _   = ns_residuals_from_derivs(derivs, nu_hat_tensor, delta=None)
            residual_aug.append(
                (r_u_a.square().mean() + r_v_a.square().mean()
                 + r_c.square().mean()).item())
            residual_clean.append(
                (r_u_c.square().mean() + r_v_c.square().mean()
                 + r_c.square().mean()).item())
            del xyt_b, uvp_b, d_b, derivs
            if use_cuda:
                torch.cuda.empty_cache()

    return {
        "mse_u": mse_u, "mse_v": mse_v, "mse_p": mse_p,
        "mse_total": mse_total,
        "pde": float(np.mean(residual_aug)),
        "pde_clean": float(np.mean(residual_clean)),
        "uvp_pred": uvp_pred.detach().cpu().numpy(),
        "uvp_true": uvp_all,
        "delta_norm": delta_pred.abs().mean().item(),
        "nu_hat":     nu_hat,
        "nu_true":    float(nu_true),
        "nu_abs_err": abs(nu_hat - float(nu_true)),
        "nu_rel_err": abs(nu_hat - float(nu_true)) / max(float(nu_true), 1e-12),
        "x": xyt_all[:,0], "y": xyt_all[:,1],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def train(args):
    device = torch.device(args.device)
    set_seed(args.seed)

    data = CylinderWakeData(args.data_path, seed=args.seed)
    nu   = 1.0 / args.Re

    xyt_train, uvp_train = data.get_fixed_training_set(args.n_train)
    # Training points are used only for the data MSE; they do NOT need
    # requires_grad. Setting it here would build an unnecessary autograd
    # graph through the position encoder and gamma bias every step,
    # increasing memory and risking graph-retention OOMs.
    xyt_train = to_device(xyt_train, device)
    uvp_train = to_device(uvp_train, device)

    # ── Model config ──────────────────────────────────────────────────
    cfg = PATConfig()
    cfg.d_patch  = 2          # (u,v) features
    cfg.d_pos    = 3          # (x,y,t)
    cfg.n_embd   = args.n_embd
    cfg.n_head   = args.n_head
    cfg.n_layer  = args.n_layer
    cfg.dropout  = args.dropout
    cfg.use_gradient_checkpointing = args.use_checkpointing
    cfg.nu_bar   = nu
    cfg.alpha    = 0.0 if args.mode == 'pure' else args.alpha

    nu_true = 1.0 / args.Re                # the *truth* we want to recover
    cfg.nu_bar = nu_true                   # attention-bias prior stays fixed at nu_true

    model = PATDiscrepancyNS(
        cfg,
        mode        = args.mode,
        disc_hidden = args.disc_hidden,
        disc_depth  = args.disc_depth,
        disc_sigma  = args.disc_sigma,
        delta_off   = args.delta_off,
        learn_nu    = True,
        nu_init     = args.nu_init,
    ).to(device)

    n_params      = sum(p.numel() for p in model.parameters())
    n_backbone    = sum(p.numel() for p in model.backbone.parameters())
    n_disc        = 0 if model.disc is None else sum(p.numel() for p in model.disc.parameters())

    variant = "PET (Δ disabled)" if args.delta_off else "ADAPT (Δ enabled)"
    print(f"\n{'='*70}")
    print(f"Variant        : {variant}   |   PARAMETER ESTIMATION (ν learnable)")
    print(f"{'='*70}")
    print(f"Mode           : {args.mode}")
    print(f"Device         : {device}")
    print(f"Re_true        : {args.Re}     ν_true = {nu_true:.6f}")
    print(f"ν_init         : {args.nu_init:.6f}  (init rel.err = "
          f"{abs(args.nu_init - nu_true) / nu_true:.2%})")
    print(f"ν LR           : {args.nu_lr:.2e}")
    print(f"Train pts      : {args.n_train}")
    print(f"Colloc pts     : {args.n_colloc}")
    print(f"Total params   : {n_params:,}  (backbone {n_backbone:,} + disc {n_disc:,} + ν 1)")
    print(f"Misspec strgth : {args.miss_strength}   "
          f"(0 = no injected misspecification)")
    if not args.delta_off:
        print(f"Discrepancy    : hidden={args.disc_hidden} depth={args.disc_depth} sigma={args.disc_sigma}")
        print(f"lambda_s={args.lam_s}  lambda_l={args.lam_l}  lambda_o_max={args.lam_o_max}")
        print(f"K_warm={args.k_warm}   K_ramp={args.k_ramp}")
    print(f"{'='*70}\n")

    # ── Optimizer:  backbone + (optional) Δ branch + viscosity scalar ──
    param_groups = [
        {"params": model.backbone.parameters(),  "lr": args.lr,                "name": "backbone"},
        {"params": [model.viscosity.rho],        "lr": args.nu_lr,
                                                  "weight_decay": 0.0,
                                                  "name": "viscosity"},
    ]
    if not args.delta_off:
        param_groups.insert(1, {
            "params": model.disc.parameters(),
            "lr":     args.lr * args.disc_lr_ratio,
            "name":   "disc",
        })
    optim = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    def lr_lambda(step):
        if step < args.warmup:
            return step / max(args.warmup, 1)
        prog = (step - args.warmup) / max(args.steps - args.warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    # ── Training loop ─────────────────────────────────────────────────
    history = {
        "step": [], "loss": [], "loss_data": [], "loss_pde": [], "loss_cont": [],
        "loss_smooth": [], "loss_loc": [], "loss_orth": [],
        "lam_o": [], "delta_norm": [],
        "eval_step": [], "eval_mse": [], "eval_pde": [], "eval_pde_clean": [],
        "eval_nu_hat": [], "eval_nu_abs_err": [], "eval_nu_rel_err": [],
        "step_time_s": [],
        "nu_hat": [], "nu_abs_err": [], "nu_rel_err": [],
        "nu_true": [float(nu_true)],
        "miss_strength": [float(args.miss_strength)],
    }

    best_eval = float("inf")
    lam_o     = 0.0            # orthogonality weight — ramped up during training
    t0        = time.time()

    for step in range(1, args.steps + 1):
        step_t0 = time.time()
        model.train()
        optim.zero_grad(set_to_none=True)

        # ── Schedule lam_o ────────────────────────────────────────────
        if step <= args.k_warm:
            lam_o = 0.0
        elif step <= args.k_warm + args.k_ramp:
            lam_o = args.lam_o_max * (step - args.k_warm) / args.k_ramp
        else:
            lam_o = args.lam_o_max   # tightening handled by geometric increase below

        # ── Context & observations ────────────────────────────────────
        ctx_pos  = xyt_train.unsqueeze(0)          # (1, N, 3)
        ctx_feat = uvp_train[:, 0:2].unsqueeze(0)  # (1, N, 2)
        obs_uvp  = uvp_train.unsqueeze(0)           # (1, N, 3)

        # ── Collocation points (require grad for PDE residuals) ───────
        xyt_c_np, _ = data.sample(args.n_colloc)
        xyt_col = to_device(xyt_c_np, device).unsqueeze(0).requires_grad_(True)

        # ── Forward at training points (data loss) ────────────────────
        uvp_tr, delta_tr, _ = model(ctx_feat, ctx_pos, ctx_pos)
        loss_u = F.mse_loss(uvp_tr[..., 0:1], obs_uvp[..., 0:1])
        loss_v = F.mse_loss(uvp_tr[..., 1:2], obs_uvp[..., 1:2])
        loss_p = F.mse_loss(uvp_tr[..., 2:3], obs_uvp[..., 2:3])
        loss_data = args.w_data * (loss_u + loss_v) + args.w_p * loss_p

        # ── Forward at collocation points (PDE + disc regularizers) ──
        uvp_col, delta_col, _ = model(ctx_feat, ctx_pos, xyt_col)

        # Compute all needed NS derivatives ONCE; reuse for residuals and
        # for the parameter-sensitivity orthogonality regularizer. This
        # avoids redundant 2nd-order autograd passes that previously
        # roughly doubled peak memory in the orthogonality-on phase.
        derivs = ns_derivatives(uvp_col, xyt_col)
        # In PET mode, delta is zeros and we explicitly pass delta=None so the
        # PDE residual is the clean F(u; ν̂).  In ADAPT mode, delta augments
        # the momentum residual: F(u; ν̂) + delta.
        delta_for_pde = None if args.delta_off else delta_col
        nu_hat        = model.nu_hat                # learnable scalar tensor
        r_u, r_v, r_c = ns_residuals_from_derivs(derivs, nu_hat, delta=delta_for_pde)

        # ── Inject misspecification:  residual becomes  F(u; ν̂) + f + Δ ──
        # The model is NOT told about f; it sees only the augmented residual.
        # When `miss_strength == 0` the injection is identically zero (so this
        # is a free no-op for the clean experiment).
        if args.miss_strength != 0.0:
            f_u, f_v = injected_forcing(xyt_col, args.miss_strength)
            r_u = r_u + f_u
            r_v = r_v + f_v

        loss_pde  = args.w_pde  * (r_u.square().mean() + r_v.square().mean())
        loss_cont = args.w_cont * r_c.square().mean()

        # ── Structured discrepancy regularizers ───────────────────────
        if args.delta_off:
            zero = torch.tensor(0., device=device)
            loss_smooth = zero
            loss_loc    = zero
            loss_orth   = zero
        else:
            loss_smooth = args.lam_s * reg_smooth(delta_col, xyt_col)
            loss_loc    = args.lam_l * reg_loc(delta_col)
            loss_orth   = (lam_o * reg_orth_from_derivs(delta_col, derivs)
                           if lam_o > 0 else torch.tensor(0., device=device))

        loss = loss_data + loss_pde + loss_cont + loss_smooth + loss_loc + loss_orth

        if not torch.isfinite(loss):
            print(f"[{step:06d}] non-finite loss "
                  f"(data={loss_data.item():.2e} pde={loss_pde.item():.2e} "
                  f"cont={loss_cont.item():.2e}) — skipping step")
            optim.zero_grad(set_to_none=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optim.step()
        sched.step()

        # ── Geometric tightening of lam_o after ramp ─────────────────
        if (not args.delta_off
                and step > args.k_warm + args.k_ramp
                and step % args.tighten_every == 0
                and lam_o < args.lam_o_max
                and loss_orth.item() > args.orth_tol):
            lam_o = min(lam_o * args.tighten_beta, args.lam_o_max)

        if device.type == "cuda":
            torch.cuda.synchronize()
        step_elapsed = time.time() - step_t0

        # ── Logging ───────────────────────────────────────────────────
        if step % args.print_every == 0 or step == 1:
            dn        = delta_col.detach().abs().mean().item()
            nu_val    = float(model.nu_hat.item())
            nu_relerr = abs(nu_val - nu_true) / nu_true
            print(f"[{step:06d}] "
                  f"data={loss_data.item():.2e} pde={loss_pde.item():.2e} "
                  f"cont={loss_cont.item():.2e} "
                  f"smooth={loss_smooth.item():.2e} loc={loss_loc.item():.2e} "
                  f"orth={loss_orth.item():.2e} "
                  f"lam_o={lam_o:.3f} |Delta|={dn:.3e} "
                  f"ν̂={nu_val:.5f} (rel.err={nu_relerr:.2%}) "
                  f"t={step_elapsed:.1f}s")
            history["step"].append(step)
            history["loss"].append(loss.item())
            history["loss_data"].append(loss_data.item())
            history["loss_pde"].append(loss_pde.item())
            history["loss_cont"].append(loss_cont.item())
            history["loss_smooth"].append(loss_smooth.item())
            history["loss_loc"].append(loss_loc.item())
            history["loss_orth"].append(loss_orth.item())
            history["lam_o"].append(lam_o)
            history["delta_norm"].append(dn)
            history["step_time_s"].append(step_elapsed)
            history["nu_hat"].append(nu_val)
            history["nu_abs_err"].append(abs(nu_val - nu_true))
            history["nu_rel_err"].append(nu_relerr)

        # ── Evaluation ────────────────────────────────────────────────
        if step % args.eval_every == 0 or step == args.steps:
            res = eval_full_snapshot(
                model, data, device, args.eval_t_index, nu_true,
                residual_batch_size=args.residual_batch_size)
            print(f"         EVAL t={args.eval_t_index} | "
                  f"MSE={res['mse_total']:.3e} "
                  f"(u={res['mse_u']:.3e} v={res['mse_v']:.3e} "
                  f"p={res['mse_p']:.3e}) | "
                  f"PDE_aug={res['pde']:.3e} PDE_clean={res['pde_clean']:.3e} | "
                  f"|Delta|={res['delta_norm']:.3e} | "
                  f"ν̂={res['nu_hat']:.5f} (rel.err={res['nu_rel_err']:.2%})")
            history["eval_step"].append(step)
            history["eval_mse"].append(res["mse_total"])
            history["eval_pde"].append(res["pde"])
            history["eval_pde_clean"].append(res["pde_clean"])
            history["eval_nu_hat"].append(res["nu_hat"])
            history["eval_nu_abs_err"].append(res["nu_abs_err"])
            history["eval_nu_rel_err"].append(res["nu_rel_err"])

            if res["mse_total"] < best_eval:
                best_eval = res["mse_total"]
                if args.save_path:
                    ensure_dir(args.save_path)
                    torch.save({
                        "model": model.state_dict(),
                        "cfg": cfg.__dict__,
                        "step": step,
                        "eval_mse": best_eval,
                        "args": vars(args),
                    }, args.save_path.replace(".pt", "_best.pt"))
                    print(f"         ✓ Saved best  (MSE={best_eval:.3e})")

        if args.save_path and step % args.save_every == 0:
            ensure_dir(args.save_path)
            torch.save({
                "model": model.state_dict(),
                "cfg": cfg.__dict__,
                "step": step,
                "history": history,
                "args": vars(args),
            }, args.save_path)

    elapsed = time.time() - t0
    print(f"\nDone.  Best MSE={best_eval:.3e}  Total time={elapsed/60:.1f} min")
    return model, history, data, device


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(
        description="Discrepancy-Augmented PAT for 2D Navier-Stokes")

    # Data
    ap.add_argument("--data_path", type=str, default="../cylinder_nektar_wake.mat")
    ap.add_argument("--device",    type=str, default="cuda")
    ap.add_argument("--seed",      type=int, default=0)

    # Physics
    ap.add_argument("--Re",    type=float, default=100.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--mode",  type=str,   default="physics",
                    choices=["physics", "pure"])

    # Training data
    ap.add_argument("--n_train",  type=int, default=2500)
    ap.add_argument("--n_colloc", type=int, default=5000)

    # Loss weights (backbone)
    ap.add_argument("--w_data", type=float, default=0.1)
    ap.add_argument("--w_p",    type=float, default=1.0)
    ap.add_argument("--w_pde",  type=float, default=1.0)
    ap.add_argument("--w_cont", type=float, default=1.0)

    # Discrepancy branch ON/OFF
    #   --delta_on   : Δ branch active  (ADAPT)
    #   --delta_off  : Δ branch disabled (PET baseline)
    # If neither flag is supplied, the default is `delta_on` (ADAPT).
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--delta_on",  dest="delta_off", action="store_false",
                     help="Enable the discrepancy branch  (ADAPT).  [default]")
    grp.add_argument("--delta_off", dest="delta_off", action="store_true",
                     help="Disable the discrepancy branch (pure PET baseline).")
    ap.set_defaults(delta_off=False)

    ap.add_argument("--disc_hidden",   type=int,   default=64)
    ap.add_argument("--disc_depth",    type=int,   default=3)
    ap.add_argument("--disc_sigma",    type=float, default=0.3,
                    help="Localization window decay length")
    ap.add_argument("--disc_lr_ratio", type=float, default=0.1,
                    help="disc LR = backbone LR * this ratio")

    # Parameter estimation
    ap.add_argument("--nu_init", type=float, default=0.005,
                    help="Initial guess for the learnable viscosity ν̂.  "
                         "Default 0.005 ≈ 50%% below ν_true(Re=100)=0.01, "
                         "creating a meaningful starting bias.")
    ap.add_argument("--nu_lr",   type=float, default=1e-3,
                    help="Learning rate for the viscosity parameter ν̂.  "
                         "Typically larger than the backbone LR because "
                         "ν̂ is a single scalar.")
    ap.add_argument("--miss_strength", type=float, default=0.0,
                    help="Strength of the injected, model-unknown body "
                         "force f(x,y,t).  0 = no misspecification "
                         "(clean problem).  Try 0.05–0.2 to see ADAPT "
                         "outperform PET on ν̂ recovery.")

    # Structured regularizer weights
    ap.add_argument("--lam_s",     type=float, default=0.01,
                    help="Smoothness regularizer weight")
    ap.add_argument("--lam_l",     type=float, default=0.01,
                    help="Localization regularizer weight")
    ap.add_argument("--lam_o_max", type=float, default=1.0,
                    help="Max orthogonality weight (0 = disable)")

    # Orthogonality schedule
    ap.add_argument("--k_warm",        type=int,   default=2000,
                    help="Warm-up steps before ramping lam_o")
    ap.add_argument("--k_ramp",        type=int,   default=3000,
                    help="Steps over which lam_o ramps to lam_o_max")
    ap.add_argument("--tighten_every", type=int,   default=500,
                    help="Geometric tightening check interval")
    ap.add_argument("--tighten_beta",  type=float, default=1.5,
                    help="Geometric multiplier for lam_o tightening")
    ap.add_argument("--orth_tol",      type=float, default=1e-4,
                    help="Stagnation threshold for geometric tightening")

    # Model
    ap.add_argument("--n_layer",          type=int,  default=6)
    ap.add_argument("--n_head",           type=int,  default=8)
    ap.add_argument("--n_embd",           type=int,  default=256)
    ap.add_argument("--dropout",          type=float, default=0.1)
    ap.add_argument("--use_checkpointing", action="store_true")

    # Optimizer
    ap.add_argument("--steps",        type=int,   default=20000)
    ap.add_argument("--lr",           type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup",       type=int,   default=500)
    ap.add_argument("--grad_clip",    type=float, default=1.0)

    # Logging / saving
    ap.add_argument("--print_every",        type=int, default=100)
    ap.add_argument("--eval_every",         type=int, default=500)
    ap.add_argument("--eval_t_index",       type=int, default=100)
    ap.add_argument("--residual_batch_size",type=int, default=1000)
    ap.add_argument("--save_every",         type=int, default=1000)
    ap.add_argument("--save_path", type=str,
                    default="../checkpoints/pat_paramest.pt")

    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ensure_dir(args.save_path)
    model, history, data, device = train(args)

    try:
        from plot_diagnostics import (
            plot_training_history, plot_delta_distribution, plot_reconstruction
        )
        plot_training_history(history)
        plot_delta_distribution(model, data, device, t_index=args.eval_t_index)
        plot_reconstruction(model, data, device, t_index=args.eval_t_index)
    except ImportError as e:
        print(f"[warn] could not import plot_diagnostics ({e}); skipping plots.")
"""
Residual Physics-Embedded Transformer (R-PET) components.

This file extends the original PET idea by adding a learnable missing-physics
module. The known physics bias is still used, but a learned residual bias is
also injected into self-attention.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from pet_model import PETConfig, LayerNorm, PETBlock, CrossAttention, SIRENLayer, FiLMHyper


@dataclass
class RPETConfig(PETConfig):
    # Strength of the learned residual attention bias.
    beta_residual_attn: float = 0.1
    # Hidden dimension for residual modules.
    residual_hidden: int = 128
    # Clamp value for the residual attention bias for numerical stability.
    residual_bias_clip: float = 5.0
    # Whether to include the learned missing-physics attention correction.
    use_residual_attention: bool = True
    # Whether to include the known diffusion/physics attention bias.
    use_known_physics_bias: bool = True
    # Chunk size for pairwise residual-attention computation during eval / large P.
    # During training (small P) chunking is disabled automatically.
    residual_attn_chunk: int = 64


class FiLMSIRENMulti(nn.Module):
    """FiLM-modulated SIREN with configurable output dimension."""

    def __init__(
        self,
        in_dim: int,
        width: int,
        depth: int,
        omega0: float,
        hyper_in_dim: int,
        hyper_hidden: int,
        out_dim: int = 3,
    ):
        super().__init__()
        self.depth = depth
        self.width = width
        self.omega0 = omega0
        self.hyper = FiLMHyper(hyper_in_dim, hyper_hidden, depth, width)

        layers = [SIRENLayer(in_dim, width, omega0=omega0, is_first=True)]
        for _ in range(depth - 2):
            layers.append(SIRENLayer(width, width, omega0=omega0, is_first=False))
        self.layers = nn.ModuleList(layers)

        self.final = nn.Linear(width, out_dim)
        with torch.no_grad():
            self.final.weight.uniform_(
                -math.sqrt(6 / width) / omega0,
                math.sqrt(6 / width) / omega0,
            )

    def forward(self, x, g, cglob):
        B, Nq, _ = x.shape
        g_in = torch.cat([g, cglob.expand(B, Nq, -1)], dim=-1)
        gammas, betas, omegas = self.hyper(g_in)

        h = self.layers[0](x)
        for i, layer in enumerate(self.layers[1:], start=1):
            h = gammas[i] * h + betas[i]
            h = torch.sin(omegas[i] * layer.linear(h))
        return self.final(h)


class MissingPhysicsNet(nn.Module):
    """
    Learns missing terms in the Navier-Stokes momentum equations.

    Input per query point:
        [x, y, t, u, v, p, u_x, u_y, v_x, v_y, speed]

    Output:
        [delta_u, delta_v], where corrected residuals are
        r_u_corrected = r_u_known + delta_u
        r_v_corrected = r_v_known + delta_v
    """

    def __init__(self, in_dim: int = 11, hidden: int = 128, out_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

        # Small initialization makes the model start close to the known PDE.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ResidualAttentionBias(nn.Module):
    """
    Converts context coordinates/features into a pairwise learned attention bias.

    This is the attention-side representation of the missing physics. It does not
    require derivatives, so it can be computed before the Transformer encoder.

    For numerical/memory stability the pairwise MLP is evaluated in chunks along
    the i-axis when P is large (typically at evaluation time on full snapshots).
    """

    def __init__(
        self,
        d_pos: int = 3,
        d_feat: int = 2,
        hidden: int = 128,
        chunk_size: int = 128,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.token_net = nn.Sequential(
            nn.Linear(d_pos + d_feat, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
        )
        pair_dim = 2 * (hidden // 2) + 5  # h_i, h_j, dx, dy, dt, r2, |dt|
        self.pair_net = nn.Sequential(
            nn.Linear(pair_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

        # Start from no residual attention correction.
        nn.init.zeros_(self.pair_net[-1].weight)
        nn.init.zeros_(self.pair_net[-1].bias)

    def forward(self, ctx_feats: torch.Tensor, ctx_pos: torch.Tensor) -> torch.Tensor:
        B, P, _ = ctx_pos.shape
        token_in = torch.cat([ctx_pos, ctx_feats], dim=-1)
        h = self.token_net(token_in)  # (B, P, hidden/2)

        # Per-token coordinates for pair geometry, kept as (B, P, 1).
        x = ctx_pos[..., 0:1]
        y = ctx_pos[..., 1:2]
        t = ctx_pos[..., 2:3]

        # Disable chunking when P is small (training) — single-shot is fastest.
        # Chunk only when we'd otherwise materialize a huge (B, P, P, hidden) tensor.
        chunk_size = self.chunk_size if (P > self.chunk_size and not self.training) else P

        # Single-shot fast path
        if chunk_size >= P:
            h_i = h.unsqueeze(2).expand(B, P, P, -1)
            h_j = h.unsqueeze(1).expand(B, P, P, -1)

            dx = x - x.transpose(1, 2)        # (B, P, P)
            dy = y - y.transpose(1, 2)
            dt = t - t.transpose(1, 2)
            r2 = dx.square() + dy.square()
            pair_geo = torch.stack([dx, dy, dt, r2, dt.abs()], dim=-1)  # (B, P, P, 5)

            pair_in = torch.cat([h_i, h_j, pair_geo], dim=-1)
            return self.pair_net(pair_in).squeeze(-1).unsqueeze(1)  # (B, 1, P, P)

        # Chunked path: process chunk_size rows of i at a time.
        out_rows = []
        x_t = x.transpose(1, 2)  # (B, 1, P)
        y_t = y.transpose(1, 2)
        t_t = t.transpose(1, 2)

        for i_start in range(0, P, chunk_size):
            i_end = min(i_start + chunk_size, P)
            Pi = i_end - i_start

            h_i_chunk = h[:, i_start:i_end, :].unsqueeze(2).expand(B, Pi, P, -1)
            h_j_chunk = h.unsqueeze(1).expand(B, Pi, P, -1)

            dx = x[:, i_start:i_end, :] - x_t        # (B, Pi, P)
            dy = y[:, i_start:i_end, :] - y_t
            dt = t[:, i_start:i_end, :] - t_t
            r2 = dx.square() + dy.square()
            pair_geo = torch.stack([dx, dy, dt, r2, dt.abs()], dim=-1)  # (B, Pi, P, 5)

            pair_in = torch.cat([h_i_chunk, h_j_chunk, pair_geo], dim=-1)
            out_rows.append(self.pair_net(pair_in).squeeze(-1))         # (B, Pi, P)

            del h_i_chunk, h_j_chunk, dx, dy, dt, r2, pair_geo, pair_in

        out = torch.cat(out_rows, dim=1)             # (B, P, P)
        return out.unsqueeze(1)                       # (B, 1, P, P)


class RPETModelNS(nn.Module):
    """
    Residual Physics-Embedded Transformer for 2D Navier-Stokes.

    The model predicts (u, v, p). During training, a learned missing-physics
    correction is added to the known Navier-Stokes residuals. In the encoder,
    a learned residual attention bias is added to the known diffusion bias.
    """

    def __init__(self, cfg: RPETConfig, out_dim: int = 3, mode: str = "residual"):
        super().__init__()
        self.cfg = cfg
        self.mode = mode  # residual, physics, or pure

        self.patch_embed = nn.Linear(cfg.d_patch, cfg.n_embd, bias=cfg.bias)
        self.pos_enc = nn.Linear(cfg.d_pos, cfg.n_embd, bias=cfg.bias)
        self.cls = nn.Parameter(torch.randn(1, 1, cfg.n_embd) * 0.02)

        self.blocks = nn.ModuleList([
            PETBlock(cfg.n_embd, cfg.n_head, cfg.dropout, cfg.bias,
                     cfg.use_gradient_checkpointing)
            for _ in range(cfg.n_layer)
        ])
        self.ln_ctx = LayerNorm(cfg.n_embd, bias=cfg.bias)

        self.query_dim = 128
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_pos, self.query_dim),
            nn.GELU(),
            nn.Linear(self.query_dim, self.query_dim),
        )

        self.cross = CrossAttention(
            q_dim=self.query_dim,
            ctx_dim=cfg.n_embd,
            out_dim=cfg.n_embd,
            n_head=cfg.n_head,
            bias=cfg.bias,
            dropout=cfg.dropout,
        )

        self.inr = FiLMSIRENMulti(
            in_dim=self.query_dim,
            width=128,
            depth=4,
            omega0=30.0,
            hyper_in_dim=cfg.n_embd + cfg.n_embd,
            hyper_hidden=256,
            out_dim=out_dim,
        )

        self.missing_physics = MissingPhysicsNet(
            in_dim=11,
            hidden=cfg.residual_hidden,
            out_dim=2,
        )
        self.residual_attn = ResidualAttentionBias(
            d_pos=cfg.d_pos,
            d_feat=cfg.d_patch,
            hidden=cfg.residual_hidden,
            chunk_size=cfg.residual_attn_chunk,
        )

        self.register_buffer("neg_inf", torch.tensor(float("-inf")))

    def known_diffusion_bias_2d(self, ctx_pos: torch.Tensor) -> torch.Tensor:
        if (
            self.mode == "pure"
            or self.cfg.alpha == 0.0
            or not self.cfg.use_known_physics_bias
        ):
            B, P, _ = ctx_pos.shape
            return torch.zeros(B, 1, P, P, device=ctx_pos.device)

        B, P, _ = ctx_pos.shape
        x = ctx_pos[..., 0].unsqueeze(-1)
        y = ctx_pos[..., 1].unsqueeze(-1)
        t = ctx_pos[..., 2].unsqueeze(-1)

        r2 = (x - x.transpose(1, 2)).square() + (y - y.transpose(1, 2)).square()
        dt = t - t.transpose(1, 2)
        mask = dt > 0

        safe_dt = torch.clamp(dt, min=1e-6)
        nu = torch.clamp(torch.tensor(self.cfg.nu_bar, device=ctx_pos.device), min=1e-8)

        log_term = -torch.log(torch.clamp(4 * math.pi * nu * safe_dt, min=1e-10))
        exp_term = -r2 / torch.clamp(4 * nu * safe_dt, min=1e-10)
        logG = torch.clamp(log_term + torch.clamp(exp_term, min=-50, max=50), min=-50, max=50)
        logG = torch.where(mask, self.cfg.alpha * logG, self.neg_inf)
        return logG.unsqueeze(1)

    def total_attention_bias(self, ctx_feats: torch.Tensor, ctx_pos: torch.Tensor) -> torch.Tensor:
        gamma_known = self.known_diffusion_bias_2d(ctx_pos)
        gamma_total = gamma_known

        if self.mode == "residual" and self.cfg.use_residual_attention:
            gamma_res = self.residual_attn(ctx_feats, ctx_pos)
            gamma_res = torch.clamp(
                gamma_res,
                min=-self.cfg.residual_bias_clip,
                max=self.cfg.residual_bias_clip,
            )
            gamma_total = gamma_total + self.cfg.beta_residual_attn * gamma_res

        return gamma_total

    def encode_context(self, ctx_feats: torch.Tensor, ctx_pos: torch.Tensor):
        B, P, _ = ctx_feats.shape
        e = self.patch_embed(ctx_feats) + self.pos_enc(ctx_pos)
        cls = self.cls.expand(B, -1, -1)
        C = torch.cat([cls, e], dim=1)

        gamma = self.total_attention_bias(ctx_feats, ctx_pos)
        gamma_full = gamma.new_zeros(B, 1, P + 1, P + 1)
        gamma_full[:, :, 1:, 1:] = gamma

        for blk in self.blocks:
            C = blk(C, gamma_bias=gamma_full)

        C = self.ln_ctx(C)
        return C[:, 1:, :], C[:, :1, :]

    def forward(self, ctx_feats: torch.Tensor, ctx_pos: torch.Tensor, xyt_q: torch.Tensor):
        C, cglob = self.encode_context(ctx_feats, ctx_pos)
        return self.decode_from_context(C, cglob, xyt_q)

    def decode_from_context(self, C: torch.Tensor, cglob: torch.Tensor, xyt_q: torch.Tensor):
        """
        Decode-only path used when a precomputed (detached) context is supplied.

        This is critical for memory at eval time: the context encoder is large
        (residual-attention pair MLP scales as O(P^2)). Encoding once under
        no_grad and then calling this path per query batch keeps only the
        query-side activations on the autograd tape.
        """
        phi = self.ff(xyt_q)
        g = self.cross(phi, C)
        return self.inr(phi, g, cglob)

    def missing_terms_from_prediction(self, uvp: torch.Tensor, xyt: torch.Tensor) -> torch.Tensor:
        """Return learned missing momentum terms [delta_u, delta_v]."""
        if not xyt.requires_grad:
            xyt = xyt.requires_grad_(True)

        u = uvp[..., 0:1]
        v = uvp[..., 1:2]
        p = uvp[..., 2:3]

        grads_u = torch.autograd.grad(
            u, xyt, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True
        )[0]
        grads_v = torch.autograd.grad(
            v, xyt, grad_outputs=torch.ones_like(v), create_graph=True, retain_graph=True
        )[0]

        u_x, u_y = grads_u[..., 0:1], grads_u[..., 1:2]
        v_x, v_y = grads_v[..., 0:1], grads_v[..., 1:2]
        speed = torch.sqrt(u.square() + v.square() + 1e-8)
        z = torch.cat([xyt, u, v, p, u_x, u_y, v_x, v_y, speed], dim=-1)
        return self.missing_physics(z)

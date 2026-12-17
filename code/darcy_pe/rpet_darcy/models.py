#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rpet_core import ResidualAttentionBias, ResidualEquation

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    def __init__(self, dim: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class PhysicsSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, bias: bool = True) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim, bias=bias)
        self.proj = nn.Linear(dim, dim, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, gamma_bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch, tokens, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if gamma_bias is not None:
            if gamma_bias.shape[1] == 1:
                gamma_bias = gamma_bias.expand(-1, self.heads, -1, -1)
            logits = logits + gamma_bias
        logits = logits.clamp(-1e4, 1e4)
        attn = self.attn_dropout(F.softmax(logits, dim=-1))
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(batch, tokens, dim)
        return self.resid_dropout(self.proj(out))


class TransformerMLP(nn.Module):
    def __init__(self, dim: int, dropout: float, bias: bool = True) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 4 * dim, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PETBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, bias: bool = True) -> None:
        super().__init__()
        self.norm1 = LayerNorm(dim, bias)
        self.attn = PhysicsSelfAttention(dim, heads, dropout, bias)
        self.norm2 = LayerNorm(dim, bias)
        self.mlp = TransformerMLP(dim, dropout, bias)

    def forward(
        self, x: torch.Tensor, gamma_bias: torch.Tensor | None
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), gamma_bias)
        x = x + self.mlp(self.norm2(x))
        return x


class CrossAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        context_dim: int,
        out_dim: int,
        heads: int,
        dropout: float,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if out_dim % heads != 0:
            raise ValueError("out_dim must be divisible by heads")
        self.heads = heads
        self.head_dim = out_dim // heads
        self.q_proj = nn.Linear(query_dim, out_dim, bias=bias)
        self.k_proj = nn.Linear(context_dim, out_dim, bias=bias)
        self.v_proj = nn.Linear(context_dim, out_dim, bias=bias)
        self.out_proj = nn.Linear(out_dim, out_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNorm(out_dim, bias)

    def forward(
        self, query: torch.Tensor, context: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch, n_query, _ = query.shape
        n_context = context.shape[1]
        q = self.q_proj(query).view(batch, n_query, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(context).view(batch, n_context, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(context).view(batch, n_context, self.heads, self.head_dim).transpose(1, 2)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if bias is not None:
            # (batch, queries, sensors) physics scores, shared by all heads.
            logits = logits + bias.unsqueeze(1).to(logits.dtype)
        attn = F.softmax(logits, dim=-1)
        attn = self.dropout(attn)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(batch, n_query, -1)
        return self.norm(self.out_proj(out))


class StableFiLMSIREN(nn.Module):
    """Method-faithful FiLM-SIREN with stable near-identity modulation."""

    def __init__(
        self,
        in_dim: int,
        width: int,
        depth: int,
        omega0: float,
        hyper_in_dim: int,
        hyper_hidden: int,
        hyper_init_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2")
        self.width = width
        self.depth = depth
        self.omega0 = omega0
        self.first = nn.Linear(in_dim, width)
        self.hidden = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.hyper = nn.Sequential(
            nn.Linear(hyper_in_dim, hyper_hidden),
            nn.GELU(),
            nn.Linear(hyper_hidden, hyper_hidden),
            nn.GELU(),
            nn.Linear(hyper_hidden, (depth - 1) * 3 * width),
        )
        self.final = nn.Linear(width, 1)
        self.reset_parameters(hyper_init_scale)

    def reset_parameters(self, hyper_init_scale: float) -> None:
        with torch.no_grad():
            self.first.weight.uniform_(-1 / self.first.in_features, 1 / self.first.in_features)
            self.first.bias.zero_()
            for layer in self.hidden:
                bound = math.sqrt(6 / layer.in_features) / self.omega0
                layer.weight.uniform_(-bound, bound)
                layer.bias.zero_()
            bound = math.sqrt(6 / self.width) / self.omega0
            self.final.weight.uniform_(-bound, bound)
            self.final.bias.zero_()
            self.hyper[-1].weight.normal_(0.0, hyper_init_scale)
            self.hyper[-1].bias.zero_()

    def forward(
        self, coords: torch.Tensor, local_context: torch.Tensor, global_context: torch.Tensor
    ) -> torch.Tensor:
        batch, queries, _ = coords.shape
        condition = torch.cat(
            [local_context, global_context.expand(batch, queries, -1)], dim=-1
        )
        raw = self.hyper(condition).view(
            batch, queries, self.depth - 1, 3, self.width
        )
        gamma = 1.0 + 0.1 * torch.tanh(raw[:, :, :, 0])
        beta = 0.1 * torch.tanh(raw[:, :, :, 1])
        omega = self.omega0 * (1.0 + 0.1 * torch.tanh(raw[:, :, :, 2]))
        h = torch.sin(self.omega0 * self.first(coords))
        for index, layer in enumerate(self.hidden):
            z = gamma[:, :, index] * layer(h) + beta[:, :, index]
            h = torch.sin(omega[:, :, index] * z)
        return self.final(h)


@dataclass
class PETConfig:
    d_model: int = 128
    heads: int = 8
    layers: int = 4
    dropout: float = 0.05
    alpha: float = 0.5
    green_modes: int = 12
    green_type: str = "square"
    length_scale: float = 0.15
    query_dim: int = 128
    inr_width: int = 128
    inr_depth: int = 4
    omega0: float = 5.0
    hyper_hidden: int = 256
    hyper_init_scale: float = 1e-3
    residual_attention: float = 0.0
    equation_weight: float | None = None
    # Learned scale of the Green-function attention prior (Darcy port of the Burgers gamma modes).
    # fixed: PET (prior scale given by alpha). global: one learned multiplier m for all sensors.
    # adaptive: one multiplier m_i per receiving sensor i from a small network on its position and
    # its (standardized) observation and permeability, so row i of the prior is m_i * alpha * log G.
    gamma_mode: str = "fixed"
    # Starting multiplier (1 = exact PET prior); must lie in (1/gamma_max, gamma_max).
    gamma_init: float = 1.0
    # Bound B > 1: multiplier = B ** tanh(raw) lies in (1/B, B).
    gamma_max: float = 2.0
    # Physics bias in query-to-sensor cross-attention (PET_IMPROVEMENT_PLAN.md, step 1).
    # none: content scores only (PET). constant: Green function of -div(grad p) on a coarse
    # Dirichlet grid. sensor: same operator with permeability inferred from the observed sensors
    # (nearest-sensor proxy, harmonic face conductivities). Both Green modes share the floor,
    # row centering, unit-RMS row scaling and strength.
    cross_bias: str = "none"
    cross_bias_strength: float = 0.5
    cross_green_grid: int = 24
    cross_green_floor: float = 1e-6


class CoarseGreenBias(nn.Module):
    """Query-to-sensor attention bias from the Green function of a coarse Dirichlet operator.

    Coarse grid: n x n interior nodes at spacing h = 1/(n+1) on [0, 1]^2 (zero boundary).
    A(a) is the 5-point finite-volume operator of -div(a grad p) with harmonic face
    conductivities. G_qs = P_q A^{-1} P_s^T, with P bilinear interpolation from the nodes
    (boundary nodes are zero). Bias row q = strength * z, z = log(max(G_qs, floor * max_s G_qs))
    with the row mean removed and scaled to unit RMS; rows with no positive entry (queries on
    the boundary) get zero bias. Uses only sensor positions and observed permeabilities.
    """

    def __init__(self, mode: str, grid: int, strength: float, floor: float) -> None:
        super().__init__()
        if mode not in {"constant", "sensor"}:
            raise ValueError(f"Unknown cross bias mode: {mode}")
        if grid < 2 or not 0 < floor < 1 or not math.isfinite(strength):
            raise ValueError("cross bias needs grid >= 2, 0 < floor < 1 and finite strength")
        self.mode, self.n, self.strength, self.floor = mode, grid, strength, floor
        m = grid + 2                                  # nodes per side including the boundary
        node = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
        nodes = torch.stack(torch.meshgrid(node, node, indexing="ij"), dim=-1).reshape(-1, 2)
        self.register_buffer("nodes", nodes.float(), persistent=False)
        index = torch.arange(m * m).reshape(m, m)
        left = torch.cat((index[:-1, :].reshape(-1), index[:, :-1].reshape(-1)))
        right = torch.cat((index[1:, :].reshape(-1), index[:, 1:].reshape(-1)))
        self.register_buffer("face_left", left, persistent=False)
        self.register_buffer("face_right", right, persistent=False)
        interior = index[1:-1, 1:-1].reshape(-1)
        self.register_buffer("interior", interior, persistent=False)
        # Map full node index -> interior unknown index (-1 for boundary nodes).
        to_interior = torch.full((m * m,), -1, dtype=torch.long)
        to_interior[interior] = torch.arange(interior.numel())
        self.register_buffer("to_interior", to_interior, persistent=False)

    def interpolation(self, pos: torch.Tensor) -> torch.Tensor:
        """Dense bilinear interpolation matrix (..., points, nodes) from all (n+2)^2 nodes."""
        m = self.n + 2
        scaled = pos.float().clamp(0.0, 1.0) * (m - 1)
        lower = scaled.floor().clamp(max=m - 2)
        t = scaled - lower
        i0, j0 = lower[..., 0].long(), lower[..., 1].long()
        tx, ty = t[..., 0], t[..., 1]
        out = pos.new_zeros(*pos.shape[:-1], m * m, dtype=torch.float32)
        for di, dj, w in ((0, 0, (1 - tx) * (1 - ty)), (1, 0, tx * (1 - ty)),
                          (0, 1, (1 - tx) * ty), (1, 1, tx * ty)):
            out.scatter_add_(-1, ((i0 + di) * m + (j0 + dj)).unsqueeze(-1), w.unsqueeze(-1))
        return out

    def node_permeability(self, ctx_pos: torch.Tensor, a_obs: torch.Tensor) -> torch.Tensor:
        """(batch, nodes) coefficient on the coarse nodes from observed sensors only."""
        batch = ctx_pos.shape[0]
        if self.mode == "constant":
            return ctx_pos.new_ones(batch, self.nodes.shape[0], dtype=torch.float32)
        d2 = torch.cdist(self.nodes.unsqueeze(0).expand(batch, -1, -1), ctx_pos.float()).square()
        nearest = d2 <= d2.amin(dim=-1, keepdim=True) * (1 + 1e-6) + 1e-12
        # Geometric mean over exactly tied nearest sensors: independent of sensor order.
        log_a = torch.log(a_obs.float().clamp_min(1e-8)).unsqueeze(1)
        return torch.exp((nearest * log_a).sum(-1) / nearest.sum(-1))

    def sensor_response(self, ctx_pos: torch.Tensor, a_obs: torch.Tensor) -> torch.Tensor:
        """R = A^{-1} P_s^T on all nodes (zero rows at the boundary), shape (batch, nodes, sensors).
        Computed once per field; every query chunk reuses it."""
        with torch.autocast(device_type=ctx_pos.device.type, enabled=False):
            batch, n_int = ctx_pos.shape[0], self.interior.numel()
            k = self.node_permeability(ctx_pos, a_obs).double()
            kl, kr = k[:, self.face_left], k[:, self.face_right]
            face = 2 * kl * kr / (kl + kr) * (self.n + 1) ** 2
            il, ir = self.to_interior[self.face_left], self.to_interior[self.face_right]
            A = k.new_zeros(batch, n_int, n_int)
            batch_idx = torch.arange(batch, device=A.device)[:, None]
            for a_idx, b_idx in ((il, ir), (ir, il)):
                keep = a_idx >= 0                     # equation rows of interior nodes only
                rows = a_idx[keep][None]
                A.index_put_((batch_idx, rows, rows), face[:, keep], accumulate=True)
                both = keep & (b_idx >= 0)            # boundary neighbours are zero (Dirichlet)
                A.index_put_((batch_idx, a_idx[both][None], b_idx[both][None]),
                             -face[:, both], accumulate=True)
            P_s = self.interpolation(ctx_pos)[:, :, self.interior].double()   # (B, S, n_int)
            L = torch.linalg.cholesky(A)
            R_int = torch.cholesky_solve(P_s.transpose(1, 2), L)            # (B, n_int, S)
            R = R_int.new_zeros(batch, self.nodes.shape[0], ctx_pos.shape[1])
            R[:, self.interior] = R_int
            return R.float()

    def bias(self, response: torch.Tensor, query_pos: torch.Tensor) -> torch.Tensor:
        """(batch, queries, sensors) bias for a chunk of queries."""
        with torch.autocast(device_type=query_pos.device.type, enabled=False):
            P_q = self.interpolation(query_pos)                              # (B, Q, nodes)
            green = P_q @ response                                           # (B, Q, S)
            row_max = green.amax(dim=-1, keepdim=True)
            valid = row_max > 0
            floor = torch.where(valid, row_max * self.floor, torch.ones_like(row_max))
            z = torch.log(torch.maximum(green, floor))
            z = z - z.mean(dim=-1, keepdim=True)
            rms = z.square().mean(dim=-1, keepdim=True).sqrt()
            z = torch.where(valid & (rms > 1e-12), z / rms.clamp_min(1e-12), torch.zeros_like(z))
            return self.strength * z


class MethodPETDarcy(nn.Module):
    """PET as reported: sparse tokens, Green-biased attention, cross-attention, FiLM-SIREN."""

    def __init__(self, cfg: PETConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.feature_embed = nn.Linear(2, cfg.d_model)
        self.position_embed = nn.Linear(2, cfg.d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [PETBlock(cfg.d_model, cfg.heads, cfg.dropout) for _ in range(cfg.layers)]
        )
        self.context_norm = LayerNorm(cfg.d_model)
        self.query_embed = nn.Sequential(
            nn.Linear(2, cfg.query_dim),
            nn.GELU(),
            nn.Linear(cfg.query_dim, cfg.query_dim),
        )
        self.cross = CrossAttention(
            cfg.query_dim, cfg.d_model, cfg.d_model, cfg.heads, cfg.dropout
        )
        self.decoder = StableFiLMSIREN(
            in_dim=2,
            width=cfg.inr_width,
            depth=cfg.inr_depth,
            omega0=cfg.omega0,
            hyper_in_dim=2 * cfg.d_model,
            hyper_hidden=cfg.hyper_hidden,
            hyper_init_scale=cfg.hyper_init_scale,
        )
        self.attention_correction = (
            ResidualAttentionBias(4, strength=cfg.residual_attention)
            if cfg.residual_attention else None
        )
        self.equation_correction = (
            ResidualEquation(4, 1, cfg.equation_weight)
            if cfg.equation_weight is not None else None
        )
        self.gamma_scale = None
        if cfg.gamma_mode != "fixed":
            if cfg.gamma_mode not in {"global", "adaptive"}:
                raise ValueError(f"Unknown attention gamma mode: {cfg.gamma_mode}")
            if cfg.green_type == "none" or not math.isfinite(cfg.alpha) or cfg.alpha <= 0:
                raise ValueError("Learning gamma requires a physics bias with positive alpha")
            if self.attention_correction is not None or self.equation_correction is not None:
                raise ValueError("Learning gamma requires both R-PET corrections to be off")
            if not cfg.gamma_max > 1.0:
                raise ValueError("--gamma_max must be greater than 1")
            if not 1.0 / cfg.gamma_max < cfg.gamma_init < cfg.gamma_max:
                raise ValueError("--gamma_init must lie strictly between 1/gamma_max and gamma_max")
            # multiplier = B ** tanh(raw), so raw = atanh(log(m0) / log(B)) starts it at m0.
            self.log_gamma_max = math.log(cfg.gamma_max)
            raw_init = math.atanh(math.log(cfg.gamma_init) / self.log_gamma_max)
            # Preserve the backbone's RNG stream when adding this module.
            with torch.random.fork_rng(devices=[]):
                if cfg.gamma_mode == "global":
                    layer = nn.Linear(1, 1, bias=False)
                    self.gamma_scale = layer
                    nn.init.constant_(layer.weight, raw_init)   # input feature is 1
                else:
                    layer = nn.Linear(16, 1)
                    self.gamma_scale = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), layer)
                    nn.init.zeros_(layer.weight)                # constant m0 for every sensor
                    nn.init.constant_(layer.bias, raw_init)
        self.cross_green = (
            None if cfg.cross_bias == "none"
            else CoarseGreenBias(cfg.cross_bias, cfg.cross_green_grid, cfg.cross_bias_strength,
                                 cfg.cross_green_floor)
        )
        if cfg.cross_bias not in {"none", "constant", "sensor"}:
            raise ValueError(f"Unknown cross bias mode: {cfg.cross_bias}")

    @staticmethod
    def standardize(ctx_feat: torch.Tensor) -> torch.Tensor:
        return torch.stack([ctx_feat[..., 0], (ctx_feat[..., 1] - 7.5) / 4.5], dim=-1)

    def gamma_multiplier(self, ctx_feat: torch.Tensor, ctx_pos: torch.Tensor) -> torch.Tensor:
        """Bounded multiplier in (1/B, B) per receiving sensor, shape (batch, sensors, 1); it starts
        at cfg.gamma_init. Adaptive inputs: position (x, y in [0, 1]), observation, permeability."""
        if self.gamma_scale is None:
            return torch.ones_like(ctx_feat[..., :1])
        if self.cfg.gamma_mode == "global":
            features = torch.ones_like(ctx_feat[..., :1])
        else:
            features = torch.cat((2 * ctx_pos - 1, self.standardize(ctx_feat)), dim=-1)
        raw_scale = self.gamma_scale(features.to(self.gamma_scale_dtype()))
        return torch.exp(self.log_gamma_max * raw_scale.tanh())

    def gamma_scale_dtype(self) -> torch.dtype:
        return next(self.gamma_scale.parameters()).dtype

    def gaussian_bias(self, pos: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = pos[..., 0].unsqueeze(-1)
        y = pos[..., 1].unsqueeze(-1)
        r2 = (x - x.transpose(1, 2)) ** 2 + (y - y.transpose(1, 2)) ** 2
        a_eff = torch.sqrt(torch.clamp(a.unsqueeze(-1) * a.unsqueeze(-2), min=1e-8))
        ell2 = self.cfg.length_scale**2
        log_g = -0.5 * torch.log(torch.clamp(4 * math.pi * a_eff * ell2, min=1e-10))
        log_g = log_g - r2 / torch.clamp(2 * a_eff * ell2, min=1e-10)
        return self.cfg.alpha * torch.clamp(log_g, -50, 50)

    def square_green_bias(self, pos: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        modes = self.cfg.green_modes
        indices = torch.arange(1, modes + 1, device=pos.device, dtype=pos.dtype)
        sx = torch.sin(math.pi * pos[..., 0:1] * indices)
        sy = torch.sin(math.pi * pos[..., 1:2] * indices)
        features = 2.0 * sx.unsqueeze(-1) * sy.unsqueeze(-2)
        denominator = math.pi * torch.sqrt(
            indices[:, None] ** 2 + indices[None, :] ** 2
        )
        features = (features / denominator).reshape(pos.shape[0], pos.shape[1], -1)
        green = features @ features.transpose(1, 2)
        a_eff = torch.sqrt(torch.clamp(a.unsqueeze(-1) * a.unsqueeze(-2), min=1e-8))
        log_g = torch.log(torch.clamp(green / a_eff, min=1e-8))
        log_g = log_g - log_g.mean(dim=-1, keepdim=True)
        return self.cfg.alpha * torch.clamp(log_g, -30, 30)

    def encode_context(
        self, ctx_feat: torch.Tensor, ctx_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_phys = ctx_feat[..., 1]
        standardized = self.standardize(ctx_feat)
        tokens = self.feature_embed(standardized) + self.position_embed(ctx_pos)
        batch, n_tokens, _ = tokens.shape
        tokens = torch.cat([self.cls.expand(batch, -1, -1), tokens], dim=1)
        if self.cfg.green_type == "none":
            gamma_full = None
        else:
            gamma = (
                self.gaussian_bias(ctx_pos, a_phys)
                if self.cfg.green_type == "gaussian"
                else self.square_green_bias(ctx_pos, a_phys)
            )
            if self.gamma_scale is not None:
                # Row i (receiving sensor i) is scaled by m_i; no causal mask on Darcy.
                gamma = gamma * self.gamma_multiplier(ctx_feat, ctx_pos).to(gamma.dtype)
            gamma = gamma.unsqueeze(1)
            if self.attention_correction is not None:
                gamma = self.attention_correction(gamma, ctx_pos, standardized)
            gamma_full = gamma.new_zeros(batch, 1, n_tokens + 1, n_tokens + 1)
            gamma_full[:, :, 1:, 1:] = gamma
        for block in self.blocks:
            tokens = block(tokens, gamma_full)
        tokens = self.context_norm(tokens)
        return tokens[:, 1:], tokens[:, :1]

    def cross_response(self, ctx_feat: torch.Tensor, ctx_pos: torch.Tensor) -> torch.Tensor | None:
        """Per-field Green response for the cross-attention bias (None without one). Uses only
        sensor positions and observed permeabilities; computed once, reused by query chunks."""
        if self.cross_green is None:
            return None
        return self.cross_green.sensor_response(ctx_pos, ctx_feat[..., 1])

    def predict_from_context(
        self,
        context: torch.Tensor,
        global_context: torch.Tensor,
        query_pos: torch.Tensor,
        cross_response: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query_features = self.query_embed(query_pos)
        bias = None
        if self.cross_green is not None:
            if cross_response is None:
                raise ValueError("cross bias enabled: pass cross_response from cross_response()")
            bias = self.cross_green.bias(cross_response, query_pos)
        local_context = self.cross(query_features, context, bias)
        return self.decoder(query_pos, local_context, global_context)

    def forward(
        self, ctx_feat: torch.Tensor, ctx_pos: torch.Tensor, query_pos: torch.Tensor
    ) -> torch.Tensor:
        context, global_context = self.encode_context(ctx_feat, ctx_pos)
        response = self.cross_response(ctx_feat, ctx_pos)
        return self.predict_from_context(context, global_context, query_pos, response)


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weight1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weight2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(
            batch,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        m1 = min(self.modes1, height)
        m2 = min(self.modes2, width // 2 + 1)
        out_ft[:, :, :m1, :m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], self.weight1[:, :, :m1, :m2]
        )
        out_ft[:, :, -m1:, :m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], self.weight2[:, :, :m1, :m2]
        )
        return torch.fft.irfft2(out_ft, s=(height, width))


class FNO2dSparse(nn.Module):
    def __init__(self, width: int = 64, modes: int = 16, layers: int = 4) -> None:
        super().__init__()
        self.input_proj = nn.Conv2d(5, width, 1)
        self.spectral = nn.ModuleList(
            [SpectralConv2d(width, width, modes, modes) for _ in range(layers)]
        )
        self.local = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.output = nn.Sequential(
            nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        for spectral, local in zip(self.spectral, self.local):
            x = F.gelu(spectral(x) + local(x))
        return self.output(x)[:, 0]


class DeepONetSparse(nn.Module):
    def __init__(self, n_obs: int, latent: int = 256, hidden: int = 512) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(2 * n_obs, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent),
        )
        self.trunk = nn.Sequential(
            nn.Linear(2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def encode_branch(self, ctx_feat: torch.Tensor) -> torch.Tensor:
        branch_input = torch.cat(
            [ctx_feat[..., 0], (ctx_feat[..., 1] - 7.5) / 4.5], dim=-1
        )
        return self.branch(branch_input)

    def predict_from_branch(self, branch: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        trunk = self.trunk(query)
        return torch.einsum("bd,bqd->bq", branch, trunk) / math.sqrt(trunk.shape[-1]) + self.bias

    def forward(self, ctx_feat: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        return self.predict_from_branch(self.encode_branch(ctx_feat), query)


def _apply_rope_1d(x: torch.Tensor, coord: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to pairs in the last dimension."""
    dim = x.shape[-1]
    if dim % 2 != 0:
        raise ValueError("RoPE dimension must be even")
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=x.device, dtype=x.dtype) / dim))
    angle = coord[:, None, :, None].to(x.dtype) * inv_freq[None, None, None, :] * (2 * math.pi)
    even = x[..., 0::2]
    odd = x[..., 1::2]
    out_even = even * angle.cos() - odd * angle.sin()
    out_odd = even * angle.sin() + odd * angle.cos()
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


def apply_rope_2d(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    head_dim = x.shape[-1]
    if head_dim % 4 != 0:
        raise ValueError("OFormer head dimension must be divisible by 4")
    half = head_dim // 2
    x_part = _apply_rope_1d(x[..., :half], pos[..., 0])
    y_part = _apply_rope_1d(x[..., half:], pos[..., 1])
    return torch.cat([x_part, y_part], dim=-1)


class GalerkinSelfAttention(nn.Module):
    """OFormer-style Galerkin linear attention with coordinate RoPE."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dim % heads != 0 or (dim // heads) % 4 != 0:
            raise ValueError("dim/heads must be divisible by 4")
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.v_norm = nn.LayerNorm(self.head_dim)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        q = apply_rope_2d(q, pos)
        k = apply_rope_2d(k, pos)
        k = self.k_norm(k)
        v = self.v_norm(v)
        kv = torch.einsum("bhnd,bhne->bhde", k, v) / tokens
        out = torch.einsum("bhnd,bhde->bhne", q, kv)
        out = out.transpose(1, 2).contiguous().view(batch, tokens, dim)
        return self.out(out)


class GalerkinCrossAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: int, out_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if out_dim % heads != 0 or (out_dim // heads) % 4 != 0:
            raise ValueError("out_dim/heads must be divisible by 4")
        self.heads = heads
        self.head_dim = out_dim // heads
        self.q = nn.Linear(query_dim, out_dim, bias=False)
        self.k = nn.Linear(context_dim, out_dim, bias=False)
        self.v = nn.Linear(context_dim, out_dim, bias=False)
        self.out = nn.Sequential(nn.Linear(out_dim, out_dim), nn.Dropout(dropout))
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.v_norm = nn.LayerNorm(self.head_dim)

    def forward(
        self,
        query: torch.Tensor,
        query_pos: torch.Tensor,
        context: torch.Tensor,
        context_pos: torch.Tensor,
    ) -> torch.Tensor:
        batch, n_query, _ = query.shape
        n_context = context.shape[1]
        q = self.q(query).view(batch, n_query, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(context).view(batch, n_context, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(context).view(batch, n_context, self.heads, self.head_dim).transpose(1, 2)
        q = apply_rope_2d(q, query_pos)
        k = apply_rope_2d(k, context_pos)
        k = self.k_norm(k)
        v = self.v_norm(v)
        kv = torch.einsum("bhnd,bhne->bhde", k, v) / n_context
        out = torch.einsum("bhnd,bhde->bhne", q, kv)
        return self.out(out.transpose(1, 2).contiguous().view(batch, n_query, -1))


class OFormerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = GalerkinSelfAttention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), pos)
        x = x + self.ffn(self.norm2(x))
        return x


class OFormerSparse(nn.Module):
    """Sparse-observation OFormer adaptation.

    This uses the official OFormer design principles—Galerkin linear attention,
    coordinate rotary embeddings, and a pointwise query decoder—but receives the
    same sparse [u_obs, a_obs] tokens as PET for a fair reconstruction comparison.
    """

    def __init__(
        self,
        dim: int = 128,
        heads: int = 8,
        layers: int = 4,
        dropout: float = 0.05,
        decoder_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.input_embed = nn.Sequential(
            nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.blocks = nn.ModuleList(
            [OFormerBlock(dim, heads, dropout) for _ in range(layers)]
        )
        self.context_norm = nn.LayerNorm(dim)
        self.query_embed = nn.Sequential(
            nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.decoder_attn = GalerkinCrossAttention(dim, dim, dim, heads, dropout)
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, decoder_hidden),
            nn.GELU(),
            nn.Linear(decoder_hidden, 1),
        )

    def encode(self, ctx_feat: torch.Tensor, ctx_pos: torch.Tensor) -> torch.Tensor:
        features = torch.stack(
            [ctx_feat[..., 0], (ctx_feat[..., 1] - 7.5) / 4.5], dim=-1
        )
        x = self.input_embed(features)
        for block in self.blocks:
            x = block(x, ctx_pos)
        return self.context_norm(x)

    def predict_from_context(
        self, context: torch.Tensor, ctx_pos: torch.Tensor, query_pos: torch.Tensor
    ) -> torch.Tensor:
        query = self.query_embed(query_pos)
        decoded = query + self.decoder_attn(query, query_pos, context, ctx_pos)
        return self.output(decoded)

    def forward(
        self, ctx_feat: torch.Tensor, ctx_pos: torch.Tensor, query_pos: torch.Tensor
    ) -> torch.Tensor:
        context = self.encode(ctx_feat, ctx_pos)
        return self.predict_from_context(context, ctx_pos, query_pos)


class GNOTLinearAttention(nn.Module):
    """L1-normalised linear attention used by the official GNOT implementation."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("GNOT dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_tokens: torch.Tensor, source_tokens: torch.Tensor) -> torch.Tensor:
        batch, n_query, dim = query_tokens.shape
        n_source = source_tokens.shape[1]
        q = self.query(query_tokens).view(batch, n_query, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(source_tokens).view(batch, n_source, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(source_tokens).view(batch, n_source, self.heads, self.head_dim).transpose(1, 2)
        q = q.softmax(dim=-1)
        k = k.softmax(dim=-1)
        normalizer = (q * k.sum(dim=-2, keepdim=True)).sum(dim=-1, keepdim=True).clamp_min(1e-6)
        context = k.transpose(-2, -1) @ v
        out = (q @ context) / normalizer + q
        out = self.dropout(out)
        out = out.transpose(1, 2).contiguous().view(batch, n_query, dim)
        return self.proj(out)


class GNOTHeterogeneousCrossAttention(nn.Module):
    """GNOT heterogeneous normalised attention over multiple input functions."""

    def __init__(self, dim: int, heads: int, branches: int, dropout: float) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("GNOT dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.query = nn.Linear(dim, dim)
        self.keys = nn.ModuleList([nn.Linear(dim, dim) for _ in range(branches)])
        self.values = nn.ModuleList([nn.Linear(dim, dim) for _ in range(branches)])
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_tokens: torch.Tensor, branches: list[torch.Tensor]) -> torch.Tensor:
        batch, n_query, dim = query_tokens.shape
        q = self.query(query_tokens).view(batch, n_query, self.heads, self.head_dim).transpose(1, 2)
        q = q.softmax(dim=-1)
        out = q
        for key_layer, value_layer, source in zip(self.keys, self.values, branches):
            n_source = source.shape[1]
            k = key_layer(source).view(batch, n_source, self.heads, self.head_dim).transpose(1, 2)
            v = value_layer(source).view(batch, n_source, self.heads, self.head_dim).transpose(1, 2)
            k = k.softmax(dim=-1)
            normalizer = (q * k.sum(dim=-2, keepdim=True)).sum(dim=-1, keepdim=True).clamp_min(1e-6)
            out = out + (q @ (k.transpose(-2, -1) @ v)) / normalizer
        out = self.dropout(out)
        return self.proj(out.transpose(1, 2).contiguous().view(batch, n_query, dim))


class GNOTGeometricMoEBlock(nn.Module):
    """GNOT cross/self-attention block with geometric soft domain decomposition."""

    def __init__(self, dim: int, heads: int, experts: int, dropout: float) -> None:
        super().__init__()
        self.cross_norm = nn.LayerNorm(dim)
        self.branch_norms = nn.ModuleList([nn.LayerNorm(dim), nn.LayerNorm(dim)])
        self.cross = GNOTHeterogeneousCrossAttention(dim, heads, 2, dropout)
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = GNOTLinearAttention(dim, heads, dropout)
        self.experts1 = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
            for _ in range(experts)
        ])
        self.experts2 = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
            for _ in range(experts)
        ])
        self.gate = nn.Sequential(
            nn.Linear(2, 2 * dim), nn.GELU(), nn.Linear(2 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, experts)
        )
        self.norm_after_cross = nn.LayerNorm(dim)
        self.norm_after_self = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _mix(x: torch.Tensor, experts: nn.ModuleList, weights: torch.Tensor) -> torch.Tensor:
        stacked = torch.stack([expert(x) for expert in experts], dim=-1)
        return (stacked * weights.unsqueeze(-2)).sum(dim=-1)

    def forward(self, x: torch.Tensor, branches: list[torch.Tensor], query_pos: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.gate(query_pos), dim=-1)
        normalised_branches = [norm(branch) for norm, branch in zip(self.branch_norms, branches)]
        x = x + self.dropout(self.cross(self.cross_norm(x), normalised_branches))
        x = x + self.norm_after_cross(self._mix(x, self.experts1, weights))
        x = x + self.dropout(self.self_attn(self.self_norm(x), self.self_norm(x)))
        x = x + self.norm_after_self(self._mix(x, self.experts2, weights))
        return x


class GNOTSparse(nn.Module):
    """Sparse-input GNOT adaptation for a fair PET comparison.

    Pressure observations and coefficient observations are represented as two
    heterogeneous input functions. Query coordinates form the trunk tokens.
    The network retains GNOT's L1-normalised linear attention and geometric
    mixture-of-experts gating, but does not receive the dense coefficient field.
    """

    def __init__(self, dim: int = 128, heads: int = 4, layers: int = 4, experts: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.pressure_branch = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.coefficient_branch = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.query_embed = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([GNOTGeometricMoEBlock(dim, heads, experts, dropout) for _ in range(layers)])
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def encode(self, ctx_feat: torch.Tensor, ctx_pos: torch.Tensor) -> list[torch.Tensor]:
        pressure = torch.cat([ctx_pos, ctx_feat[..., 0:1]], dim=-1)
        coefficient = torch.cat([ctx_pos, ((ctx_feat[..., 1:2] - 7.5) / 4.5)], dim=-1)
        return [self.pressure_branch(pressure), self.coefficient_branch(coefficient)]

    def predict_from_context(self, branches: list[torch.Tensor], query_pos: torch.Tensor) -> torch.Tensor:
        x = self.query_embed(query_pos)
        for block in self.blocks:
            x = block(x, branches, query_pos)
        return self.output(x)

    def forward(self, ctx_feat: torch.Tensor, ctx_pos: torch.Tensor, query_pos: torch.Tensor) -> torch.Tensor:
        return self.predict_from_context(self.encode(ctx_feat, ctx_pos), query_pos)


class SharedVariableOperator(nn.Module):
    """Shared spectral operator applied independently to every codomain token."""

    def __init__(self, channels: int, modes: int) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(channels, channels, modes, modes)
        self.local = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, variables, channels, height, width = x.shape
        flat = x.reshape(batch * variables, channels, height, width)
        out = self.spectral(flat) + self.local(flat)
        return out.reshape(batch, variables, channels, height, width)


class CodomainAttentionBlock(nn.Module):
    """Function-space self-attention across variable/codomain tokens."""

    def __init__(self, channels: int, modes: int, dropout: float) -> None:
        super().__init__()
        self.q_operator = SharedVariableOperator(channels, modes)
        self.k_operator = SharedVariableOperator(channels, modes)
        self.v_operator = SharedVariableOperator(channels, modes)
        self.out_operator = SharedVariableOperator(channels, modes)
        self.ffn_operator = SharedVariableOperator(channels, modes)
        self.ffn_local = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 1), nn.GELU(), nn.Dropout(dropout), nn.Conv2d(2 * channels, channels, 1)
        )
        self.dropout = nn.Dropout(dropout)
        self.scale = channels ** -0.5

    @staticmethod
    def _function_norm(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(-3, -2, -1), keepdim=True)
        variance = (x - mean).square().mean(dim=(-3, -2, -1), keepdim=True)
        return (x - mean) / torch.sqrt(variance + 1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalised = self._function_norm(x)
        q = self.q_operator(normalised)
        k = self.k_operator(normalised)
        v = self.v_operator(normalised)
        spatial_size = q.shape[-3] * q.shape[-2] * q.shape[-1]
        scores = torch.einsum('bichx,bjchx->bij', q, k) * self.scale / math.sqrt(spatial_size)
        attention = F.softmax(scores, dim=-1)
        mixed = torch.einsum('bij,bjchx->bichx', attention, v)
        x = x + self.dropout(self.out_operator(mixed))
        normalised = self._function_norm(x)
        spectral = self.ffn_operator(normalised)
        batch, variables, channels, height, width = normalised.shape
        local = self.ffn_local(normalised.reshape(batch * variables, channels, height, width))
        local = local.reshape(batch, variables, channels, height, width)
        return x + self.dropout(F.gelu(spectral + local))


class CoDANOSparse(nn.Module):
    """Sparse-input Codomain Attention Neural Operator adaptation.

    Four codomain tokens are used: observed pressure, observed coefficient,
    observation mask, and a zero-initialised output-pressure token. Each token
    receives variable-specific positional encoding. CoDA attention is computed
    as an inner product between whole token functions, matching the function-
    space attention principle while withholding all unobserved values.
    """

    def __init__(self, width: int = 48, modes: int = 12, layers: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.variables = 4
        self.width = width
        self.lift = nn.Sequential(nn.Conv2d(3, width, 1), nn.GELU(), nn.Conv2d(width, width, 1))
        self.variable_encoding = nn.Parameter(torch.randn(1, self.variables, width, 1, 1) * 0.02)
        self.blocks = nn.ModuleList([CodomainAttentionBlock(width, modes, dropout) for _ in range(layers)])
        self.output = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, 1, 1))

    def forward(self, grid_input: torch.Tensor) -> torch.Tensor:
        # grid_input: sparse_u, sparse_a, mask, x, y
        sparse_u, sparse_a, mask = grid_input[:, 0:1], grid_input[:, 1:2], grid_input[:, 2:3]
        coords = grid_input[:, 3:5]
        zero_output = torch.zeros_like(sparse_u)
        values = torch.stack([sparse_u[:, 0], sparse_a[:, 0], mask[:, 0], zero_output[:, 0]], dim=1)
        batch, variables, height, width = values.shape
        coords_rep = coords.unsqueeze(1).expand(-1, variables, -1, -1, -1)
        lift_input = torch.cat([values.unsqueeze(2), coords_rep], dim=2)
        tokens = self.lift(lift_input.reshape(batch * variables, 3, height, width))
        tokens = tokens.reshape(batch, variables, self.width, height, width) + self.variable_encoding
        for block in self.blocks:
            tokens = block(tokens)
        return self.output(tokens[:, 3])[:, 0]


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

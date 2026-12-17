"""Residual attention and equation corrections shared by the R-PET benchmarks."""

import math

import torch
from torch import nn


class ResidualAttentionBias(nn.Module):
    """Score observation pairs without allocating a pair-by-hidden tensor."""

    def __init__(self, input_dim: int, rank: int = 32, strength: float = 0.1):
        super().__init__()
        self.strength = strength
        self.tokens = nn.Sequential(nn.Linear(input_dim, 2 * rank), nn.SiLU())
        self.target = nn.Linear(2 * rank, rank)
        self.source = nn.Linear(2 * rank, rank)
        self.scale = math.sqrt(rank)
        nn.init.zeros_(self.target.weight)
        nn.init.zeros_(self.target.bias)

    def forward(self, known: torch.Tensor, coords: torch.Tensor, values: torch.Tensor):
        tokens = self.tokens(torch.cat((coords, values), dim=-1))
        correction = self.target(tokens) @ self.source(tokens).transpose(-1, -2)
        correction = (correction / self.scale).clamp(-5.0, 5.0)
        # Finite mask sentinels and -inf stay exactly as supplied by the benchmark.
        correction = correction.unsqueeze(1).masked_fill(known <= -1e4, 0.0)
        return known + self.strength * correction.to(known.dtype)

    def forward_flops(self, observations: int) -> int:
        """Count the linear projections and pair scores for one example."""
        embedding = self.tokens[0]
        rank = self.target.out_features
        return 2 * observations * (
            embedding.in_features * embedding.out_features
            + 2 * self.target.in_features * rank + observations * rank
        )


class ResidualEquation(nn.Module):
    """Learn a separate correction to the equation residual during training."""

    def __init__(self, input_dim: int, equations: int, weight: float = 1e-4):
        super().__init__()
        self.weight = weight
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, equations),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def loss(self, residual: torch.Tensor, coords: torch.Tensor, values: torch.Tensor,
             *, log1p: bool = False) -> torch.Tensor:
        correction = self.net(torch.cat((coords, values), dim=-1)).to(residual.dtype)
        corrected = residual + correction
        mse = corrected.square().sum(dim=-1).mean()
        if log1p:
            mse = torch.log1p(mse)
        return mse + self.weight * correction.square().mean()


def add_residual_arguments(parser):
    parser.add_argument("--beta_residual_attn", type=nonnegative_float, default=0.1,
                        help="Learned correction strength in the attention logits")
    parser.add_argument("--w_delta_reg", type=nonnegative_float, default=1e-4,
                        help="Squared correction penalty within the physics loss")


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("expected a finite nonnegative value")
    return number


def cuda_grad_scaler(enabled: bool):
    """Support both the device-specific and unified PyTorch AMP APIs."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)

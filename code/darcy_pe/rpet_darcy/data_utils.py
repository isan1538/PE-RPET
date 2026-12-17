#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def downsample(arr: np.ndarray, resolution: int, mode: str) -> np.ndarray:
    if arr.shape[-1] == resolution:
        return arr.astype(np.float32, copy=False)
    x = torch.from_numpy(arr[:, None]).float()
    if mode == "nearest":
        y = F.interpolate(x, size=(resolution, resolution), mode="nearest")
    elif mode == "bilinear":
        y = F.interpolate(x, size=(resolution, resolution), mode="bilinear", align_corners=True)
    else:
        raise ValueError(f"Unsupported downsample mode: {mode}")
    return y[:, 0].numpy().astype(np.float32)


def make_coords(resolution: int) -> np.ndarray:
    x = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    y = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    gx, gy = np.meshgrid(x, y, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel()], axis=-1).astype(np.float32)


def fixed_sensor_indices(resolution: int, n_obs: int, seed: int) -> np.ndarray:
    ii, jj = np.meshgrid(
        np.arange(1, resolution - 1),
        np.arange(1, resolution - 1),
        indexing="ij",
    )
    candidates = (ii * resolution + jj).ravel()
    if n_obs > len(candidates):
        raise ValueError(
            f"n_obs={n_obs} exceeds {len(candidates)} interior points at resolution={resolution}"
        )
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(candidates, size=n_obs, replace=False)).astype(np.int64)


@dataclass(frozen=True)
class DarcyMetadata:
    resolution: int
    n_obs: int
    sensor_seed: int
    u_scale: float
    train_size: int
    val_size: int
    test_size: int


class SparseDarcyDataset(Dataset):
    """Sparse Darcy reconstruction dataset.

    PET and amortized baselines receive only sparse pressure and coefficient
    observations at inference. The full coefficient is retained in each batch
    solely for training/evaluating the conservative PDE residual.
    """

    def __init__(
        self,
        path: str | Path,
        split: str,
        resolution: int,
        n_obs: int,
        sensor_seed: int,
        u_scale: Optional[float] = None,
    ) -> None:
        path = Path(path)
        with np.load(path, allow_pickle=False) as d:
            self.a = downsample(d[f"{split}_input"][:, 0], resolution, "nearest")
            self.u_phys = downsample(d[f"{split}_target"][:, 0], resolution, "bilinear")
        self.resolution = resolution
        self.coords = make_coords(resolution)
        self.obs_idx = fixed_sensor_indices(resolution, n_obs, sensor_seed)
        self.u_scale = float(u_scale) if u_scale is not None else 1.0

    def set_u_scale(self, value: float) -> None:
        if value <= 0:
            raise ValueError("u_scale must be positive")
        self.u_scale = float(value)

    def __len__(self) -> int:
        return len(self.a)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        a = self.a[index]
        u_phys = self.u_phys[index]
        flat_a = a.ravel()
        flat_u = u_phys.ravel()
        idx = self.obs_idx
        ctx_feat = np.stack(
            [flat_u[idx] / self.u_scale, flat_a[idx]], axis=-1
        ).astype(np.float32)
        return {
            "a": torch.from_numpy(a),
            "u": torch.from_numpy(u_phys / self.u_scale),
            "ctx_pos": torch.from_numpy(self.coords[idx]),
            "ctx_feat": torch.from_numpy(ctx_feat),
            "index": torch.tensor(index, dtype=torch.long),
        }


def dataset_sizes(path: str | Path) -> tuple[int, int, int]:
    with np.load(path, allow_pickle=False) as d:
        return (
            int(d["train_input"].shape[0]),
            int(d["val_input"].shape[0]),
            int(d["test_input"].shape[0]),
        )


def compute_train_u_scale(path: str | Path, resolution: int) -> float:
    with np.load(path, allow_pickle=False) as d:
        u = downsample(d["train_target"][:, 0], resolution, "bilinear")
    return float(np.sqrt(np.mean(u.astype(np.float64) ** 2)))


def boundary_indices(resolution: int, device: torch.device) -> torch.Tensor:
    grid = torch.arange(resolution * resolution, device=device).reshape(
        resolution, resolution
    )
    return torch.unique(
        torch.cat([grid[0], grid[-1], grid[:, 0], grid[:, -1]])
    )


def conservative_residual(u_phys: torch.Tensor, a_phys: torch.Tensor) -> torch.Tensor:
    """Finite-volume residual for -div(a grad u)=1 with discontinuous a.

    Args:
        u_phys: [B,H,W] physical pressure.
        a_phys: [B,H,W] physical coefficient.
    Returns:
        Residual at interior cells, shape [B,H-2,W-2].
    """
    if u_phys.ndim != 3 or a_phys.ndim != 3:
        raise ValueError("u_phys and a_phys must be [B,H,W]")
    if u_phys.shape != a_phys.shape:
        raise ValueError("u_phys and a_phys must have identical shapes")
    h = 1.0 / (u_phys.shape[-1] - 1)
    eps = torch.finfo(u_phys.dtype).eps
    ac = a_phys[:, 1:-1, 1:-1]
    axp = 2 * ac * a_phys[:, 2:, 1:-1] / (ac + a_phys[:, 2:, 1:-1] + eps)
    axm = 2 * ac * a_phys[:, :-2, 1:-1] / (ac + a_phys[:, :-2, 1:-1] + eps)
    ayp = 2 * ac * a_phys[:, 1:-1, 2:] / (ac + a_phys[:, 1:-1, 2:] + eps)
    aym = 2 * ac * a_phys[:, 1:-1, :-2] / (ac + a_phys[:, 1:-1, :-2] + eps)
    uc = u_phys[:, 1:-1, 1:-1]
    div = (
        axp * (u_phys[:, 2:, 1:-1] - uc)
        - axm * (uc - u_phys[:, :-2, 1:-1])
    ) / (h * h)
    div = div + (
        ayp * (u_phys[:, 1:-1, 2:] - uc)
        - aym * (uc - u_phys[:, 1:-1, :-2])
    ) / (h * h)
    return -div - 1.0


def boundary_loss(u_phys: torch.Tensor) -> torch.Tensor:
    values = torch.cat(
        [
            u_phys[:, 0, :],
            u_phys[:, -1, :],
            u_phys[:, 1:-1, 0],
            u_phys[:, 1:-1, -1],
        ],
        dim=-1,
    )
    return values.square().mean()


def per_sample_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, np.ndarray]:
    err = pred - true
    flat_err = err.reshape(len(err), -1)
    flat_true = true.reshape(len(true), -1)
    return {
        "relative_l2": np.linalg.norm(flat_err, axis=1)
        / (np.linalg.norm(flat_true, axis=1) + 1e-12),
        "mse": np.mean(flat_err**2, axis=1),
        "mae": np.mean(np.abs(flat_err), axis=1),
    }


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

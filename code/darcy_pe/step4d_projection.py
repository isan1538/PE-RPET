#!/usr/bin/env python3
"""Linear algebra of the projected measurements. float64, numpy.

  C = P delta,  P_ki = h^2 v_k(i) over the n = 139^2 interior nodes;  B = P 1;  W = P^T B
  centring H = I - 1 W^T / (W^T 1);  constrained operator M = P H = (I - B B^T / B^T B) P
H is never formed: M is computed as P minus a rank-one term."""
from __future__ import annotations

import math

import numpy as np
import torch

import weak_form as wf

EPS = np.finfo(np.float64).eps
N = 141


def _rows(centres, R, fam):
    return [{"family": fam, "R": R, "xc": x, "yc": y} for x in centres for y in centres]


def family_tables() -> dict:
    """Test-function families defined from geometry only (never from the missing term).
    L35: R=1/4, spacing 1/4 (9). L20: R=1/7, spacing 1/7 (36). L10: R=1/10, spacing 1/10 (81).
    Multiresolution: G + dyadic levels R=1/4 (9), 1/8 (49), 1/16 (225), spacing = R."""
    orig = wf.test_function_table()
    by = {f: [r for r in orig if r["family"] == f] for f in wf.FAMILIES}
    l10 = _rows([k / 10 for k in range(1, 10)], 0.1, "L10")
    multi = by["G"] + [r for m in (4, 8, 16) for r in _rows([k / m for k in range(1, m)], 1 / m, f"D{m}")]
    return {"G": by["G"], "L35": by["L35"], "L20": by["L20"], "G+L35": by["G"] + by["L35"], "G+L20": by["G"] + by["L20"],
            "original": orig, "original+L10": orig + l10, "multiresolution": multi}


def matrix(table, n: int = N) -> np.ndarray:
    """P [K, (n-2)^2], row-major interior node ordering (axis 0 = x), identical to coverage_matched_A."""
    h = 1.0 / (n - 1)
    X, Y = wf.nodes(n)
    X, Y = X[1:-1, 1:-1], Y[1:-1, 1:-1]
    return np.stack([wf.eval_test_function(r, X, Y).numpy().ravel() for r in table]) * h * h


def weights(P: np.ndarray):
    B = P.sum(1)
    return B, P.T @ B


def centred_operator(P: np.ndarray, W: np.ndarray) -> np.ndarray:
    """P H for centring weights W."""
    return P - np.outer(P.sum(1), W) / W.sum()


def centre(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    return x - (x @ W)[..., None] / W.sum() if x.ndim > 1 else x - (x @ W) / W.sum()


def svd(A: np.ndarray, scale: float | None = None):
    """(U, s, Vt, tolerance, rank) with tolerance = s_max * max(shape) * eps. scale: s_max of the parent operator,
    needed when A is what is left after removing a direction (A can then be pure rounding)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    tol = float((scale or s[0]) * max(A.shape) * EPS)
    return U, s, Vt, tol, int((s > tol).sum())


def spectrum_summary(A: np.ndarray) -> dict:
    _, s, _, tol, r = svd(A)
    p = s[:r] ** 2 / (s[:r] ** 2).sum()
    return {"rows": A.shape[0], "columns": A.shape[1], "rank": r, "tolerance": tol, "null_space_dimension": A.shape[1] - r,
            "s_max": float(s[0]), "s_min_nonzero": float(s[r - 1]), "condition_nonzero": float(s[0] / s[r - 1]),
            "effective_rank_participation": float(s[:r].sum() ** 2 / (s[:r] ** 2).sum()),
            "effective_rank_entropy": float(np.exp(-(p * np.log(p)).sum())),
            "rank_rel_1e-2": int((s > 1e-2 * s[0]).sum()), "rank_rel_1e-6": int((s > 1e-6 * s[0]).sum())}


def correlations(P: np.ndarray):
    Q = P / np.linalg.norm(P, axis=1, keepdims=True)
    G = Q @ Q.T
    off = G[~np.eye(len(G), dtype=bool)]
    return G, {"mean_abs_off_diagonal": float(np.abs(off).mean()) if off.size else 0.0,
               "max_abs_off_diagonal": float(np.abs(off).max()) if off.size else 0.0,
               "independent_measurements_participation": float(np.trace(G) ** 2 / (G * G).sum())}


def min_norm(A: np.ndarray, y: np.ndarray, scale: float | None = None) -> np.ndarray:
    """Minimum-Euclidean-norm x with A x = y (pseudoinverse, truncated at the reported tolerance)."""
    U, s, Vt, _, r = svd(A, scale)
    return Vt[:r].T @ ((U[:, :r].T @ y) / s[:r])


def observable_basis(P: np.ndarray) -> np.ndarray:
    """Orthonormal rows spanning range(P^T). Its orthogonal complement is null(P), which lies inside the
    zero-weighted-mean subspace, so the split is valid for constrained and unconstrained corrections."""
    _, _, Vt, _, r = svd(P)
    return Vt[:r]


def split(e: np.ndarray, V: np.ndarray):
    obs = V.T @ (V @ e)
    return obs, e - obs


def pearson(x, y):
    x, y = x - x.mean(), y - y.mean()
    den = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y) / den if den > 0 else None


def metrics(x: np.ndarray, t: np.ndarray, W: np.ndarray, P: np.ndarray) -> dict:
    """Recovery of target t by x (both flattened interior fields). Undefined ratios are None, never 0."""
    e, tn = x - t, float(np.linalg.norm(t))
    B = P.sum(1)
    proj = lambda v: math.sqrt(float(((P @ v) ** 2).sum() / (B * B).sum()))  # noqa: E731
    pt = proj(t)
    return {"rel_l2": float(np.linalg.norm(e)) / tn if tn > 0 else None, "rmse": float(np.sqrt(np.mean(e * e))), "pearson": pearson(x, t),
            "amplitude_ratio": float(np.linalg.norm(x)) / tn if tn > 0 else None, "weighted_mean": float(W @ x / W.sum()),
            "projected_error": proj(e), "projected_rel": proj(e) / pt if pt > 0 else None}


class Observer:
    """Observable / unobservable split on torch tensors (diagnostics during training)."""

    def __init__(self, device, n: int = N):
        self.V = torch.from_numpy(observable_basis(matrix(wf.test_function_table(), n))).to(device)

    def norms(self, e: torch.Tensor) -> dict:
        x = e.double().flatten()
        obs = self.V.T @ (self.V @ x)
        return {"error_norm": float(x.norm()), "observable_error_norm": float(obs.norm()), "unobservable_error_norm": float((x - obs).norm())}

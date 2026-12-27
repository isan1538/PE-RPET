#!/usr/bin/env python3
"""Step 4A weak-form Darcy operators (approved choices D1-D7, D9; STEP4A_weak_form_spec.md).

Grid: n x n nodes on the unit square, h = 1/(n-1), array axis 0 = x, axis 1 = y. Every field (u, v, delta, W) is the
bilinear interpolant of its nodal values inside each of the (n-1)^2 cells. Every integral uses the same 2x2 Gauss rule
(weights h^2/4), which is exact for a product of two bilinears. All arithmetic is in the dtype of the inputs
(float64 everywhere in the diagnostic).
"""
from __future__ import annotations

import math

import torch

_G = ((1.0 - 1.0 / math.sqrt(3.0)) / 2.0, (1.0 + 1.0 / math.sqrt(3.0)) / 2.0)
GAUSS = [(xi, eta) for xi in _G for eta in _G]  # reference cell [0,1]^2
FAMILIES = ("G", "L35", "L20")


# ------------------------------------------------------------------------------------ test functions
def _phi(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t.abs() < 1.0, (1.0 - t * t) ** 2, torch.zeros_like(t))


def test_function_table() -> list[dict]:
    """46 functions from geometry only: G = sin sin; L35: R = 1/4, centres {1/4,1/2,3/4}; L20: R = 1/7, centres k/7."""
    rows = [{"family": "G", "R": None, "xc": 0.5, "yc": 0.5}]
    for fam, R, centres in (("L35", 0.25, [0.25, 0.5, 0.75]), ("L20", 1.0 / 7.0, [k / 7.0 for k in range(1, 7)])):
        rows += [{"family": fam, "R": R, "xc": xc, "yc": yc} for xc in centres for yc in centres]
    for k, r in enumerate(rows):
        r["k"] = k
    return rows


def eval_test_function(row: dict, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if row["family"] == "G":
        return torch.sin(math.pi * x) * torch.sin(math.pi * y)
    return _phi((x - row["xc"]) / row["R"]) * _phi((y - row["yc"]) / row["R"])


def analytic_integral(row: dict) -> float:
    if row["family"] == "G":
        return 4.0 / math.pi ** 2
    return (row["R"] * 16.0 / 15.0) ** 2


def nodes(n: int, dtype=torch.float64, device="cpu"):
    x = torch.arange(n, dtype=dtype, device=device) / (n - 1)
    return torch.meshgrid(x, x, indexing="ij")


def test_functions(n: int, dtype=torch.float64, device="cpu") -> torch.Tensor:
    """[46, n, n] nodal values; boundary nodes are exactly zero."""
    X, Y = nodes(n, dtype, device)
    V = torch.stack([eval_test_function(r, X, Y) for r in test_function_table()])
    V[:, 0, :] = 0.0
    V[:, -1, :] = 0.0
    V[:, :, 0] = 0.0
    V[:, :, -1] = 0.0
    return V


# ------------------------------------------------------------------------------------ interpolation / quadrature
def _corners(z: torch.Tensor):
    return z[..., :-1, :-1], z[..., 1:, :-1], z[..., :-1, 1:], z[..., 1:, 1:]  # 00, 10, 01, 11 (first index = x)


def gauss_values(z: torch.Tensor) -> torch.Tensor:
    """[..., n, n] nodal -> [..., 4, n-1, n-1] values at the four Gauss points."""
    z00, z10, z01, z11 = _corners(z)
    return torch.stack([(1 - xi) * (1 - eta) * z00 + xi * (1 - eta) * z10 + (1 - xi) * eta * z01 + xi * eta * z11
                        for xi, eta in GAUSS], dim=-3)


def gauss_grads(z: torch.Tensor):
    """(z_x, z_y), each [..., 4, n-1, n-1]."""
    n = z.shape[-1]
    h = 1.0 / (n - 1)
    z00, z10, z01, z11 = _corners(z)
    zx = torch.stack([((1 - eta) * (z10 - z00) + eta * (z11 - z01)) / h for _, eta in GAUSS], dim=-3)
    zy = torch.stack([((1 - xi) * (z01 - z00) + xi * (z11 - z10)) / h for xi, _ in GAUSS], dim=-3)
    return zx, zy


def integrate_product(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """integral(p q) for nodal p [B, n, n] and q [K, n, n] -> [B, K]."""
    h = 1.0 / (p.shape[-1] - 1)
    return torch.einsum("bgij,kgij->bk", gauss_values(p), gauss_values(q)) * (h * h / 4.0)


def basis_integrals(V: torch.Tensor) -> torch.Tensor:
    """B_k = integral(v_k), same quadrature."""
    one = torch.ones((1,) + V.shape[1:], dtype=V.dtype, device=V.device)
    return integrate_product(one, V)[0]


# ------------------------------------------------------------------------------------ permeability, weak operator
def _harm(p, q):
    return 2.0 * p * q / (p + q)


def cell_coefficients(a: torch.Tensor):
    """Directional cell coefficients: harmonic along the flux direction, arithmetic across it (D2)."""
    a00, a10, a01, a11 = _corners(a)
    ax = 0.5 * (_harm(a00, a10) + _harm(a01, a11))
    ay = 0.5 * (_harm(a00, a01) + _harm(a10, a11))
    return ax, ay


def weak_terms(u: torch.Tensor, a: torch.Tensor, Vx: torch.Tensor, Vy: torch.Tensor):
    """Per-cell contributions of A_k = integral(a grad u . grad v_k).

    u, a: [B, n, n]; (Vx, Vy) = gauss_grads(V), [K, 4, n-1, n-1].
    Returns cells [B, K, n-1, n-1] (A_k = cells.sum) and absq [B, K] = sum of |quadrature terms|."""
    h = 1.0 / (u.shape[-1] - 1)
    ax, ay = cell_coefficients(a)
    ux, uy = gauss_grads(u)
    fx, fy = ax.unsqueeze(1) * ux, ay.unsqueeze(1) * uy
    w = h * h / 4.0
    cells = (torch.einsum("bgij,kgij->bkij", fx, Vx) + torch.einsum("bgij,kgij->bkij", fy, Vy)) * w
    absq = (torch.einsum("bgij,kgij->bk", fx.abs(), Vx.abs()) + torch.einsum("bgij,kgij->bk", fy.abs(), Vy.abs())) * w
    return cells, absq


def weak_A(u, a, V):
    cells, _ = weak_terms(u, a, *gauss_grads(V))
    return cells.sum(dim=(-1, -2))


def ls_source(A: torch.Tensor, B: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
    """f_LS = sum_k A_k B_k / sum_k B_k^2 per sample (A [S, K], B [K]); keep: [K] or [S, K] bool. NaN if empty."""
    m = torch.ones_like(A) if keep is None else keep.to(A.dtype).expand_as(A)
    return (A * B * m).sum(1) / (B * B * m).sum(1)


# ------------------------------------------------------------------------------------ zero-mean correction (D7)
def weak_weight(V: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """W(x) = sum_k B_k v_k(x), nodal values (the bilinear interpolant of a sum is the sum of the interpolants)."""
    return torch.einsum("k,kij->ij", B, V)


def center_weak(delta: torch.Tensor, W: torch.Tensor):
    """delta_c = delta - integral(W delta)/integral(W), per sample, with the weak-form quadrature.

    delta: [B, n, n] nodal on ALL nodes (the constant is subtracted everywhere, boundary nodes included, so that
    integral(delta_c v) = integral(delta v) - m integral(v)). Gradients pass through the mean. Returns (delta_c, m)."""
    if delta.ndim != 3 or delta.shape[1:] != W.shape:
        raise ValueError("delta must be [B,n,n] matching W [n,n]")
    den = integrate_product(torch.ones_like(W)[None], W[None])[0, 0]
    if not float(den) > 0:
        raise ValueError("empty weak-form weight: integral(W) <= 0")
    m = integrate_product(delta, W[None])[:, 0] / den
    return delta - m[:, None, None], m


def centering_identity(delta_c: torch.Tensor, delta: torch.Tensor, V: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """|sum_k B_k integral(delta_c v_k)| / sum_k B_k integral(|delta| v_k), per sample."""
    num = (integrate_product(delta_c, V) * B).sum(1).abs()
    den = (integrate_product(delta.abs(), V) * B).sum(1)
    return num / den.clamp_min(torch.finfo(delta.dtype).tiny)


# ------------------------------------------------------------------------------------ strong forms / interfaces
def strong_Lu(u: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Existing 5-point finite-volume -div(a grad u) at interior nodes (harmonic face coefficients)."""
    h = 1.0 / (u.shape[-1] - 1)
    ac, uc = a[:, 1:-1, 1:-1], u[:, 1:-1, 1:-1]
    flux = (_harm(ac, a[:, 2:, 1:-1]) * (u[:, 2:, 1:-1] - uc) - _harm(ac, a[:, :-2, 1:-1]) * (uc - u[:, :-2, 1:-1])
            + _harm(ac, a[:, 1:-1, 2:]) * (u[:, 1:-1, 2:] - uc) - _harm(ac, a[:, 1:-1, :-2]) * (uc - u[:, 1:-1, :-2]))
    return -flux / (h * h)


def face_sum_A(u: torch.Tensor, a: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Lumped face-flux weak form sum_faces a_face du dv -> [B, K] (equals h^2 sum v L_h u identically)."""
    ax = _harm(a[:, 1:, :], a[:, :-1, :]) * (u[:, 1:, :] - u[:, :-1, :])
    ay = _harm(a[:, :, 1:], a[:, :, :-1]) * (u[:, :, 1:] - u[:, :, :-1])
    return (torch.einsum("bij,kij->bk", ax, V[:, 1:, :] - V[:, :-1, :])
            + torch.einsum("bij,kij->bk", ay, V[:, :, 1:] - V[:, :, :-1]))


def coverage_matched_A(Lu: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """A^S_k = h^2 sum_interior v_k L_h u, [B, K] (S3; A^S_k/B_k = sum v L_h u / sum v)."""
    h = 1.0 / (V.shape[-1] - 1)
    return torch.einsum("bij,kij->bk", Lu, V[:, 1:-1, 1:-1]) * (h * h)


def interface_cells(a: torch.Tensor) -> torch.Tensor:
    """[B, n-1, n-1]: cells whose four corner permeabilities are not all equal."""
    a00, a10, a01, a11 = _corners(a)
    return (a10 != a00) | (a01 != a00) | (a11 != a00)


def support_cells(V: torch.Tensor) -> torch.Tensor:
    """[K, n-1, n-1]: cells on which v_k is not identically zero."""
    v00, v10, v01, v11 = _corners(V)
    return (v00 > 0) | (v10 > 0) | (v01 > 0) | (v11 > 0)


def jump_nodes(a: torch.Tensor) -> torch.Tensor:
    c = a[:, 1:-1, 1:-1]
    return ((a[:, 2:, 1:-1] != c) | (a[:, :-2, 1:-1] != c) | (a[:, 1:-1, 2:] != c) | (a[:, 1:-1, :-2] != c))

#!/usr/bin/env python3
"""Step 4B physics objectives (the term that is multiplied by the physics weight). NEW file; nothing existing changed.

  strong    (A, D): mean over ALL interior nodes of (L_h u - f [+ delta_c])^2, existing finite-volume operator.
  projected (B, E): sum_k (A^S_k - f B_k [+ C^S_k])^2 / sum_k B_k^2, mean over samples (project first, then square).
  weak      (C, F): sum_k (A^W_k - f B_k [+ C^W_k])^2 / sum_k B_k^2, mean over samples (Step 4A operators).

delta is the raw equation correction at the interior nodes (None for PET). delta_c is centred per sample, the mean is
never detached: strong uses uniform weights, projected W_i = sum_k B_k v_k(i), weak the same W integrated with the
Step 4A Gauss quadrature (delta = 0 on boundary nodes before centring, constant removed at all nodes).
Penalty (all formulations): w_delta_reg * mean over samples and INTERIOR nodes of delta_c^2; it is part of the physics
objective, so it is multiplied by the physics weight (as in Steps 2 and 3)."""
from __future__ import annotations

import torch

import darcy_pe as dp
import pe_plan_step3 as p3
import weak_form as wf

FORMS = ("strong", "projected", "weak")
CONFIGS = {("pet", "strong"): "A", ("pet", "projected"): "B", ("pet", "weak"): "C",
           ("rpet", "strong"): "D", ("rpet", "projected"): "E", ("rpet", "weak"): "F"}


class Grid4B:
    """The 46 test functions of Step 4A on the data grid, in the requested dtype."""

    def __init__(self, n: int, dtype=torch.float64, device="cpu"):
        V = wf.test_functions(n, device=device)
        B = wf.basis_integrals(V)
        self.n, self.dtype = n, dtype
        self.V, self.B = V.to(dtype), B.to(dtype)
        self.W = wf.weak_weight(V, B).to(dtype)
        self.table = wf.test_function_table()


def physics_terms(form: str, u: torch.Tensor, a: torch.Tensor, f: torch.Tensor, delta: torch.Tensor | None,
                  grid: Grid4B, w_reg: float) -> dict:
    """u, a: [B,n,n] physical pressure and permeability in one dtype; f: scalar; delta: [B,n-2,n-2] or None.
    Returns res (residual term), pen (weighted correction penalty), R, A, C, delta_c (tensors, graph attached)."""
    if u.dtype != a.dtype or (delta is not None and delta.dtype != u.dtype):
        raise ValueError("u, a, delta must share one dtype")
    zero = torch.zeros((), dtype=u.dtype, device=u.device)
    out = {"pen": zero, "C": None, "A": None, "delta_c": None}
    if form == "strong":
        r = dp.operator(u, a) - f
        weight = torch.ones_like(r)
        denom = weight.sum().clamp_min(1.0)
        if delta is not None:
            dc, _ = p3.center_delta(delta, weight)
            res = ((r + dc).square() * weight).sum() / denom
            out["pen"] = w_reg * (dc.square() * weight).sum() / denom
            out["delta_c"] = dc
        else:
            res = (r.square() * weight).sum() / denom
        out.update(res=res, R=r if delta is None else r + out["delta_c"])
        return out
    B = grid.B
    den = (B * B).sum()
    if form == "projected":
        A = wf.coverage_matched_A(wf.strong_Lu(u, a), grid.V)
        R = A - f * B
        if delta is not None:
            w = grid.W[1:-1, 1:-1]
            m = (delta * w).sum(dim=(1, 2)) / w.sum()
            dc = delta - m[:, None, None]
            out["C"] = wf.coverage_matched_A(dc, grid.V)
            out["delta_c"] = dc
            R = R + out["C"]
    elif form == "weak":
        A = wf.weak_A(u, a, grid.V)
        R = A - f * B
        if delta is not None:
            full = torch.zeros_like(u)
            full[:, 1:-1, 1:-1] = delta
            dc, _ = wf.center_weak(full, grid.W)
            out["C"] = wf.integrate_product(dc, grid.V)
            out["delta_c"] = dc[:, 1:-1, 1:-1]
            R = R + out["C"]
    else:
        raise ValueError(f"unknown formulation {form!r}")
    if out["delta_c"] is not None:
        out["pen"] = w_reg * out["delta_c"].square().mean()
    out.update(res=((R * R).sum(dim=1) / den).mean(), A=A, R=R)
    return out


def analytic_source(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Minimiser over one shared f of mean_s sum_k (A_sk - f B_k)^2 / sum B^2."""
    return (A * B).sum(dim=1).mean() / (B * B).sum()

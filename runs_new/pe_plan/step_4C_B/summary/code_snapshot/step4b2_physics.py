#!/usr/bin/env python3
"""Step 4B-2 physics objective. NEW file; step4b_physics.py (4B-1) is unchanged and still used for strong/projected.

Approved changes relative to 4B-1:
  D8   fixed physics weights per configuration (W_PDE), never tuned.
  D10  weak form only: the raw correction network is evaluated on ALL nodes (boundary included), and centred with the
       Step 4A weighted mean m = integral(W delta)/integral(W), same quadrature and bilinear interpolation as C_k.
  D11  L_delta = mean(delta_c^2) over INTERIOR nodes and samples; physics objective = residual + w_delta_reg * L_delta.
  D12  float32 in training, float64 for reference/final diagnostics."""
from __future__ import annotations

import torch

import pe_plan_step3 as p3
import step4b_physics as ph
import weak_form as wf

W_PDE = {"A": 1e-6, "B": 3.5e-4, "C": 3.5e-4, "D": 1e-6, "E": 3.5e-4, "F": 3.5e-4}
W_DELTA_REG = 1e-4
CONFIG = {"A": ("pet", "strong"), "B": ("pet", "projected"), "C": ("pet", "weak"),
          "D": ("rpet", "strong"), "E": ("rpet", "projected"), "F": ("rpet", "weak")}
NAMES = {"A": "A_pet_strong", "B": "B_pet_projected", "C": "C_pet_weak",
         "D": "D_rpet_strong", "E": "E_rpet_projected", "F": "F_rpet_weak"}
F_INITS = (0.936, 2.0)


def delta_all_nodes(model, full_norm: torch.Tensor, a: torch.Tensor, coords: torch.Tensor, n: int) -> torch.Tensor:
    """Raw correction on every node [B,n,n]; same inputs as the interior evaluation (predicted normalised pressure,
    (a-7.5)/4.5, coordinates). The network output is used on the boundary too; nothing is forced to zero."""
    x = coords.reshape(n, n, 2).unsqueeze(0).expand(full_norm.shape[0], -1, -1, -1)
    values = torch.stack((full_norm.float(), (a.float() - 7.5) / 4.5), dim=-1)
    return model.equation_correction.net(torch.cat((x, values), dim=-1)).float().squeeze(-1)


def raw_delta(form: str, model, full_norm, a, coords, n):
    """None for PET; all nodes for the weak form (D10); interior nodes otherwise (unchanged)."""
    if model.equation_correction is None:
        return None
    if form == "weak":
        return delta_all_nodes(model, full_norm, a, coords, n)
    return p3.delta_of3(model, full_norm, a, coords, n)


def physics_terms(form, u, a, f, delta, grid: ph.Grid4B, w_reg: float) -> dict:
    """Returns res, pen (= w_reg * L_delta), L_delta, R, A, C, delta_c (interior), delta_c_full (weak only)."""
    if form != "weak" or delta is None:
        t = ph.physics_terms(form, u, a, f, delta, grid, w_reg)
        t["delta_c_full"] = None
    else:
        if delta.shape != u.shape or delta.dtype != u.dtype:
            raise ValueError("weak form needs the correction on all nodes, same shape and dtype as u")
        A = wf.weak_A(u, a, grid.V)
        dc, _ = wf.center_weak(delta, grid.W)
        C = wf.integrate_product(dc, grid.V)
        R = A - f * grid.B + C
        inner = dc[:, 1:-1, 1:-1]
        t = {"res": ((R * R).sum(dim=1) / (grid.B * grid.B).sum()).mean(), "pen": w_reg * inner.square().mean(),
             "A": A, "C": C, "R": R, "delta_c": inner, "delta_c_full": dc}
    t["L_delta"] = t["pen"] * 0 if t["delta_c"] is None else t["delta_c"].square().mean()
    return t


def centred(form, delta, grid: ph.Grid4B):
    """(delta_c, m) with the centring of the formulation, for diagnostics. delta as returned by raw_delta."""
    if form == "weak":
        return wf.center_weak(delta, grid.W)
    w = torch.ones_like(delta) if form == "strong" else grid.W[1:-1, 1:-1].to(delta.dtype).expand_as(delta)
    return p3.center_delta(delta, w)

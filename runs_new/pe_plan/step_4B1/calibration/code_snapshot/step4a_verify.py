#!/usr/bin/env python3
"""Step 4A verification stages V0-V4. Each row: {stage, check, value, limit, status}; status PASS/FAIL/INFO.

V0 algebra, V1 constant a, V2 smooth a, V3 layered a, V4 true Darcy fields. No model is involved. Limits are fixed
here, before any run, and none of them refers to the Darcy source being 1 (V1-V3 use manufactured problems with their
own known source)."""
from __future__ import annotations

import math

import numpy as np
import torch

import weak_form as wf

N_LEVELS = (71, 141, 281)
MIN_ORDER = 1.8
B_MIN = 1e-3
B_REL_TOL = 1e-3


def row(stage, check, value, limit=None, ok=None):
    status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
    return {"stage": stage, "check": check, "value": value, "limit": limit, "status": status}


def le(stage, check, value, limit):
    value = float(value)
    return row(stage, check, value, f"<= {limit:g}", math.isfinite(value) and value <= limit)


def rel(x, y):
    return float(((x - y).abs().max() / y.abs().max().clamp_min(1e-300)))


# ------------------------------------------------------------------------------------------------ V0
def v0(device="cpu"):
    rows, n = [], 141
    gen = torch.Generator().manual_seed(0)
    u = torch.randn((2, n, n), generator=gen, dtype=torch.float64).to(device)
    a = (3.0 + 9.0 * (torch.rand((2, n, n), generator=gen) > 0.5).double()).to(device)
    V = wf.test_functions(n, device=device)
    B = wf.basis_integrals(V)
    Lu = wf.strong_Lu(u, a)
    rows.append(le("V0", "face-sum identity (random u, a): rel diff", rel(wf.face_sum_A(u, a, V), wf.coverage_matched_A(Lu, V)), 1e-9))
    one = torch.ones((1, n, n), dtype=torch.float64, device=device)
    rows.append(le("V0", "area of the unit square by quadrature: abs error", abs(float(wf.integrate_product(one, one)[0, 0]) - 1.0), 1e-12))
    table = wf.test_function_table()
    exact = torch.tensor([wf.analytic_integral(r) for r in table], dtype=torch.float64, device=device)
    ring = torch.cat([V[:, 0], V[:, -1], V[:, :, 0], V[:, :, -1]], dim=1)
    rows.append(le("V0", "max |v_k| on boundary nodes", ring.abs().max(), 0.0))
    rows.append(le("V0", "max rel diff discrete vs analytic B_k", ((B - exact).abs() / exact).max(), B_REL_TOL))
    rows.append(row("V0", "min B_k", float(B.min()), f">= {B_MIN:g}", float(B.min()) >= B_MIN))
    rows.append(le("V0", "max |max v_k - 1|", (V.amax(dim=(1, 2)) - 1.0).abs().max(), 1e-12))
    rows.append(row("V0", "number of test functions", len(table), "== 46", len(table) == 46))
    # exactness: global bilinears u = c.(1,x,y,xy), v = d.(1,x,y,xy), constant a
    X, Y = wf.nodes(n, device=device)
    c, d, a0 = (0.3, -1.2, 0.7, 2.5), (-0.4, 0.9, 1.3, -1.7), 5.0
    bil = lambda k: k[0] + k[1] * X + k[2] * Y + k[3] * X * Y
    A = float(wf.weak_A(bil(c)[None], torch.full_like(X, a0)[None], bil(d)[None])[0, 0])
    ex = a0 * ((c[1] * d[1] + (c[1] * d[3] + c[3] * d[1]) / 2 + c[3] * d[3] / 3)
               + (c[2] * d[2] + (c[2] * d[3] + c[3] * d[2]) / 2 + c[3] * d[3] / 3))
    rows.append(le("V0", "bilinear u, v, constant a: rel error", abs(A - ex) / abs(ex), 1e-10))
    # D7 centering with the same interpolation and quadrature
    delta = (torch.randn((3, n, n), generator=gen, dtype=torch.float64) + 0.7).to(device)
    delta[:, 0] = delta[:, -1] = 0.0
    delta[:, :, 0] = delta[:, :, -1] = 0.0
    W = wf.weak_weight(V, B)
    dc, m = wf.center_weak(delta, W)
    rows.append(le("V0", "D7 identity sum_k B_k int(delta_c v_k) (random delta): rel", wf.centering_identity(dc, delta, V, B).max(), 1e-10))
    rows.append(le("V0", "D7 int(W delta_c) / int(W |delta|)",
                   (wf.integrate_product(dc, W[None]).abs() / wf.integrate_product(delta.abs(), W[None])).max(), 1e-10))
    nodal = (delta * W).sum(dim=(1, 2)) / W.sum()
    rows.append(row("V0", "|nodal weighted mean - quadrature mean| max (they are different operators)", float((nodal - m).abs().max())))
    c0 = torch.full((1, n, n), 2.0, dtype=torch.float64, device=device)
    rows.append(le("V0", "D7 constant field centres to zero: max |delta_c|", wf.center_weak(c0, W)[0].abs().max(), 1e-12))
    return rows


# ------------------------------------------------------------------------------------------------ manufactured
def _support(r):
    if r["family"] == "G":
        return (0.0, 1.0), (0.0, 1.0)
    return (r["xc"] - r["R"], r["xc"] + r["R"]), (r["yc"] - r["R"], r["yc"] + r["R"])


def reference_weighted_source(f_fn, device="cpu", order=80):
    """f_k = int(f v_k)/int(v_k) with the analytic v_k and f (high-order Gauss-Legendre over each support)."""
    z, w = np.polynomial.legendre.leggauss(order)
    z, w = torch.from_numpy(z).to(device), torch.from_numpy(w).to(device)
    out = []
    for r in wf.test_function_table():
        (x0, x1), (y0, y1) = _support(r)
        x = (x0 + x1) / 2 + (x1 - x0) / 2 * z
        y = (y0 + y1) / 2 + (y1 - y0) / 2 * z
        X, Y = torch.meshgrid(x, y, indexing="ij")
        ww = torch.outer(w, w)
        v = wf.eval_test_function(r, X, Y)
        out.append(float((ww * f_fn(X, Y) * v).sum() / (ww * v).sum()))
    return torch.tensor(out, dtype=torch.float64, device=device)


def _smooth_case(stage, a_fn, u_fn, f_fn, device):
    rows, errs = [], {}
    ref = reference_weighted_source(f_fn, device)
    for n in N_LEVELS:
        X, Y = wf.nodes(n, device=device)
        V = wf.test_functions(n, device=device)
        B = wf.basis_integrals(V)
        A = wf.weak_A(u_fn(X, Y)[None], a_fn(X, Y)[None], V)
        fk = A[0] / B
        ls_ref = float((ref * B * B).sum() / (B * B).sum())
        errs[n] = {"max_k": float((fk - ref).abs().max()), "G": float((fk[0] - ref[0]).abs()),
                   "f_LS_all": abs(float(wf.ls_source(A, B)[0]) - ls_ref)}
        for key, val in errs[n].items():
            rows.append(row(stage, f"N={n} abs error {key}", val))
    for lo, hi in zip(N_LEVELS, N_LEVELS[1:]):
        for key in ("max_k", "G", "f_LS_all"):
            order = math.log(errs[lo][key] / errs[hi][key]) / math.log((hi - 1) / (lo - 1))
            gate = order >= MIN_ORDER if key == "max_k" else None
            rows.append(row(stage, f"observed order {key} N={lo}->{hi}", order, f">= {MIN_ORDER}" if gate is not None else None, gate))
    return rows


def v1(device="cpu"):
    pi = math.pi
    u = lambda X, Y: torch.sin(pi * X) * torch.sin(pi * Y)
    return _smooth_case("V1", lambda X, Y: torch.ones_like(X), u, lambda X, Y: 2 * pi ** 2 * u(X, Y), device)


def v2(device="cpu"):
    pi = math.pi
    u = lambda X, Y: torch.sin(pi * X) * torch.sin(pi * Y)
    a = lambda X, Y: 2.0 + X * Y
    f = lambda X, Y: (a(X, Y) * 2 * pi ** 2 * u(X, Y)
                      - (Y * pi * torch.cos(pi * X) * torch.sin(pi * Y) + X * pi * torch.sin(pi * X) * torch.cos(pi * Y)))
    return _smooth_case("V2", a, u, f, device)


def layered_problem(n, device="cpu", a_left=3.0, a_right=12.0):
    """-(a(x) u')' = 1, u(0)=u(1)=0, a jumps at the dual-cell edge x0 = 1/2 + h/2. Exact piecewise quadratic u."""
    h = 1.0 / (n - 1)
    x0 = ((n - 1) // 2 + 0.5) * h
    I0 = x0 / a_left + (1 - x0) / a_right
    I1 = x0 ** 2 / (2 * a_left) + (1 - x0 ** 2) / (2 * a_right)
    c = I1 / I0
    x = torch.arange(n, dtype=torch.float64, device=device) / (n - 1)
    left = (c * x - x * x / 2) / a_left
    right = (c * x0 - x0 * x0 / 2) / a_left + (c * (x - x0) - (x * x - x0 * x0) / 2) / a_right
    u = torch.where(x < x0, left, right)
    a = torch.where(x < x0, torch.full_like(x, a_left), torch.full_like(x, a_right))
    return u[:, None].expand(n, n).clone(), a[:, None].expand(n, n).clone()


def v3(device="cpu"):
    rows = []
    fam = [r["family"] for r in wf.test_function_table()]
    for n in N_LEVELS:
        u, a = layered_problem(n, device)
        V = wf.test_functions(n, device=device)
        B = wf.basis_integrals(V)
        A = wf.weak_A(u[None], a[None], V)
        fk = A[0] / B
        G = float(fk[0])
        ls = float(wf.ls_source(A, B)[0])
        gate = n == 141
        rows.append(le("V3", f"N={n} |f_G - 1|", abs(G - 1), 1e-4) if gate else row("V3", f"N={n} |f_G - 1|", abs(G - 1)))
        rows.append(le("V3", f"N={n} |f_LS_all - 1|", abs(ls - 1), 1e-4) if gate else row("V3", f"N={n} |f_LS_all - 1|", abs(ls - 1)))
        for name in wf.FAMILIES:
            idx = [k for k, f in enumerate(fam) if f == name]
            rows.append(row("V3", f"N={n} max_k |f_k - 1| family {name}", float((fk[idx] - 1).abs().max())))
    return rows


# ------------------------------------------------------------------------------------------------ V4
def v4(split, u, a, f_star_saved, device="cpu", batch=8):
    """u, a: [S, n, n] float64 true fields of one split (physical units). f_star_saved: strong-form all-interior
    pooled mean L_h u recorded by the earlier runs (None in smoke tests)."""
    rows, stage = [], f"V4-{split}"
    n = u.shape[-1]
    V = wf.test_functions(n, device=device)
    B = wf.basis_integrals(V)
    Vx, Vy = wf.gauss_grads(V)
    W = wf.weak_weight(V, B)
    gen = torch.Generator().manual_seed(1)
    ident = d7 = f32 = bmax = cancel_min = 0.0
    cancel_min = float("inf")
    bsq, bcount, lu_sum, finite = 0.0, 0, 0.0, True
    for s in range(0, len(u), batch):
        ub, ab = u[s:s + batch].to(device), a[s:s + batch].to(device)
        cells, absq = wf.weak_terms(ub, ab, Vx, Vy)
        A = cells.sum(dim=(-1, -2))
        Lu = wf.strong_Lu(ub, ab)
        finite &= bool(torch.isfinite(A).all() and torch.isfinite(Lu).all())
        ident = max(ident, rel(wf.face_sum_A(ub, ab, V), wf.coverage_matched_A(Lu, V)))
        d = (torch.randn(ub.shape, generator=gen, dtype=torch.float64) + 0.3).to(device)
        dc, _ = wf.center_weak(d, W)
        d7 = max(d7, float(wf.centering_identity(dc, d, V, B).max()))
        A32, _ = wf.weak_terms(ub.float(), ab.float(), Vx.float(), Vy.float())
        fls32 = wf.ls_source(A32.sum(dim=(-1, -2)).double(), B)
        fls64 = wf.ls_source(A, B)
        f32 = max(f32, float(((fls32 - fls64).abs() / fls64.abs()).max()))
        cancel_min = min(cancel_min, float((A.abs() / absq).min()))
        ring = torch.cat([ub[:, 0], ub[:, -1], ub[:, 1:-1, 0], ub[:, 1:-1, -1]], dim=1)
        bmax = max(bmax, float(ring.abs().max()))
        bsq += float((ring ** 2).sum())
        bcount += ring.numel()
        lu_sum += float(Lu.sum())
    f_star = lu_sum / (len(u) * (n - 2) ** 2)
    rows.append(row(stage, "number of fields", len(u)))
    rows.append(row(stage, "all A_k and L_h u finite", float(finite), "== 1", finite))
    rows.append(le(stage, "face-sum identity on true fields: rel diff", ident, 1e-9))
    rows.append(le(stage, "D7 identity on random delta: rel", d7, 1e-10))
    if f_star_saved is None:
        rows.append(row(stage, "strong-form pooled f from true fields", f_star))
    else:
        rows.append(le(stage, f"|strong-form pooled f - saved f* {f_star_saved:.8f}| (computed {f_star:.8f})", abs(f_star - f_star_saved), 1e-5))
    rows.append(row(stage, "max rel diff f_LS float32 vs float64", f32))
    rows.append(row(stage, "min cancellation ratio |A_k|/sum|terms|", cancel_min))
    rows.append(row(stage, "max |u| on boundary", bmax))
    rows.append(row(stage, "rms u on boundary", math.sqrt(bsq / bcount)))
    return rows

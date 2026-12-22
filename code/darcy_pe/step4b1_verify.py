#!/usr/bin/env python3
"""Step 4B-1 technical verification (items A-L, O(manufactured), P). Items M, N, O(model), Q and the checkpoint parts
of A-C and K are in step4b1_calibrate.py (they need a model). Limits are fixed here; none refers to the source being 1."""
from __future__ import annotations

import csv
import math

import torch

import step4a_verify as ver
import step4b_physics as ph
import weak_form as wf

row, le = ver.row, ver.le


def _rand(shape, gen, device):
    return torch.randn(shape, generator=gen, dtype=torch.float64).to(device)


def _fields(gen, n, device, b=3):
    u = 0.01 * _rand((b, n, n), gen, device)
    a = 3.0 + 9.0 * (_rand((b, n, n), gen, device) > 0).double()
    d = _rand((b, n - 2, n - 2), gen, device) + 0.7
    return u, a, d


def check_4a_reproduction(per_field_csv, split, u, a, device, model="true_pressure", tol=1e-12, stage="B/C"):
    """f_LS of the projected and weak objectives on the first fields vs the Step 4A per_field.csv (s3_all, weak_all)."""
    with open(per_field_csv, newline="", encoding="utf-8") as fh:
        saved = {int(r["index"]): r for r in csv.DictReader(fh) if r["model"] == model and r["split"] == split}
    g = ph.Grid4B(u.shape[-1], device=device)
    rows = []
    for form, key, item in (("projected", "s3_all", "B"), ("weak", "weak_all", "C")):
        t = ph.physics_terms(form, u, a, torch.ones((), dtype=u.dtype, device=u.device), None, g, 0.0)
        fls = wf.ls_source(t["A"], g.B)
        diff = max(abs(float(fls[i]) - float(saved[i][key])) / abs(float(saved[i][key])) for i in range(len(u)))
        rows.append(le(item, f"{form} f_LS reproduces Step 4A {key} ({model}, {split}, first {len(u)} fields): max rel diff", diff, tol))
    return rows


def manufactured(device="cpu"):
    """D. weak: the approved Step 4A V1-V3. projected: the same problems through the projected (S3) operator."""
    rows = []
    for stage, fn in (("D-weak-V1", ver.v1), ("D-weak-V2", ver.v2), ("D-weak-V3", ver.v3)):
        rows += [{**r, "stage": stage} for r in fn(device)]
    pi = math.pi
    u_fn = lambda X, Y: torch.sin(pi * X) * torch.sin(pi * Y)
    cases = {
        "const": (lambda X, Y: torch.ones_like(X), lambda X, Y: 2 * pi ** 2 * u_fn(X, Y)),
        "smooth": (lambda X, Y: 2.0 + X * Y,
                   lambda X, Y: ((2.0 + X * Y) * 2 * pi ** 2 * u_fn(X, Y)
                                 - (Y * pi * torch.cos(pi * X) * torch.sin(pi * Y) + X * pi * torch.sin(pi * X) * torch.cos(pi * Y))))}
    for name, (a_fn, f_fn) in cases.items():
        ref = ver.reference_weighted_source(f_fn, device)
        errs = []
        for n in ver.N_LEVELS:
            X, Y = wf.nodes(n, device=device)
            g = ph.Grid4B(n, device=device)
            t = ph.physics_terms("projected", u_fn(X, Y)[None], a_fn(X, Y)[None],
                                 torch.zeros((), dtype=torch.float64, device=device), None, g, 0.0)
            errs.append(float((t["A"][0] / g.B - ref).abs().max()))
            rows.append(row(f"D-projected-{name}", f"N={n} max_k abs error", errs[-1]))
        for (lo, hi), e0, e1 in zip(zip(ver.N_LEVELS, ver.N_LEVELS[1:]), errs, errs[1:]):
            order = math.log(e0 / e1) / math.log((hi - 1) / (lo - 1))
            rows.append(row(f"D-projected-{name}", f"observed order max_k N={lo}->{hi}", order, f">= {ver.MIN_ORDER}", order >= ver.MIN_ORDER))
    u, a = ver.layered_problem(141, device)
    g = ph.Grid4B(141, device=device)
    t = ph.physics_terms("projected", u[None], a[None], torch.ones((), dtype=torch.float64, device=device), None, g, 0.0)
    rows.append(le("D-projected-discontinuous", "N=141 |f_LS - 1|", abs(float(ph.analytic_source(t["A"], g.B)) - 1), 1e-4))
    return rows


def identities(device="cpu"):
    """E-I, K (operators), L, P."""
    rows, n = [], 141
    gen = torch.Generator().manual_seed(11)
    u, a, d = _fields(gen, n, device)
    g = ph.Grid4B(n, device=device)
    zero = torch.zeros((), dtype=torch.float64, device=device)
    finite = True
    for form in ("projected", "weak"):
        base = ph.physics_terms(form, u, a, zero, None, g, 1e-4)
        f_ls = ph.analytic_source(base["A"], g.B)
        for delta, tag in ((None, "PET"), (d, "with correction")):
            f = f_ls.clone().requires_grad_(True)
            t = ph.physics_terms(form, u, a, f, delta, g, 1e-4)
            (grad,) = torch.autograd.grad(t["res"], f)
            scale = float(2 * (t["A"] * g.B).sum(1).abs().mean() / (g.B ** 2).sum())
            rows.append(le("E" if delta is None else "F", f"{form} {tag}: |dL/df| at f_LS = sum(AB)/sum(B^2), relative", abs(float(grad)) / scale, 1e-10))
            eps = 1e-3 * abs(float(f_ls))
            up = float(ph.physics_terms(form, u, a, f_ls + eps, delta, g, 1e-4)["res"])
            dn = float(ph.physics_terms(form, u, a, f_ls - eps, delta, g, 1e-4)["res"])
            rows.append(row("E", f"{form} {tag}: loss larger on both sides of f_LS", float(up > float(t["res"]) < dn), "== 1", up > float(t["res"]) < dn))
        t = ph.physics_terms(form, u, a, f_ls, d, g, 1e-4)
        per = (t["C"] * g.B).sum(1).abs() / (t["C"] * g.B).abs().sum(1)
        for i, value in enumerate(per):
            rows.append(le("G", f"{form} sum_k B_k C_k = 0, sample {i}: relative", value, 1e-10))
        rows.append(le("F", f"{form} f_LS with A + C equals f_LS with A: relative",
                       abs(float(ph.analytic_source(t["A"] + t["C"], g.B) - f_ls)) / abs(float(f_ls)), 1e-10))
        # I: the identity must also hold for the gradient (it is zero only if the mean is differentiated)
        x = d.clone().requires_grad_(True)
        tx = ph.physics_terms(form, u, a, f_ls, x, g, 1e-4)
        (gx,) = torch.autograd.grad((tx["C"] * g.B).sum(), x, retain_graph=True)
        (g1,) = torch.autograd.grad(tx["C"][:, 0].sum(), x)
        rows.append(le("I", f"{form}: max |d(sum_k B_k C_k)/d(delta)| / max |d C_0/d(delta)|", float(gx.abs().max() / g1.abs().max()), 1e-10))
    # H: constant added to the raw correction
    for form in ph.FORMS:
        t0 = ph.physics_terms(form, u, a, zero + 1.0, d, g, 1e-4)
        t1 = ph.physics_terms(form, u, a, zero + 1.0, d + 2.5, g, 1e-4)
        change = abs(float((t1["res"] + t1["pen"]) - (t0["res"] + t0["pen"]))) / abs(float(t0["res"] + t0["pen"]))
        if form == "weak":
            rows.append(row("H", "weak: relative loss change when a constant is added to the NETWORK OUTPUT (interior nodes only; boundary stays 0)", change))
        else:
            rows.append(le("H", f"{form}: relative loss change when a constant is added to the raw correction", change, 1e-10))
    nodal = torch.zeros_like(u)
    nodal[:, 1:-1, 1:-1] = d
    rows.append(le("H", "weak: max change of delta_c when a constant is added to the whole nodal field (all nodes)",
                   float((wf.center_weak(nodal + 2.5, g.W)[0] - wf.center_weak(nodal, g.W)[0]).abs().max()), 1e-10))
    # K operators / L independence
    for form in ph.FORMS:
        whole = ph.physics_terms(form, u, a, zero + 1.0, d, g, 1e-4)
        parts = [ph.physics_terms(form, u[i:i + 1], a[i:i + 1], zero + 1.0, d[i:i + 1], g, 1e-4) for i in range(len(u))]
        for key in ("res", "pen"):
            mean = sum(float(p[key]) for p in parts) / len(parts)
            rows.append(le("K", f"{form}: {key} batched vs one sample at a time, relative", abs(float(whole[key]) - mean) / abs(mean), 1e-10))
        d2 = d.clone()
        d2[1] += torch.randn_like(d2[1]) * 0.5
        other = ph.physics_terms(form, u, a, zero + 1.0, d2, g, 1e-4)
        rows.append(le("L", f"{form}: changing sample 1 leaves delta_c of samples 0 and 2 unchanged",
                       float((other["delta_c"][[0, 2]] - whole["delta_c"][[0, 2]]).abs().max()), 0.0))
        finite &= all(bool(torch.isfinite(whole[k]).all()) for k in ("res", "pen", "delta_c"))
    rows.append(row("P", "identity-stage values finite", float(finite), "== 1", finite))
    return rows


def gradchecks(device="cpu"):
    """J. torch.autograd.gradcheck (finite differences) on a 13x13 manufactured case, u, f and delta together."""
    rows, n = [], 13
    gen = torch.Generator().manual_seed(5)
    u = _rand((2, n, n), gen, device)
    a = 3.0 + 9.0 * (_rand((2, n, n), gen, device) > 0).double()
    d = _rand((2, n - 2, n - 2), gen, device)
    f = torch.tensor(1.3, dtype=torch.float64, device=device)
    g = ph.Grid4B(n, device=device)
    for form in ph.FORMS:
        def loss(u_, f_, d_):
            t = ph.physics_terms(form, u_, a, f_, d_, g, 1e-4)
            return (t["res"] + t["pen"]) * 1e-4
        ok = torch.autograd.gradcheck(loss, (u.clone().requires_grad_(True), f.clone().requires_grad_(True), d.clone().requires_grad_(True)),
                                      eps=1e-6, atol=1e-6, rtol=1e-4, raise_exception=False)
        rows.append(row("J", f"{form}: gradcheck (u, f, delta)", float(ok), "== 1", bool(ok)))
    return rows


def precision_manufactured(device="cpu"):
    """O. float32 vs float64 objective and gradient on random fields (the model-based comparison is separate)."""
    rows, n = [], 141
    gen = torch.Generator().manual_seed(7)
    u, a, d = _fields(gen, n, device)
    for form in ph.FORMS:
        grads, vals = [], []
        for dtype in (torch.float64, torch.float32):
            x, y = u.to(dtype).requires_grad_(True), d.to(dtype).requires_grad_(True)
            t = ph.physics_terms(form, x, a.to(dtype), torch.ones((), dtype=dtype, device=device), y, ph.Grid4B(n, dtype, device), 1e-4)
            total = t["res"] + t["pen"]
            gx, gy = torch.autograd.grad(total, (x, y))
            grads.append(torch.cat([gx.double().ravel(), gy.double().ravel()]))
            vals.append(float(total))
        rows.append(le("O", f"{form}: loss float32 vs float64, relative", abs(vals[1] - vals[0]) / abs(vals[0]), 1e-3))
        rows.append(le("O", f"{form}: gradient float32 vs float64, ||diff||/||ref||", float((grads[1] - grads[0]).norm() / grads[0].norm()), 1e-3))
    return rows


def run_all(device="cpu"):
    rows = []
    for fn in (manufactured, identities, gradchecks, precision_manufactured):
        rows += fn(device)
    return rows

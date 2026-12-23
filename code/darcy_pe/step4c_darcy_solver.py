#!/usr/bin/env python3
"""Conservative sparse solver for -div(a grad u) = g on the unit square (nodes n x n, harmonic face permeability, the
5-point scheme of the training operator) and the Experiment C data generator. float64. Original data are not modified.

  python step4c_darcy_solver.py verify   --out_dir DIR
  python step4c_darcy_solver.py generate --data_path darcy_clean.npz --out_dir DIR [--limit N] [--refine_check K]
This is a CONTROLLED SAME-DISCRETISATION simulation: the data satisfy the training operator up to solver and float32
rounding. --refine_check solves K fields on a refined grid (piecewise-constant permeability) for comparison only."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step4c_common as c4  # noqa: E402
import step4a_verify as ver  # noqa: E402
import torch  # noqa: E402
import weak_form as wf  # noqa: E402
import step4b_physics as ph  # noqa: E402

SPLITS = ("train", "val", "test")


def assemble(a: np.ndarray):
    """Sparse matrix of L_h on interior nodes, plus the four face coefficients (i+, i-, j+, j-) / h^2."""
    n = a.shape[0]
    m, h = n - 2, 1.0 / (n - 1)
    harm = lambda p, q: 2.0 * p * q / (p + q)  # noqa: E731
    c = a[1:-1, 1:-1]
    faces = [harm(c, a[2:, 1:-1]) / h ** 2, harm(c, a[:-2, 1:-1]) / h ** 2, harm(c, a[1:-1, 2:]) / h ** 2, harm(c, a[1:-1, :-2]) / h ** 2]
    idx = np.arange(m * m).reshape(m, m)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [sum(faces).ravel()]
    none, head, tail = slice(None), slice(None, -1), slice(1, None)
    for face, sl, src, dst in ((faces[0], (head, none), idx[:-1, :], idx[1:, :]), (faces[1], (tail, none), idx[1:, :], idx[:-1, :]),
                               (faces[2], (none, head), idx[:, :-1], idx[:, 1:]), (faces[3], (none, tail), idx[:, 1:], idx[:, :-1])):
        rows.append(src.ravel()); cols.append(dst.ravel()); vals.append(-face[sl].ravel())
    mat = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m * m, m * m))
    return mat, faces


def solve(a: np.ndarray, rhs: list[np.ndarray], boundary: np.ndarray | None = None):
    """rhs: interior [n-2,n-2] arrays. boundary: full [n,n] array whose edge values are Dirichlet data (verification
    only; the data use zero). Returns (list of full [n,n] solutions, largest relative linear residual)."""
    n = a.shape[0]
    mat, faces = assemble(a)
    lu = splu(mat)
    out, worst = [], 0.0
    for g in rhs:
        b = g.astype(np.float64).copy()
        if boundary is not None:
            b[-1, :] += faces[0][-1, :] * boundary[-1, 1:-1]
            b[0, :] += faces[1][0, :] * boundary[0, 1:-1]
            b[:, -1] += faces[2][:, -1] * boundary[1:-1, -1]
            b[:, 0] += faces[3][:, 0] * boundary[1:-1, 0]
        x = lu.solve(b.ravel())
        worst = max(worst, float(np.linalg.norm(mat @ x - b.ravel()) / np.linalg.norm(b)))
        u = np.zeros((n, n)) if boundary is None else boundary.copy()
        u[1:-1, 1:-1] = x.reshape(n - 2, n - 2)
        out.append(u)
    return out, worst


def missing_forcing(n: int = 141):
    """q = (sin 2 pi x sin 2 pi y - its W-weighted mean) / interior RMS, on interior nodes; W_i = sum_k B_k v_k(i)."""
    g = ph.Grid4B(n)
    X, Y = wf.nodes(n)
    raw = (torch.sin(2 * math.pi * X) * torch.sin(2 * math.pi * Y))[1:-1, 1:-1]
    W = g.W[1:-1, 1:-1]
    centred = raw - (W * raw).sum() / W.sum()
    q = centred / centred.square().mean().sqrt()
    return q.numpy(), g


def forcing_report(q: np.ndarray, g) -> dict:
    qt = torch.from_numpy(q)
    Q = wf.coverage_matched_A(qt[None], g.V)[0]
    den = (g.B * g.B).sum()
    proj = float(Q.square().sum() / den)
    W = g.W[1:-1, 1:-1]
    return {"ordinary_mean": float(qt.mean()), "weighted_mean": float((W * qt).sum() / W.sum()), "min": float(qt.min()), "max": float(qt.max()),
            "rms": float(qt.square().mean().sqrt()), "projection_Qk_over_Bk": (Q / g.B).tolist(), "projection_norm_sum_Qk2": float(Q.square().sum().sqrt()),
            "projected_energy_sum_Qk2_over_sum_Bk2": proj, "total_energy_mean_q2": float(qt.square().mean()),
            "ratio_projected_to_total": proj / float(qt.square().mean()),
            "ratio_definition": "(sum_k Q_k^2 / sum_k B_k^2) / mean(q^2); both equal c^2 for a constant c"}


def verify(device="cpu") -> list[dict]:
    """Independent checks of the solver (they do not use the training operator), then agreement with it."""
    rows = []
    pi = math.pi
    cases = {"constant_a": (lambda X, Y: np.ones_like(X), lambda X, Y: 2 * pi ** 2 * np.sin(pi * X) * np.sin(pi * Y)),
             "smooth_a": (lambda X, Y: 2.0 + X * Y,
                          lambda X, Y: (2 + X * Y) * 2 * pi ** 2 * np.sin(pi * X) * np.sin(pi * Y)
                          - (Y * pi * np.cos(pi * X) * np.sin(pi * Y) + X * pi * np.sin(pi * X) * np.cos(pi * Y)))}
    for name, (a_fn, g_fn) in cases.items():
        errs = {}
        for n in (71, 141, 281):
            x = np.arange(n) / (n - 1)
            X, Y = np.meshgrid(x, x, indexing="ij")
            (u,), res = solve(a_fn(X, Y), [g_fn(X, Y)[1:-1, 1:-1]])
            errs[n] = float(np.abs(u - np.sin(pi * X) * np.sin(pi * Y)).max())
            rows.append(ver.row(f"solver-{name}", f"N={n} max error", errs[n]))
            rows.append(ver.le(f"solver-{name}", f"N={n} relative linear residual", res, 1e-10))
        for lo, hi in ((71, 141), (141, 281)):
            order = math.log(errs[lo] / errs[hi]) / math.log((hi - 1) / (lo - 1))
            rows.append(ver.row(f"solver-{name}", f"observed order {lo}->{hi}", order, ">= 1.8", order >= 1.8))
    # discontinuous permeability: exact layered solution (interface on a cell face), Dirichlet data from it
    flux_err = []
    for n in (71, 141, 281):
        ue, ae = (t.numpy() for t in ver.layered_problem(n))
        (u,), _ = solve(ae, [np.ones((n - 2, n - 2))], boundary=ue)
        rows.append(ver.le("solver-discontinuous", f"N={n} max error against the exact solution", np.abs(u - ue).max(), 1e-4))
        h = 1.0 / (n - 1)
        i = (n - 1) // 2
        mid = n // 2
        flux = 2 * ae[i, mid] * ae[i + 1, mid] / (ae[i, mid] + ae[i + 1, mid]) * (u[i + 1, mid] - u[i, mid]) / h
        x0, I = (i + 0.5) * h, lambda x, al, ar: x / al + (1 - x) / ar
        c = (x0 ** 2 / 6.0 + (1 - x0 ** 2) / 24.0) / I(x0, 3.0, 12.0)          # exact a u' = c - x
        flux_err.append(abs(flux - (c - x0)))
        rows.append(ver.le("solver-discontinuous", f"N={n} flux through the interface face against the exact flux a u'(x0)", flux_err[-1], 1e-4))
        mat, _ = assemble(ae)
        rows.append(ver.le("solver-discontinuous", f"N={n} matrix asymmetry (one shared flux per face)", abs(mat - mat.T).max() / abs(mat).max(), 1e-14))
    rows.append(ver.row("solver-discontinuous", "interface flux error order 141->281", math.log(flux_err[1] / flux_err[2]) / math.log(2), ">= 1.8",
                        math.log(flux_err[1] / flux_err[2]) / math.log(2) >= 1.8))
    # superposition, boundary, conservation on a piecewise-constant random permeability
    rng = np.random.default_rng(3)
    a = np.where(rng.standard_normal((141, 141)) > 0, 12.0, 3.0)
    q, g = missing_forcing(141)
    one = np.ones((139, 139))
    (u0, uq, direct), res = solve(a, [one, q, one + 0.25 * q])
    rows.append(ver.le("solver-superposition", "direct solve of 1 + 0.25 q vs u0 + 0.25 uq, relative", np.abs(direct - u0 - 0.25 * uq).max() / np.abs(direct).max(), 1e-10))
    rows.append(ver.le("solver-boundary", "boundary values are exactly zero", max(np.abs(u0[0]).max(), np.abs(u0[-1]).max(), np.abs(u0[:, 0]).max(), np.abs(u0[:, -1]).max()), 0.0))
    mat, faces = assemble(a)
    h = 1.0 / 140
    out_flux = (faces[0][-1, :] * u0[-2, 1:-1]).sum() + (faces[1][0, :] * u0[1, 1:-1]).sum() + (faces[2][:, -1] * u0[1:-1, -2]).sum() + (faces[3][:, 0] * u0[1:-1, 1]).sum()
    rows.append(ver.le("solver-conservation", "boundary outflow equals the total source, relative", abs(out_flux * h ** 2 - one.sum() * h ** 2) / (one.sum() * h ** 2), 1e-10))
    # agreement with the model's physics operator (reported separately from the solver checks), and the sign convention
    ut, at = torch.from_numpy(direct)[None], torch.from_numpy(a)[None]
    r = wf.strong_Lu(ut, at)[0] - 1.0 - 0.25 * torch.from_numpy(q)
    rows.append(ver.le("operator-agreement", "max |L_h u - f - eps q| of a solved field (float64)", r.abs().max(), 1e-7))
    delta_true = -0.25 * torch.from_numpy(q)
    res2 = wf.strong_Lu(ut, at)[0] - 1.0 + delta_true
    rows.append(ver.le("sign", "max |L_h u - f + delta_true| with delta_true = -eps q", res2.abs().max(), 1e-7))
    res3 = wf.strong_Lu(ut, at)[0] - 1.0 - delta_true
    rows.append(ver.row("sign", "the opposite sign does not vanish: max |L_h u - f - delta_true|", float(res3.abs().max()), "> 0.1", bool(res3.abs().max() > 0.1)))
    rep = forcing_report(q, g)
    rows.append(ver.le("forcing", "W-weighted mean of q", abs(rep["weighted_mean"]), 1e-12))
    rows.append(ver.le("forcing", "|RMS(q) - 1|", abs(rep["rms"] - 1), 1e-12))
    rows.append(ver.row("forcing", "projected energy ratio (visible to the test functions)", rep["ratio_projected_to_total"], "> 0.01", rep["ratio_projected_to_total"] > 0.01))
    return rows


def generate(a) -> int:
    out = Path(a.out_dir)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds generated data (manifest.json); not overwritten")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    checks = verify()
    c4.write_csv(out / "solver_verification.csv", checks)
    if any(r["status"] == "FAIL" for r in checks):
        raise SystemExit("solver verification FAILED; no data generated")
    print(f"solver verification: {sum(r['status'] == 'PASS' for r in checks)} PASS", flush=True)
    q, g = missing_forcing(141)
    q = q + a.offset  # OPTIONAL experiment only; 0 in the primary data
    hidden = {"q": q, "W": g.W.numpy()}
    stats, inputs, fields, original = [], {}, {}, {}
    one = np.ones((139, 139))
    with np.load(a.data_path) as z:
        for s in SPLITS:
            arr, target = z[f"{s}_input"], z[f"{s}_target"]
            if a.limit:
                arr, target = arr[:a.limit], target[:a.limit]
            u0, uq = np.zeros((len(arr), 141, 141)), np.zeros((len(arr), 141, 141))
            for i in range(len(arr)):
                (u0[i], uq[i]), res = solve(arr[i, 0].astype(np.float64), [one, q])
                diff = np.linalg.norm(u0[i] - target[i, 0]) / np.linalg.norm(target[i, 0])
                stats.append({"split": s, "index": i, "linear_residual": res, "rel_l2_eps0_vs_original_dataset": float(diff)})
                if res > 1e-9:
                    raise SystemExit(f"solver residual {res} too large ({s} {i})")
                if (i + 1) % 100 == 0:
                    print(f"  {s} {i + 1}/{len(arr)} ({time.time() - t0:.0f}s)", flush=True)
            inputs[s], fields[s] = arr, (u0, uq)
            hidden[f"{s}_u0"], hidden[f"{s}_uq"] = u0, uq
    manifest = {"created": time.strftime("%F %T"), "label": "controlled same-discretisation experiment", "f_true": 1.0,
                "epsilons": list(c4.EPSILONS_C), "source_data_sha256": _sha(a.data_path), "limit": a.limit,
                "offset": a.offset, "forcing": forcing_report(q, g), "files": {}}
    for eps in c4.EPSILONS_C:
        payload = {}
        for s in SPLITS:
            u0, uq = fields[s]
            payload[f"{s}_input"] = inputs[s]                                   # permeability, unchanged and same order
            payload[f"{s}_target"] = (u0 + eps * uq)[:, None].astype(np.float32)  # no q, epsilon or f in the file
        path = c4.data_file(out, eps)
        np.savez(path, **payload)
        manifest["files"][path.name] = _sha(path)
        print(f"wrote {path.name}", flush=True)
    np.savez(out / "evaluation_only_forcing.npz", **hidden)
    manifest["files"]["evaluation_only_forcing.npz"] = _sha(out / "evaluation_only_forcing.npz")
    c4.write_csv(out / "generation_statistics.csv", stats)
    d = [r["rel_l2_eps0_vs_original_dataset"] for r in stats]
    manifest["eps0_vs_original_rel_l2"] = {"mean": float(np.mean(d)), "max": float(np.max(d))}
    manifest["max_linear_residual"] = max(r["linear_residual"] for r in stats)
    if a.refine_check:
        rows = []
        for i in range(a.refine_check):
            coarse = inputs["val"][i, 0].astype(np.float64)
            for factor in (2, 4):
                pick = np.rint(np.arange(140 * factor + 1) / factor).astype(int)
                fine = coarse[np.ix_(pick, pick)]
                (uf,), _ = solve(fine, [np.ones((140 * factor - 1,) * 2)])
                rows.append({"split": "val", "index": i, "refinement": factor,
                             "rel_l2_coarse_vs_refined": float(np.linalg.norm(fields["val"][0][i] - uf[::factor, ::factor]) / np.linalg.norm(uf[::factor, ::factor]))})
        c4.write_csv(out / "refined_grid_check.csv", rows)
    manifest["seconds"] = time.time() - t0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"generation complete ({manifest['seconds']:.0f}s); eps=0 vs original rel L2 mean {manifest['eps0_vs_original_rel_l2']['mean']:.3e}", flush=True)
    return 0


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["verify", "generate"])
    p.add_argument("--out_dir", required=True)
    p.add_argument("--data_path", default="")
    p.add_argument("--limit", type=int, default=0, help="only the first N fields per split (verification subset / smoke)")
    p.add_argument("--refine_check", type=int, default=0)
    p.add_argument("--offset", type=float, default=0.0, help="OPTIONAL experiment: constant added to q (needs approval)")
    a = p.parse_args(argv)
    if a.command == "verify":
        rows = verify()
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        c4.write_csv(Path(a.out_dir) / "solver_verification.csv", rows)
        print(f"{sum(r['status'] == 'PASS' for r in rows)} PASS, {sum(r['status'] == 'FAIL' for r in rows)} FAIL")
        return 1 if any(r["status"] == "FAIL" for r in rows) else 0
    return generate(a)


if __name__ == "__main__":
    raise SystemExit(main())

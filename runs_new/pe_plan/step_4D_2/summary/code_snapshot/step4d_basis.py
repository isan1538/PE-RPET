#!/usr/bin/env python3
"""Fixed correction bases for delta = sum_j c_j psi_j, their identifiability through the 46 projections, and the
analytical least-squares recovery (no training). float64.

  fourier   cos/sin(2 pi (kx x + ky y)), |kx|,|ky| <= 2, half plane (kx>0, or kx=0 and ky>0): 24 functions
  legendre  P_i(2x-1) P_j(2y-1), 1 <= i+j <= 5: 20 functions
  bspline   clamped cubic B-splines, 2 intervals per direction (5 x 5 = 25 products; partition of unity -> 24 after centring)
None depends on the missing term. Note: integer Fourier modes DO contain sin 2 pi x sin 2 pi y (two modes combined).
Every family is centred with W and orthonormalised (mean of psi_i psi_j over interior nodes = identity); exact linear
dependencies are removed by singular value and recorded. The span is unchanged."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step4a_verify as ver  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4d_common as d  # noqa: E402
import step4d_projection as pj  # noqa: E402
import weak_form as wf  # noqa: E402

FOURIER_K, LEGENDRE_DEGREE, SPLINE_INTERVALS = 2, 5, 2


def _nodes(n):
    x = np.arange(1, n - 1) / (n - 1)
    return x


def _bspline_1d(x: np.ndarray, intervals: int, p: int = 3) -> np.ndarray:
    knots = np.r_[[0.0] * p, np.linspace(0, 1, intervals + 1), [1.0] * p]
    N = [((x >= knots[i]) & (x < knots[i + 1])).astype(float) for i in range(len(knots) - 1)]
    for k in range(1, p + 1):
        nxt = []
        for i in range(len(knots) - 1 - k):
            left = (x - knots[i]) / (knots[i + k] - knots[i]) * N[i] if knots[i + k] > knots[i] else 0.0
            right = (knots[i + k + 1] - x) / (knots[i + k + 1] - knots[i + 1]) * N[i + 1] if knots[i + k + 1] > knots[i + 1] else 0.0
            nxt.append(left + right + np.zeros_like(x))
        N = nxt
    return np.stack(N)


def raw_basis(name: str, n: int = 141):
    """(labels, [J, (n-2)^2]) before centring."""
    x = _nodes(n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    labels, fields = [], []
    if name == "fourier":
        for kx in range(0, FOURIER_K + 1):
            for ky in range(-FOURIER_K, FOURIER_K + 1):
                if kx == 0 and ky <= 0:
                    continue
                for fn, f in (("cos", np.cos), ("sin", np.sin)):
                    labels.append(f"{fn}(2pi({kx}x{ky:+d}y))")
                    fields.append(f(2 * math.pi * (kx * X + ky * Y)))
    elif name == "legendre":
        P = lambda k, t: np.polynomial.legendre.legval(t, [0] * k + [1])  # noqa: E731
        for i in range(LEGENDRE_DEGREE + 1):
            for j in range(LEGENDRE_DEGREE + 1 - i):
                if i + j:
                    labels.append(f"P{i}(x)P{j}(y)")
                    fields.append(P(i, 2 * X - 1) * P(j, 2 * Y - 1))
    elif name == "bspline":
        N = _bspline_1d(x, SPLINE_INTERVALS)
        for i in range(len(N)):
            for j in range(len(N)):
                labels.append(f"N{i}(x)N{j}(y)")
                fields.append(np.outer(N[i], N[j]))
    else:
        raise ValueError(f"unknown basis {name!r}")
    return labels, np.stack(fields).reshape(len(fields), -1)


def build(name: str, W: np.ndarray, n: int = 141):
    """(Psi [J_independent, nodes] centred and orthonormal, info)."""
    labels, raw = raw_basis(name, n)
    centred = pj.centre(raw, W)
    U, s, Vt = np.linalg.svd(centred, full_matrices=False)
    r = int((s > s[0] * 1e-10).sum())
    psi = Vt[:r] * math.sqrt(centred.shape[1])
    psi = pj.centre(psi, W)  # remove rounding
    info = {"basis": name, "functions": len(labels), "independent": r, "removed_dependencies": len(labels) - r,
            "raw_condition": float(s[0] / s[r - 1]), "labels": labels}
    return psi, info


def measurement(psi: np.ndarray, n: int = 141):
    P = pj.matrix(wf.test_function_table(), n)
    return P, P @ psi.T  # D [46, J]


def check(name: str, psi, info, P, D, W, q=None) -> tuple[list[dict], dict]:
    B = P.sum(1)
    s = np.linalg.svd(D, compute_uv=False)
    tol = s[0] * max(D.shape) * pj.EPS
    rank = int((s > tol).sum())
    gram = psi @ psi.T / psi.shape[1]
    summary = {**{k: v for k, v in info.items() if k != "labels"}, "rank_D": rank, "null_space_dimension": D.shape[1] - rank,
               "condition_D": float(s[0] / s[rank - 1]), "s_max": float(s[0]), "s_min": float(s[-1]),
               "condition_projection_gram": float((s[0] / s[rank - 1]) ** 2)}
    rows = [ver.row(f"basis-{name}", "functions / independent after centring", f"{info['functions']}/{info['independent']}"),
            ver.row(f"basis-{name}", "D = P Psi has full column rank", rank, f"= {D.shape[1]}", rank == D.shape[1]),
            ver.le(f"basis-{name}", "B^T D = 0 (relative)", np.abs(B @ D).max() / (np.abs(B) @ np.abs(D)).max(), 1e-10),
            ver.le(f"basis-{name}", "weighted mean of every centred function", np.abs(psi @ W / W.sum()).max(), 1e-10),
            ver.le(f"basis-{name}", "basis Gram matrix is the identity", np.abs(gram - np.eye(len(gram))).max(), 1e-9)]
    if q is not None:
        t = -0.5 * q.ravel()
        c = np.linalg.lstsq(psi.T, t, rcond=None)[0]
        summary.update({f"oracle_best_approximation_{k}": v for k, v in pj.metrics(c @ psi, t, W, P).items()})
    return rows, summary


def analytical(a) -> int:
    """c = argmin ||D c - (f B - A)|| with the simulated pressure and the known source, per field and shared."""
    import torch
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(Path(a.data_dir) / "evaluation_only_forcing.npz") as z:
        q = z["q"]
    V = wf.test_functions(141)
    P = pj.matrix(wf.test_function_table())
    B, W = pj.weights(P)
    checks, summaries, coeffs, recov = [], [], [], []
    A_all = {}
    for eps in (0.25, 0.5):
        with np.load(c4.data_file(Path(a.data_dir), eps)) as z:
            for split in ("train", "val", "test"):
                u, perm = z[f"{split}_target"][:, 0].astype(np.float64), z[f"{split}_input"][:, 0].astype(np.float64)
                if a.limit:
                    u, perm = u[:a.limit], perm[:a.limit]
                A_all[eps, split] = np.concatenate([
                    wf.coverage_matched_A(wf.strong_Lu(torch.from_numpy(u[s:s + 32]), torch.from_numpy(perm[s:s + 32])), V).numpy()
                    for s in range(0, len(u), 32)])
    for name in d.STRUCTURED:
        psi, info = d_build = build(name, W)
        _, D = measurement(psi)
        rows, summ = check(name, psi, info, P, D, W, q)
        checks += rows
        summaries.append(summ)
        gram = psi @ psi.T / psi.shape[1]
        c4.write_csv(out / f"gram_basis_{name}.csv", [{f"c{j}": float(v) for j, v in enumerate(row)} for row in gram])
        c4.write_csv(out / f"gram_projection_{name}.csv", [{f"c{j}": float(v) for j, v in enumerate(row)} for row in D.T @ D])
        c4.write_csv(out / f"singular_values_{name}.csv", [{"index": i + 1, "singular_value": float(v)} for i, v in enumerate(np.linalg.svd(D, compute_uv=False))])
        Dp = np.linalg.pinv(D)
        maps = {}
        for (eps, split), A in A_all.items():
            rhs = B - A                                   # f_true = 1
            per = rhs @ Dp.T                              # [fields, J]
            shared = per.mean(0)                          # D is the same for all fields
            true = -eps * q.ravel()
            for label, c in (("shared", shared),):
                field = c @ psi
                recov.append({"basis": name, "epsilon": eps, "split": split, "solution": label, "n_fields": len(A),
                              **pj.metrics(field, true, W, P),
                              "measurement_residual_rel": float(np.linalg.norm(rhs - c @ D.T) / np.linalg.norm(rhs))})
                coeffs += [{"basis": name, "epsilon": eps, "split": split, "j": j, "label": info["labels"][j] if info["removed_dependencies"] == 0 else f"orthonormal_{j}",
                            "coefficient": float(v)} for j, v in enumerate(c)]
            m = [pj.metrics(c @ psi, true, W, P) for c in per]
            recov.append({"basis": name, "epsilon": eps, "split": split, "solution": "per_field_mean_of_metrics", "n_fields": len(A),
                          **{k: None if any(x[k] is None for x in m) else float(np.mean([x[k] for x in m])) for k in m[0]},
                          "measurement_residual_rel": float(np.linalg.norm(rhs - per @ D.T) / np.linalg.norm(rhs))})
            if split == "val":
                maps[f"eps{eps:.2f}"] = (shared @ psi).reshape(139, 139).astype(np.float32)
        np.savez_compressed(out / f"analytical_maps_{name}.npz", **maps)
        del d_build
    c4.write_csv(out / "basis_identifiability.csv", summaries)
    c4.write_csv(out / "analytical_recovery.csv", recov)
    c4.write_csv(out / "analytical_coefficients.csv", coeffs)
    c4.write_csv(out / "basis_verification.csv", checks)
    failed = [r for r in checks if r["status"] == "FAIL"]
    print(f"analytical structured recovery: {len(checks) - len(failed)} PASS, {len(failed)} FAIL")
    for r in recov:
        if r["solution"] == "shared" and r["split"] == "val":
            print(f"  {r['basis']:9s} eps {r['epsilon']}: rel L2 {r['rel_l2']:.4f}  pearson {r['pearson']:.4f}")
    return 1 if failed else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=str(c4.exp_dir("C") / "generated_data"))
    p.add_argument("--out_dir", default=str(d.stage_dir(3) / "analytical"))
    p.add_argument("--limit", type=int, default=0, help="smoke test only")
    return analytical(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

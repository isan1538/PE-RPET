#!/usr/bin/env python3
"""-div(a grad u) + beta u^power = g with u = 0 on the boundary (power 1: sparse direct; power 3: Newton), using the
Step 4C matrix. float64.    python step4d_solver.py verify --out_dir DIR"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step4a_verify as ver  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4c_darcy_solver as s4  # noqa: E402

TOL, MAX_ITER = 1e-10, 25


def solve(a: np.ndarray, g: np.ndarray, beta: float = 0.0, power: int = 1):
    """a [n,n], g interior [n-2,n-2]. Returns (u [n,n], info)."""
    n = a.shape[0]
    mat, _ = s4.assemble(a)
    b = g.astype(np.float64).ravel()
    nb = np.linalg.norm(b)
    if power == 1:
        J = (mat + beta * sp.identity(mat.shape[0], format="csc")).tocsc()
        x = splu(J).solve(b)
        res, it = float(np.linalg.norm(J @ x - b) / nb), 1
    else:
        lu = splu(mat)
        x = lu.solve(b)
        for it in range(1, MAX_ITER + 1):
            F = mat @ x + beta * x ** power - b
            res = float(np.linalg.norm(F) / nb)
            if res < TOL:
                break
            J = (mat + sp.diags(power * beta * x ** (power - 1))).tocsc()
            x = x - splu(J).solve(F)
        res = float(np.linalg.norm(mat @ x + beta * x ** power - b) / nb)
    if not res < 1e-9:
        raise FloatingPointError(f"solver did not converge: relative residual {res}")
    u = np.zeros((n, n))
    u[1:-1, 1:-1] = x.reshape(n - 2, n - 2)
    return u, {"relative_residual": res, "iterations": it}


def verify() -> list[dict]:
    """Manufactured solution u = sin pi x sin pi y, a = 2 + x y, for linear and cubic reaction; grid refinement."""
    pi = math.pi
    rows = []
    for power, beta in ((1, 25.0), (3, 25.0)):
        errs = {}
        for n in (71, 141, 281):
            x = np.arange(n) / (n - 1)
            X, Y = np.meshgrid(x, x, indexing="ij")
            a = 2.0 + X * Y
            ue = np.sin(pi * X) * np.sin(pi * Y)
            g = a * 2 * pi ** 2 * ue - (Y * pi * np.cos(pi * X) * np.sin(pi * Y) + X * pi * np.sin(pi * X) * np.cos(pi * Y)) + beta * ue ** power
            u, info = solve(a, g[1:-1, 1:-1], beta, power)
            errs[n] = float(np.abs(u - ue).max())
            rows.append(ver.row(f"reaction-u^{power}", f"N={n} max error ({info['iterations']} iterations)", errs[n]))
            rows.append(ver.le(f"reaction-u^{power}", f"N={n} relative residual", info["relative_residual"], 1e-9))
            rows.append(ver.le(f"reaction-u^{power}", f"N={n} boundary values", max(np.abs(u[0]).max(), np.abs(u[:, -1]).max()), 0.0))
        for lo, hi in ((71, 141), (141, 281)):
            order = math.log(errs[lo] / errs[hi]) / math.log((hi - 1) / (lo - 1))
            rows.append(ver.row(f"reaction-u^{power}", f"observed order {lo}->{hi}", order, ">= 1.8", order >= 1.8))
    rng = np.random.default_rng(1)
    a = np.where(rng.standard_normal((141, 141)) > 0, 12.0, 3.0)
    one = np.ones((139, 139))
    u0, _ = solve(a, one, 0.0, 1)
    (ref,), _ = s4.solve(a, [one])
    rows.append(ver.le("reaction", "beta = 0 equals the Step 4C solver on a discontinuous permeability", np.abs(u0 - ref).max() / np.abs(ref).max(), 1e-10))
    for power in (1, 3):
        beta = 0.5 / np.abs(u0).max() ** power
        u, info = solve(a, one, beta, power)
        rows.append(ver.le("reaction", f"discontinuous a, u^{power}: relative residual", info["relative_residual"], 1e-9))
        rows.append(ver.row("reaction", f"u^{power}: a positive reaction lowers the pressure", float((u0 - u).min()), ">= 0", bool((u0 - u).min() >= -1e-14)))
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["verify"])
    p.add_argument("--out_dir", required=True)
    a = p.parse_args(argv)
    rows = verify()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    c4.write_csv(Path(a.out_dir) / "reaction_solver_verification.csv", rows)
    print(f"reaction solver: {sum(r['status'] == 'PASS' for r in rows)} PASS, {sum(r['status'] == 'FAIL' for r in rows)} FAIL")
    return 1 if any(r["status"] == "FAIL" for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())

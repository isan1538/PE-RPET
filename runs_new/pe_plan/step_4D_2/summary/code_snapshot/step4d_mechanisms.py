#!/usr/bin/env python3
"""Step 4D-6 missing mechanisms, their amplitude table, data generation and identifiability report.
Sign convention: the model assumes -div(a grad u) - f + delta = 0, so delta_true = f - L_h[a] u_true (f = 1).

  C1  original sinusoidal forcing (Step 4C-C data, reused)
  C2  higher-frequency forcing: sin 4 pi x sin 2 pi y + 0.5 sin 6 pi x sin 6 pi y        delta = -eps q  (q centred, RMS 1)
  C3  localised Gaussian source at (0.30, 0.65), sigma 0.10                              delta = -eps q  (q centred, RMS 1)
  C4  wrong permeability: a_true = a exp(eps g), g ~ sin 2 pi x cos pi y (RMS 1)          delta = f - L_h[a] u      (not centred)
  C5  linear reaction  -div(a grad u) + beta u = f     beta = rho / rms(u_train)          delta = beta u            (not centred)
  C6  cubic reaction   -div(a grad u) + beta u^3 = f   beta = rho / rms(u_train^3)        delta = beta u^3          (not centred)

  python step4d_mechanisms.py amplitudes|generate --data_path D --out_dir DIR [--limit N]"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step4b2_train as tr  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4c_darcy_solver as s4  # noqa: E402
import step4d_common as d  # noqa: E402
import step4d_projection as pj  # noqa: E402
import step4d_solver as rs  # noqa: E402
import weak_form as wf  # noqa: E402

# proposed amplitudes (eps for C2-C4, relative strength rho for C5, C6); chosen from scaling only, FOR REVIEW
LEVELS = {"C2": (0.25, 0.5), "C3": (0.25, 0.5), "C4": (0.10, 0.25), "C5": (0.25, 0.5), "C6": (0.25, 0.5)}


def _interior():
    x = np.arange(1, 140) / 140
    return np.meshgrid(x, x, indexing="ij")


def forcing_shape(mech: str, W: np.ndarray) -> np.ndarray:
    X, Y = _interior()
    pi = math.pi
    raw = (np.sin(4 * pi * X) * np.sin(2 * pi * Y) + 0.5 * np.sin(6 * pi * X) * np.sin(6 * pi * Y)) if mech == "C2" \
        else np.exp(-((X - 0.30) ** 2 + (Y - 0.65) ** 2) / (2 * 0.10 ** 2))
    q = pj.centre(raw.ravel(), W)
    return (q / np.sqrt(np.mean(q * q))).reshape(139, 139)


def permeability_field() -> np.ndarray:
    x = np.arange(141) / 140
    X, Y = np.meshgrid(x, x, indexing="ij")
    g = np.sin(2 * math.pi * X) * np.cos(math.pi * Y)
    return g / np.sqrt(np.mean(g * g))


def reference_scales(data_path) -> dict:
    """Training-split references only."""
    with np.load(data_path) as z:
        u = z["train_target"][:, 0].astype(np.float64)
    return {"u_rms": float(np.sqrt(np.mean(u ** 2))), "u3_rms": float(np.sqrt(np.mean(u ** 6))), "u_max": float(u.max())}


def amplitude_table(data_path) -> list[dict]:
    r = reference_scales(data_path)
    rows = []
    for mech, levels in LEVELS.items():
        for eps in levels:
            row = {"mechanism": mech, "level": eps, "u_train_rms": r["u_rms"], "beta": None, "note": ""}
            if mech in ("C2", "C3"):
                row.update(definition="eps * q, q RMS 1", expected_rms_of_delta=eps)
            elif mech == "C4":
                row.update(definition="a_true = a exp(eps g), g RMS 1", expected_rms_of_delta=None,
                           note=f"a_true / a between {math.exp(-eps * np.abs(permeability_field()).max()):.3f} and {math.exp(eps * np.abs(permeability_field()).max()):.3f}")
            else:
                beta = eps / (r["u_rms"] if mech == "C5" else r["u3_rms"])
                row.update(definition="beta u" if mech == "C5" else "beta u^3", beta=beta, expected_rms_of_delta=eps,
                           note="RMS on the training solutions without reaction; the solved field is smaller")
            rows.append(row)
    return rows


def beta_of(mech: str, eps: float, ref: dict) -> float:
    return eps / (ref["u_rms"] if mech == "C5" else ref["u3_rms"])


def solve_case(mech: str, eps: float, a: np.ndarray, q, g, ref):
    """(u_true, delta_true interior, solver residual) for one assumed permeability field a [141,141]."""
    import torch
    one = np.ones((139, 139))
    if mech in ("C2", "C3"):
        u, info = rs.solve(a, one + eps * q)
        return u, -eps * q, info
    if mech == "C4":
        a_true = a * np.exp(eps * g)
        if not (a_true > 0).all():
            raise ValueError("permeability must stay positive")
        u, info = rs.solve(a_true, one)
        Lu = wf.strong_Lu(torch.from_numpy(u)[None], torch.from_numpy(a)[None])[0].numpy()
        return u, 1.0 - Lu, info
    beta, power = beta_of(mech, eps, ref), 1 if mech == "C5" else 3
    u, info = rs.solve(a, one, beta, power)
    return u, beta * u[1:-1, 1:-1] ** power, info


def identifiability(delta: np.ndarray, W: np.ndarray, P: np.ndarray) -> list[dict]:
    """Per field: weighted constant m of delta_true (the part a zero-mean correction cannot represent), the implied
    source f_effective = f_true - m, and the energies of the zero-mean part."""
    x = delta.reshape(len(delta), -1)
    m = x @ W / W.sum()
    z = x - m[:, None]
    V = pj.observable_basis(P)
    obs = (z @ V.T) @ V
    B = P.sum(1)
    f_fit = -(x @ W) / (B @ B)  # LS source shift from the exact projections: f_eff - f_true
    return [{"field": i, "weighted_constant_m": float(m[i]), "expected_f_effective": float(1.0 - m[i]), "ls_source_shift": float(f_fit[i]),
             "rms_delta": float(np.sqrt(np.mean(x[i] ** 2))), "rms_zero_mean_part": float(np.sqrt(np.mean(z[i] ** 2))),
             "incompatible_energy_fraction": float(1.0 - (z[i] @ z[i]) / (x[i] @ x[i])) if x[i] @ x[i] > 0 else None,
             "observable_fraction_of_zero_mean_part": float(obs[i] @ obs[i] / (z[i] @ z[i])) if z[i] @ z[i] > 0 else None}
            for i in range(len(x))]


def generate(a) -> int:
    out = Path(a.out_dir)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds generated data (manifest.json); not overwritten")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    checks = rs.verify()
    c4.write_csv(out / "reaction_solver_verification.csv", checks)
    if any(r["status"] == "FAIL" for r in checks):
        raise SystemExit("solver verification FAILED; no data generated")
    ref = reference_scales(a.data_path)
    c4.write_csv(out / "amplitude_table.csv", amplitude_table(a.data_path))
    P = pj.matrix(wf.test_function_table())
    _, W = pj.weights(P)
    g = permeability_field()
    mechs = a.mech.split(",")
    manifest = {"created": time.strftime("%F %T"), "f_true": 1.0, "limit": a.limit, "source_data_sha256": s4._sha(a.data_path),
                "reference_scales_training_only": ref, "levels": {m: list(LEVELS[m]) for m in mechs}, "files": {}}
    ident, stats = [], []
    with np.load(a.data_path) as z:
        inputs = {s: z[f"{s}_input"][:a.limit or None] for s in s4.SPLITS}
    for mech in mechs:
        q = forcing_shape(mech, W) if mech in ("C2", "C3") else None
        for eps in LEVELS[mech]:
            payload, target = {}, {}
            for split, arr in inputs.items():
                us = np.empty((len(arr), 1, 141, 141), np.float32)
                ds = np.empty((len(arr), 139, 139))
                worst, iters = 0.0, 0
                for i in range(len(arr)):
                    u, delta, info = solve_case(mech, eps, arr[i, 0].astype(np.float64), q, g, ref)
                    us[i, 0], ds[i] = u, delta
                    worst, iters = max(worst, info["relative_residual"]), max(iters, info["iterations"])
                payload[f"{split}_input"], payload[f"{split}_target"] = arr, us
                target[split] = ds.astype(np.float32)
                stats.append({"mechanism": mech, "level": eps, "split": split, "fields": len(arr), "max_relative_residual": worst,
                              "max_iterations": iters, "mean_rms_u": float(np.sqrt(np.mean(us.astype(np.float64) ** 2, axis=(1, 2, 3))).mean()),
                              "mean_rms_delta": float(np.sqrt(np.mean(ds ** 2, axis=(1, 2))).mean())})
                rows = identifiability(ds, W, P)
                ident += [{"mechanism": mech, "level": eps, "split": split, **r} for r in rows]
                print(f"  {mech} {eps} {split}: {len(arr)} fields ({time.time() - t0:.0f}s)", flush=True)
            stem = f"{mech}_eps{eps:.2f}"
            np.savez(out / f"{stem}.npz", **payload)
            np.savez(out / f"{stem}_evaluation_only_target.npz", **target)
            for name in (f"{stem}.npz", f"{stem}_evaluation_only_target.npz"):
                manifest["files"][name] = s4._sha(out / name)
    c4.write_csv(out / "generation_statistics.csv", stats)
    c4.write_csv(out / "identifiability_per_field.csv", ident)
    summary = []
    for key in sorted({(r["mechanism"], r["level"], r["split"]) for r in ident}):
        rows = [r for r in ident if (r["mechanism"], r["level"], r["split"]) == key]
        num = {k: np.array([r[k] for r in rows], float) for k in ("weighted_constant_m", "expected_f_effective", "incompatible_energy_fraction", "observable_fraction_of_zero_mean_part")}
        summary.append({"mechanism": key[0], "level": key[1], "split": key[2], "fields": len(rows),
                        **{f"mean_{k}": float(v.mean()) for k, v in num.items()}, **{f"std_{k}": float(v.std()) for k, v in num.items()},
                        "field_dependent": key[0] in ("C4", "C5", "C6")})
    c4.write_csv(out / "identifiability_summary.csv", summary)
    manifest["seconds"] = time.time() - t0
    tr.atomic_json(out / "manifest.json", manifest)
    print(f"generation complete ({manifest['seconds']:.0f}s)")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["amplitudes", "generate"])
    p.add_argument("--data_path", required=True)
    p.add_argument("--out_dir", default=str(d.stage_dir(6) / "generated_data"))
    p.add_argument("--mech", default="C2,C3,C4,C5,C6")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    if a.command == "amplitudes":
        rows = amplitude_table(a.data_path)
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        c4.write_csv(Path(a.out_dir) / "amplitude_table.csv", rows)
        for r in rows:
            print(f"  {r['mechanism']} level {r['level']}: {r['definition']}  beta {r['beta']}  {r['note']}")
        return 0
    return generate(a)


if __name__ == "__main__":
    raise SystemExit(main())

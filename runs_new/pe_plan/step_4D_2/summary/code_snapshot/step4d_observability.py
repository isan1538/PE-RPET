#!/usr/bin/env python3
"""Step 4D-1: what the projected physics loss can and cannot see. NO TRAINING.

  python step4d_observability.py --data_dir <Step 4C-C generated_data> --out_dir <step_4D_1> [--data_path D --pretrained P]

The learned-correction analysis uses the Step 4C-C checkpoints (all fields) when they are present and --data_path is
given; otherwise the saved correction maps (val 0, test 0-2)."""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step4a_verify as ver  # noqa: E402
import step4b2_train as tr  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4d_common as d  # noqa: E402
import step4d_projection as pj  # noqa: E402
import weak_form as wf  # noqa: E402

EPSILONS = c4.EPSILONS_C


def analyse(q: np.ndarray, out: Path) -> list[dict]:
    """Matrix, spectrum, minimum-norm recovery and projection families. q: hidden forcing [139,139]."""
    q = q.ravel()
    tables = pj.family_tables()
    P = pj.matrix(tables["original"])
    B, W = pj.weights(P)
    M = pj.centred_operator(P, W)
    checks = []
    g = wf.test_functions(141)
    Wg = wf.weak_weight(g, wf.basis_integrals(g))[1:-1, 1:-1].numpy().ravel()
    ratio = W / Wg
    checks.append(ver.le("projection", "W = P^T B is proportional to W_i = sum_k B_k^quad v_k(i)", np.ptp(ratio) / abs(ratio.mean()), 2e-3))
    import torch
    x = np.random.default_rng(0).standard_normal((139, 139))
    ref = wf.coverage_matched_A(torch.from_numpy(x)[None], g)[0].numpy()
    checks.append(ver.le("projection", "P delta equals the training operator h^2 sum v delta", np.abs(P @ x.ravel() - ref).max() / np.abs(ref).max(), 1e-12))
    Q = np.eye(len(B)) - np.outer(B, B) / (B @ B)
    checks.append(ver.le("projection", "M = P H = (I - B B^T/B^T B) P", np.abs(M - Q @ P).max() / np.abs(M).max(), 1e-12))
    checks.append(ver.le("projection", "B^T M = 0 (the constrained correction cannot shift the source)", np.abs(B @ M).max() / (np.abs(B) @ np.abs(M)).max(), 1e-12))

    ranks, sv_rows = [], []
    for name, A in (("P", P), ("M", M)):
        summ = pj.spectrum_summary(A)
        ranks.append({"matrix": name, "family": "original", **summ})
        _, s, _, _, _ = pj.svd(A)
        sv_rows += [{"matrix": name, "family": "original", "index": i + 1, "singular_value": float(v), "relative": float(v / s[0]),
                     "nonzero": int(v > summ["tolerance"])} for i, v in enumerate(s)]
    G, corr = pj.correlations(P)
    c4.write_csv(out / "test_function_correlations.csv", [{"k": k, **{f"c{j}": float(v) for j, v in enumerate(row)}} for k, row in enumerate(G)])
    tr.atomic_json(out / "projection_matrix_info.json", {
        "nodes": "interior 139x139, row-major, axis 0 = x", "h": 1 / 140, "definition": "P_ki = h^2 v_k(i)", "K": len(B), "n": P.shape[1],
        "P_shape": list(P.shape), "M_shape": list(M.shape), "tolerance_rule": "s_max * max(shape) * eps(float64)",
        "correlations": corr, "note": "rank-deficient inverse problem: the full-space condition number is infinite; condition_nonzero is over retained values",
        "test_functions": tables["original"]})

    theory, energy, maps = [], [], {}
    V = pj.observable_basis(P)
    for eps in EPSILONS:
        true = -eps * q
        y = P @ true
        applied = pj.min_norm(P, y)                       # min ||delta_c|| with P delta_c = y (implies W^T delta_c = W^T true = 0)
        raw = pj.min_norm(M, y)                           # min ||delta_raw|| with M delta_raw = y ; applied = H delta_raw
        for variant, field in (("min_norm_of_applied_correction", applied), ("min_norm_of_raw_correction_then_centred", pj.centre(raw, W))):
            theory.append({"epsilon": eps, "variant": variant, **pj.metrics(field, true, W, P)})
        obs, unobs = pj.split(true, V)
        total = float(true @ true)
        energy.append({"epsilon": eps, "family": "original", "true_energy": total,
                       "observable_energy_fraction": float(obs @ obs) / total if total else None,
                       "unobservable_energy_fraction": float(unobs @ unobs) / total if total else None})
        if eps == 0.5:
            maps.update(true=true, min_norm=applied, min_norm_raw_then_centred=pj.centre(raw, W))
        if eps > 0:
            checks.append(ver.le("recovery", f"eps={eps}: applied minimum-norm correction has zero weighted mean", abs(W @ applied / W.sum()), 1e-10))
            checks.append(ver.le("recovery", f"eps={eps}: projected measurements reproduced", np.abs(P @ applied - y).max() / np.abs(y).max(), 1e-10))
            checks.append(ver.le("recovery", f"eps={eps}: centred raw solution reproduces them through M", np.abs(M @ pj.centre(raw, W) - y).max() / np.abs(y).max(), 1e-8))

    families = []
    for name, table in tables.items():
        Pf = pj.matrix(table)
        Bf, Wf = pj.weights(Pf)
        for centring, weight in (("original_W", W), ("matched_family_W", Wf)):
            wh = weight / np.linalg.norm(weight)
            true = pj.centre(-0.5 * q, weight)
            A = Pf - np.outer(Pf @ wh, wh)                # measurements restricted to the zero-weighted-mean subspace
            summ = pj.spectrum_summary(Pf)
            rec = pj.min_norm(A, Pf @ true, summ["s_max"])
            _, _, Vt, _, r = pj.svd(A, summ["s_max"])
            seen = Vt[:r].T @ (Vt[:r] @ true)
            families.append({"family": name, "centring": centring, "epsilon": 0.5, "functions": len(table),
                             "supports_R": str(sorted({t["R"] for t in table if t["R"]})), "rank": summ["rank"], "rank_constrained": r,
                             "effective_rank": summ["effective_rank_participation"], "condition_nonzero": summ["condition_nonzero"],
                             "observable_energy_fraction": float(seen @ seen / (true @ true)), **pj.metrics(rec, true, weight, Pf)})
            if centring == "original_W":
                ranks.append({"matrix": "P", "family": name, **summ})
                _, s, _, _, _ = pj.svd(Pf)
                sv_rows += [{"matrix": "P", "family": name, "index": i + 1, "singular_value": float(v), "relative": float(v / s[0]),
                             "nonzero": int(v > summ["tolerance"])} for i, v in enumerate(s)] if name != "original" else []
                maps[f"family_{name}"] = rec
    c4.write_csv(out / "singular_values.csv", sv_rows)
    c4.write_csv(out / "rank_summary.csv", ranks)
    c4.write_csv(out / "theoretical_recovery.csv", theory)
    c4.write_csv(out / "energy_decomposition.csv", energy)
    c4.write_csv(out / "projection_family_comparison.csv", families)
    np.savez_compressed(out / "minimum_norm_maps.npz", **{k: v.reshape(139, 139).astype(np.float32) for k, v in maps.items()})
    return checks


def learned_fields(run: Path, a, args, forks_device):
    """Applied correction on every val and test field from a Step 4C-C checkpoint (inference only)."""
    import torch
    import darcy_pe as dp
    import pe_plan_step3 as p3
    import step4c_diagnostics  # noqa: F401
    import step4d_train as st
    info = c4.read_json(run / "run.json")
    kind = info["kind"]
    model, margs = st.load_frozen(run, forks_device)
    res = c4.read_json(run / "result.json")
    ds, u_scale = d.datasets(c4.data_file(Path(a.data_dir), info["epsilon"]), a.data_path, margs.resolution, 1000, splits=("val", "test"))
    coords = torch.from_numpy(ds["val"].coords).to(forks_device)
    grid = st.ph.Grid4B(margs.resolution, torch.float64, forks_device)
    out = {}
    with torch.no_grad():
        for split, data in ds.items():
            fields = []
            for s in range(0, len(data), 2):
                items = [data[i] for i in range(s, min(s + 2, len(data)))]
                b = {k: torch.stack([it[k] for it in items]).to(forks_device) for k in ("ctx_feat", "ctx_pos", "a")}
                full = dp.predict_points(model, b, coords, margs.query_chunk_size).float().reshape(-1, 141, 141)
                raw = p3.delta_of3(model, full, b["a"].float(), coords, 141).double()
                fields.append(c4.applied_delta(kind, raw, grid).cpu().numpy())
            out[split] = np.concatenate(fields).reshape(len(data), -1)
    del res
    return out


def learned_analysis(q, a, out: Path) -> list[dict]:
    q = q.ravel()
    P = pj.matrix(wf.test_function_table())
    _, W = pj.weights(P)
    V = pj.observable_basis(P)
    runs = Path(a.runs_root) / "step_4C_C" / "runs"
    rows, checks, example = [], [], {}
    for run in sorted(runs.glob("[EU]_eps*")):
        info = c4.read_json(run / "run.json")
        eps = info["epsilon"]
        true = -eps * q
        ref = pj.min_norm(P, P @ true)
        fields, source = None, ""
        if a.data_path and (run / "final.pt").exists():
            import torch
            fields, source = learned_fields(run, a, None, torch.device(a.device)), "checkpoint inference, all fields"
        elif (run / "correction_maps.npz").exists():
            with np.load(run / "correction_maps.npz") as z:
                fields = {s: np.stack([z[f"{s}{i}_learned_applied"].ravel() for i in ids]).astype(np.float64) for s, ids in d.MAP_SAMPLES.items()}
            source = "saved maps (predetermined fields only)"
        if fields is None:
            continue
        for split, arr in fields.items():
            err = arr - true
            obs = (err @ V.T) @ V
            unobs = err - obs
            closure = np.abs((obs ** 2).sum(1) + (unobs ** 2).sum(1) - (err ** 2).sum(1)) / np.maximum((err ** 2).sum(1), 1e-300)
            checks.append(ver.le("decomposition", f"{run.name} {split}: ||obs||^2 + ||unobs||^2 = ||error||^2", closure.max(), 1e-9))
            per = [pj.metrics(x, true, W, P) for x in arr]
            mean = lambda vals: None if any(v is None for v in vals) else float(np.mean(vals))  # noqa: E731
            rows.append({"run": run.name, "kind": info["kind"], "epsilon": eps, "f_init": info["f_init"], "split": split, "n_fields": len(arr),
                         "source": source, "error_norm": float(np.linalg.norm(err, axis=1).mean()),
                         "observable_error_norm": float(np.linalg.norm(obs, axis=1).mean()),
                         "unobservable_error_norm": float(np.linalg.norm(unobs, axis=1).mean()),
                         "zero_correction_error_norm": float(np.linalg.norm(true)), "min_norm_error_norm": float(np.linalg.norm(ref - true)),
                         "distance_to_min_norm": float(np.linalg.norm(arr - ref, axis=1).mean()),
                         **{f"learned_{k}": mean([m[k] for m in per]) for k in per[0]},
                         **{f"min_norm_{k}": v for k, v in pj.metrics(ref, true, W, P).items()},
                         **{f"zero_{k}": v for k, v in pj.metrics(np.zeros_like(true), true, W, P).items()}})
        if info["f_init"] == 0.936 and eps == 0.5:
            example[info["kind"]] = fields["test" if "test" in fields else "val"][0]
        print(f"  decomposed {run.name} ({source})", flush=True)
    c4.write_csv(out / "learned_correction_decomposition.csv", rows)
    if example:
        np.savez_compressed(out / "learned_example_maps.npz", **{k: v.reshape(139, 139).astype(np.float32) for k, v in example.items()})
    if not rows:
        checks.append(ver.row("decomposition", "Step 4C-C corrections available", 0, "> 0", False))
    return checks


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=str(c4.exp_dir("C") / "generated_data"))
    p.add_argument("--out_dir", default=str(d.stage_dir(1)))
    p.add_argument("--runs_root", default=str(d.ROOT))
    p.add_argument("--data_path", default="", help="original darcy_clean.npz: enables checkpoint inference")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    forcing = Path(a.data_dir) / "evaluation_only_forcing.npz"
    if forcing.exists():
        with np.load(forcing) as z:
            q, origin = z["q"], str(forcing)
    else:  # same closed form as the generator; the generated file is used on the server
        import step4c_darcy_solver as solver
        q, origin = solver.missing_forcing(141)[0], "recomputed with step4c_darcy_solver.missing_forcing"
    checks = analyse(q, out) + learned_analysis(q, a, out)
    failed = [r for r in checks if r["status"] == "FAIL"]
    c4.write_csv(out / "verification.csv", checks)
    (out / "validation.txt").write_text(f"Step 4D-1: {len(checks) - len(failed)} PASS, {len(failed)} FAIL\nforcing: {origin}\n"
                                        + "".join(f"{r['status']}  [{r['stage']}] {r['check']}: {r['value']}\n" for r in checks), encoding="utf-8")
    print(f"Step 4D-1: {len(checks) - len(failed)} PASS, {len(failed)} FAIL ({time.time() - t0:.0f}s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

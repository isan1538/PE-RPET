#!/usr/bin/env python3
"""Tests for Step 4A: unit checks and an end-to-end run with TINY untrained stand-in checkpoints (no real model).
Usage: python test_step4a.py --data_path <darcy_clean.npz> --work <empty dir>"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

import collect_pe_plan_step4a as col
import darcy_pe as dp
import step4a_diagnostic as diag
import step4a_verify as ver
import weak_form as wf

HERE = Path(__file__).resolve().parent
N_OK = [0]


def ok(cond, name):
    if not cond:
        raise AssertionError(name)
    N_OK[0] += 1
    print("PASS", name, flush=True)


def raises(fn, text, name):
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001
        ok(text in str(exc), name)
    else:
        ok(False, name)


def units():
    n = 141
    g = torch.Generator().manual_seed(3)
    V = wf.test_functions(n)
    B = wf.basis_integrals(V)
    # independent numpy quadrature of one product of bilinears against integrate_product
    d = torch.randn((1, n, n), generator=g, dtype=torch.float64)
    v = V[13].numpy()
    z = d[0].numpy()
    h = 1.0 / (n - 1)
    total = 0.0
    m = lambda f: (f[:-1, :-1], f[1:, :-1], f[:-1, 1:], f[1:, 1:])
    weights = {0: 4, 1: 2, 2: 1}  # exact bilinear mass matrix (h^2/36)
    pos = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for i, p in enumerate(pos):
        for j, q in enumerate(pos):
            total += weights[abs(p[0] - q[0]) + abs(p[1] - q[1])] * float((m(z)[i] * m(v)[j]).sum())
    total *= h * h / 36
    ok(abs(total - float(wf.integrate_product(d, V[13:14])[0, 0])) < 1e-14, "Gauss product integral equals the exact mass matrix")
    ok(abs(h * h * float((d[0] * V[13]).sum()) - total) > 1e-9, "a nodal (lumped) sum is a different number")
    W = wf.weak_weight(V, B)
    dc, mean = wf.center_weak(d, W)
    ok(float(wf.centering_identity(dc, d, V, B)[0]) < 1e-12, "D7 identity")
    dn = d - ((d * W).sum() / W.sum())
    ok(float(wf.centering_identity(dn, d, V, B)[0]) > 1e-6, "nodal centering would NOT satisfy the D7 identity")
    x = d.clone().requires_grad_(True)
    wf.center_weak(x, W)[0].sum().backward()
    ok(float(x.grad.sum().abs()) < 1e-6, "gradient passes through the mean")
    two = torch.randn((2, n, n), generator=g, dtype=torch.float64)
    ok(torch.allclose(wf.center_weak(two, W)[0][1], wf.center_weak(two[1:], W)[0][0]), "per-sample centering")
    raises(lambda: wf.center_weak(d, torch.zeros_like(W)), "empty", "empty weight rejected")
    u = torch.randn((1, 141, 141), generator=g, dtype=torch.float64)
    a = torch.full_like(u, 4.0)
    ok(torch.allclose(wf.weak_A(u, a, V), wf.weak_A(2 * u, a, V) / 2), "A linear in u")
    A = wf.weak_A(u, a, V)
    ok(torch.allclose(wf.ls_source(A, B), (A * B).sum(1) / (B * B).sum()), "f_LS formula")
    share = [float((B[[r['family'] == f for r in wf.test_function_table()]] ** 2).sum() / (B * B).sum()) for f in wf.FAMILIES]
    ok(abs(sum(share) - 1) < 1e-12, "family denominator shares sum to 1")


def tiny_tree(work: Path, data_path: str):
    """fake runs_root with tiny untrained models that have the real run.json argument set."""
    real = HERE.parent.parent / "runs_new" / "pe_plan"
    root = work / "runs"
    pre = work / "pre" / "best.pt"
    pre.parent.mkdir(parents=True)
    ds = diag.SparseDarcyDataset(data_path, "val", 141, 1000, 123, 1.0)
    obs_sha = hashlib.sha256(ds.obs_idx.tobytes()).hexdigest()
    u_scale = diag.compute_train_u_scale(data_path, 141)
    for i, (name, rd) in enumerate(diag.MODELS):
        if rd is None:
            continue
        rj = json.loads((real / rd / "run.json").read_text())
        rj["args"].update(d_model=16, heads=2, pet_layers=1, green_modes=4, query_dim=16, inr_width=16, inr_depth=2,
                          hyper_hidden=16, query_chunk_size=4096)
        rj.update(obs_idx_sha256=obs_sha, data_sha256=diag.pc.sha256_file(data_path), u_scale=u_scale)
        if name == "step1A_pet":
            rj["init_checkpoint_sha256"] = "set below"
        d = root / rd
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps(rj))
        args = argparse.Namespace(**rj["args"])
        torch.manual_seed(i)
        model = dp.build_model(args)
        with torch.no_grad():
            if getattr(model, "equation_correction", None) is not None:
                for p in model.equation_correction.parameters():
                    p.add_(0.05 * torch.randn_like(p))  # non-zero delta so D7 is exercised
        torch.save({"model": model.state_dict(), "log_f": torch.tensor(0.0)}, d / "final.pt")
        shutil.copy2(real / rd / "result.json", d / "result.json")
        if name == "step1A_pet":
            torch.save({"model": model.state_dict()}, pre)
            (pre.parent / "result.json").write_text(json.dumps({"validation": {"relative_l2": 0.0132}}))
            shutil.copy2(real / rd / "diagnostics.csv", d / "diagnostics.csv")
            rj["init_checkpoint_sha256"] = diag.pc.sha256_file(pre)
            (d / "run.json").write_text(json.dumps(rj))
    return root, pre


def end_to_end(work: Path, data_path: str):
    root, pre = tiny_tree(work, data_path)
    sha = diag.pc.sha256_file(pre)
    ref = diag.pretrained_reference(root, sha)
    ok(ref["pressure_rel_l2"] == 0.013137728907167912, "pretrained reference = Step 1A epoch-0 val row")
    raises(lambda: diag.pretrained_reference(root, "0" * 64), "no reference", "pretrained reference refuses another checkpoint")
    base = ["--data_path", data_path, "--runs_root", str(root), "--pretrained", str(pre), "--limit", "3", "--batch", "3"]
    parse = diag.make_parser().parse_args
    raises(lambda: diag.run(parse(base + ["--out_dir", str(work / "badsha")])), "refusing to substitute", "wrong pretrained sha refused")
    out = work / "diag"
    base += ["--pretrained_sha", sha]
    ok(diag.run(parse(base + ["--out_dir", str(out)])) == 0, "tiny end-to-end run completes")
    raises(lambda: diag.run(parse(base + ["--out_dir", str(out)])), "non-empty", "overwrite refused")
    rows = list(csv.DictReader((out / "model_summary.csv").open()))
    ok(len({(r["model"], r["split"]) for r in rows}) == 26, "13 sources x 2 splits")
    truth = {r["estimator"]: float(r["f_mean"]) for r in rows if r["model"] == "true_pressure" and r["split"] == "val"}
    ok(abs(truth["strong_all"] - 0.994) < 0.01, "true-pressure strong form on the first fields is near the saved f*")
    cov = list(csv.DictReader((out / "coverage_matched.csv").open()))
    ok(all(abs(float(r["weak_f_mean"])) < 1e6 for r in cov if r["set"] != "interface_free"), "coverage rows finite")
    corr = list(csv.DictReader((out / "correction_weak.csv").open()))
    ok({r["model"] for r in corr} == {m for m, _ in diag.MODELS if "rpet" in m}, "correction rows for the four R-PET models")
    ok(max(float(r["d7_identity_max_rel"]) for r in corr) < 1e-10, "D7 identity on network corrections")
    ok(max(abs(float(r["raw_delta_weighted_mean"])) for r in corr) > 0, "corrections are non-zero in the test")
    A = np.load(out / "A_values" / "step2_pet_f0.936_val.npz")
    fls = (A["A"] * A["B"]).sum(1) / (A["B"] ** 2).sum()
    got = [float(r["weak_all"]) for r in csv.DictReader((out / "per_field.csv").open()) if r["model"] == "step2_pet_f0.936" and r["split"] == "val"]
    ok(np.allclose(fls, got), "per_field weak_all equals sum(A B)/sum(B^2) from saved A")
    ok(col.main(["--diag_dir", str(out), "--archive_dir", str(work / "arc"), "--smoke"]) == 0, "collector passes (smoke)")
    ok(col.main(["--diag_dir", str(out), "--archive_dir", str(work / "arc2")]) == 1, "full collector rejects a --limit run")
    # missing checkpoint: stop before any evaluation
    (root / "step_3/rpet/rpetAEzm_f2.0/seed_0/final.pt").unlink()
    raises(lambda: diag.run(parse(base + ["--out_dir", str(work / "miss")])), "missing checkpoint", "missing checkpoint stops the run")
    ok(not (work / "miss" / "model_summary.csv").exists(), "nothing evaluated when a checkpoint is missing")
    src = diag.Source("x", info={"saved": {"val": {"pressure_rel_l2": 0.1, "mean_Lu_all": 1.0}}, "run_dir": "r", "exclude_jump_cells_in_training": False})
    rep = diag.reproduction_rows(src, "val", {"rel_l2": np.array([0.1]), "pooled_strong_all": 1.01, "pooled_strong_nojump": 1.0})
    ok([r["status"] for r in rep] == ["PASS", "FAIL"], "reproduction gate detects a mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args()
    units()
    end_to_end(Path(a.work), a.data_path)
    print(f"ALL CHECKS PASSED ({N_OK[0]})")

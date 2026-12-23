#!/usr/bin/env python3
"""Step 4C verification before production (no training except, for A, a replay of epoch 1 of the eight seed-0 runs).
Writes verification.csv and status.json; the trainer requires a passed status made with the same code (and, for C,
the same data files)."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import pe_plan_step2 as p2  # noqa: E402
import pe_plan_step3 as p3  # noqa: E402
import step4a_verify as ver  # noqa: E402
import step4b1_calibrate as cal  # noqa: E402
import step4b2_diag as diag  # noqa: E402
import step4b2_physics as ph2  # noqa: E402
import step4b2_train as tr  # noqa: E402
import step4b_physics as ph  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4c_darcy_solver as solver  # noqa: E402
import step4c_diagnostics as d4  # noqa: E402
import step4c_drive as drive  # noqa: E402
import weak_form as wf  # noqa: E402
from data_utils import boundary_indices  # noqa: E402

TOL_REPLAY_LOSS, TOL_REPLAY_F = 2e-2, 2e-4
FROZEN_4B = ("weak_form.py", "step4b_physics.py", "step4b2_physics.py", "step4b2_diag.py", "darcy_pe.py", "pe_plan_step3.py")


def objective_checks(device) -> list[dict]:
    rows, n = [], 141
    gen = torch.Generator().manual_seed(0)
    u = (0.01 * torch.rand((2, n, n), generator=gen)).to(device)
    a = (3.0 + 9.0 * (torch.rand((2, n, n), generator=gen) > 0.5).float()).to(device)
    delta = torch.rand((2, n - 2, n - 2), generator=gen).to(device) + 0.3
    f = torch.tensor(0.9, device=device)
    grid = ph.Grid4B(n, torch.float32, device)
    for kind in ("A", "B", "D", "E"):
        mine = c4.physics_terms(kind, u, a, f, None if kind in "AB" else delta, grid, c4.W_DELTA_REG)
        ref = ph2.physics_terms(c4.KINDS[kind][1], u, a, f, None if kind in "AB" else delta, grid, c4.W_DELTA_REG)
        rows.append(ver.le("objective", f"{kind} equals the Step 4B-2 objective (residual + penalty)",
                           abs(float(mine["res"] - ref["res"])) + abs(float(mine["pen"] - ref["pen"])), 0.0))
    g64 = ph.Grid4B(n, torch.float64, device)
    ud, ad, dd, fd = u.double(), a.double(), delta.double(), f.double()
    e = c4.physics_terms("E", ud, ad, fd, dd, g64, c4.W_DELTA_REG)
    un = c4.physics_terms("U", ud, ad, fd, dd, g64, c4.W_DELTA_REG)
    scale = (e["C"].abs() * g64.B.abs()).sum(1) + (un["C"].abs() * g64.B.abs()).sum(1)
    rows.append(ver.le("objective", "E: sum_k B_k C_k = 0 for every sample (relative)", ((e["C"] * g64.B).sum(1).abs() / scale).max(), 1e-10))
    rows.append(ver.row("objective", "U: sum_k B_k C_k is NOT constrained", float(((un["C"] * g64.B).sum(1).abs() / scale).min()), "> 1e-3",
                        bool(((un["C"] * g64.B).sum(1).abs() / scale).min() > 1e-3)))
    A = wf.coverage_matched_A(wf.strong_Lu(ud, ad), g64.V)
    C = wf.coverage_matched_A(dd, g64.V)
    manual = (((A - fd * g64.B + C) ** 2).sum(1) / (g64.B ** 2).sum()).mean()
    rows.append(ver.le("objective", "U equals the written formula", abs(float(un["res"] - manual)) / float(manual), 1e-12))
    z = c4.physics_terms("U", ud, ad, fd, torch.zeros_like(dd), g64, c4.W_DELTA_REG)
    b = c4.physics_terms("B", ud, ad, fd, None, g64, c4.W_DELTA_REG)
    rows.append(ver.le("objective", "U with delta = 0 equals B", abs(float(z["res"] - b["res"])) / float(b["res"]), 1e-12))
    return rows


def matched_checks(a, args, ds, device, exp) -> list[dict]:
    """Same shared backbone, same correction initialisation, same random streams; seeds change them."""
    rows, forks = [], [device] if device.type == "cuda" else []
    ck = torch.load(a.pretrained, map_location="cpu", weights_only=False)
    kinds = {"A": c4.KINDS_A, "B": c4.KINDS_B, "C": c4.KINDS_C}[exp]
    seeds = c4.SEEDS_A if exp == "A" else (0, 1)
    coords = torch.from_numpy(ds["val"].coords).to(device)
    batch = c4.train_batch(ds["train"], [0, 1], device)
    info = {}
    for seed in seeds:
        for kind in kinds:
            k_args = argparse.Namespace(**{**vars(args), "method": c4.KINDS[kind][0], "seed": seed})
            dp.seed_everything(seed)
            model = cal.build(k_args, ck, device)
            model.train()
            dp.predict_points(model, batch, coords[:64], 1024)
            pick = torch.randperm(64, device=device).tolist()
            model.eval()
            with torch.no_grad():
                pred = dp.predict_points(model, batch, coords, k_args.query_chunk_size).float()
            info[seed, kind] = (p2.backbone_hash(model), p2.correction_fingerprint(model), pick, pred)
    for seed in seeds:
        base = info[seed, kinds[0]]
        rows.append(ver.row("matched", f"seed {seed}: identical backbone, initial prediction and dropout/pick stream for {kinds}", "",
                            None, all(info[seed, k][0] == base[0] and info[seed, k][2] == base[2] and torch.equal(info[seed, k][3], base[3]) for k in kinds)))
        rp = [k for k in kinds if c4.KINDS[k][0] == "rpet"]
        if rp:
            rows.append(ver.row("matched", f"seed {seed}: identical correction initialisation for {rp}", "", None,
                                all(info[seed, k][1] == info[seed, rp[0]][1] for k in rp)))
    k = [x for x in kinds if c4.KINDS[x][0] == "rpet"]
    rows.append(ver.row("seeds", "changing the seed keeps the pretrained backbone", "", None, info[0, kinds[0]][0] == info[1, kinds[0]][0]))
    rows.append(ver.row("seeds", "changing the seed changes the dropout/pick stream", "", None, info[0, kinds[0]][2] != info[1, kinds[0]][2]))
    if k:
        rows.append(ver.row("seeds", "changing the seed changes the correction initialisation", "", None, info[0, k[0]][1] != info[1, k[0]][1]))
    orders = {s: tr.epoch_orders(len(ds["train"]), argparse.Namespace(batch_size=args.batch_size, seed=s, num_workers=0), 1) for s in (0, 1)}
    rows.append(ver.row("seeds", "changing the seed changes the batch order", "", None, orders[0] != orders[1]))
    rows.append(ver.row("splits", "training indices lie inside the training split only", max(max(b) for b in orders[0][0]), f"< {len(ds['train'])}",
                        max(max(b) for b in orders[0][0]) < len(ds["train"])))
    rows.append(ver.row("leakage", "the training batch holds only sensor values, sensor positions and permeability", str(sorted(batch)), None,
                        set(batch) == set(c4.TRAIN_KEYS) and batch["ctx_feat"].shape[1:] == (args.n_obs, 2)))
    return rows


def gradient_checks(a, args, ds, u_scale, device, exp) -> list[dict]:
    rows, forks = [], [device] if device.type == "cuda" else []
    ck = torch.load(a.pretrained, map_location="cpu", weights_only=False)
    coords = torch.from_numpy(ds["train"].coords).to(device)
    obs = torch.from_numpy(ds["train"].obs_idx).to(device)
    sparse = torch.cat([obs, boundary_indices(args.resolution, device)])
    grid = ph.Grid4B(args.resolution, torch.float32, device)
    for kind in {"A": c4.KINDS_A, "B": c4.KINDS_B, "C": c4.KINDS_C}[exp]:
        k_args = argparse.Namespace(**{**vars(args), "method": c4.KINDS[kind][0], "seed": 0, "w_pde": c4.KINDS[kind][3]})
        dp.seed_everything(0)
        model = cal.build(k_args, ck, device)
        fparam = dp.FParam(c4.F_INITS[exp][0]).to(device)
        got = d4.group_gradients(k_args, model, kind, fparam, [[[0, 1], [2, 3]]], ds["train"], coords, sparse, u_scale, grid, True, forks)[0]
        ok = all(v is None or isinstance(v, str) or np.isfinite(v) for v in got.values())
        rows.append(ver.row("finite", f"{kind}: all losses and gradient norms finite (R_raw)", got["R_raw"], None, ok))
    return rows


def scaling_checks(a, args, device) -> list[dict]:
    """Experiment B: the scaled data are the original data times c; the physics operators scale with it."""
    rows = []
    base, u1 = c4.datasets(a.data_path, a.data_path, args, 1.0)
    grid = ph.Grid4B(args.resolution, torch.float64, device)
    keep = diag.family_keep(grid, device)
    val = base["val"]
    u = torch.from_numpy(val.u_phys[:8]).double().to(device)
    perm = torch.from_numpy(val.a[:8]).double().to(device)
    ref = diag.source_estimates(u, perm, grid, keep)
    item1 = val[0]
    for c in c4.F_TRUE_B:
        ds, us = c4.datasets(a.data_path, a.data_path, args, c)
        item = ds["val"][0]
        rows.append(ver.row("scaling", f"c={c}: normalisation scale is the original one", us, None, us == u1))
        rows.append(ver.le("scaling", f"c={c}: sensor values equal c times the original", (item["ctx_feat"][:, 0] - c * item1["ctx_feat"][:, 0]).abs().max() / (c * item1["ctx_feat"][:, 0].abs().max()), 1e-6))
        rows.append(ver.row("scaling", f"c={c}: permeability and sensor positions unchanged", "", None,
                            torch.equal(item["ctx_feat"][:, 1], item1["ctx_feat"][:, 1]) and torch.equal(item["ctx_pos"], item1["ctx_pos"])))
        uc = torch.from_numpy(ds["val"].u_phys[:8]).double().to(device)
        rows.append(ver.le("scaling", f"c={c}: stored boundary values equal c times the original (not forced to zero)",
                           (uc[:, 0] - c * u[:, 0]).abs().max() / (c * u[:, 0].abs().max().clamp_min(1e-30)), 1e-6))
        est = diag.source_estimates(uc, perm, grid, keep)
        for m in ("strong_full", "projected_all", "weak_all"):
            rows.append(ver.le("scaling", f"c={c}: {m} estimate from true pressure scales by c (relative)", ((est[m] - c * ref[m]) / (c * ref[m])).abs().max(), 1e-4))
    rows.append(ver.row("scaling", "note: rescaled data, not independent simulations; discretisation error and boundary values scale too", "", None, None))
    return rows


def data_checks(a, args, device) -> tuple[list[dict], dict]:
    """Experiment C: generated files match their manifest, satisfy the modified equation, keep order and permeability."""
    rows, hashes = [], {}
    folder = Path(a.data_dir)
    man = c4.read_json(folder / "manifest.json")
    for name, sha in man["files"].items():
        got = pc.sha256_file(folder / name)
        hashes[name] = got
        rows.append(ver.row("data", f"{name} matches the manifest", got[:16], None, got == sha))
    rows.append(ver.row("data", "complete data set (no field limit)", man["limit"], "0", man["limit"] == 0 or a.tiny))
    rows.append(ver.row("data", "generated from the normalisation dataset", "", None, man["source_data_sha256"] == pc.sha256_file(a.data_path)))
    with np.load(folder / "evaluation_only_forcing.npz") as z:
        q = torch.from_numpy(z["q"]).double().to(device)
    grid = ph.Grid4B(141, torch.float64, device)
    rep = solver.forcing_report(q.cpu().numpy(), ph.Grid4B(141))
    rows.append(ver.le("forcing", f"W-weighted mean of q equals the declared offset {man['offset']}", abs(rep["weighted_mean"] - man["offset"]), 1e-12))
    Bk = grid.B
    ls = float((wf.coverage_matched_A(q[None], grid.V)[0] * Bk).sum() / (Bk * Bk).sum())  # part of q that looks like a constant
    rows.append(ver.row("forcing", "projected energy ratio (q is visible to the 46 test functions)", rep["ratio_projected_to_total"], "> 0.01",
                        rep["ratio_projected_to_total"] > 0.01))
    keep = diag.family_keep(grid, device)
    with np.load(a.data_path) as orig:
        for eps in c4.EPSILONS_C:
            with np.load(c4.data_file(folder, eps)) as z:
                rows.append(ver.row("leakage", f"eps={eps}: the data file holds only inputs and pressures", str(sorted(z.files))[:80], None,
                                    set(z.files) == {f"{s}_{k}" for s in ("train", "val", "test") for k in ("input", "target")}))
                for s in ("train", "val", "test"):
                    n_keep = len(z[f"{s}_input"])
                    rows.append(ver.row("data", f"eps={eps} {s}: same permeability fields in the same order", n_keep, None,
                                        np.array_equal(z[f"{s}_input"], orig[f"{s}_input"][:n_keep])
                                        and (a.tiny or n_keep == len(orig[f"{s}_input"]))))
                    u = torch.from_numpy(z[f"{s}_target"][:8, 0]).double().to(device)
                    perm = torch.from_numpy(z[f"{s}_input"][:8, 0]).double().to(device)
                    r = wf.strong_Lu(u, perm) - 1.0 - eps * q
                    rows.append(ver.le("modified-PDE", f"eps={eps} {s}: RMS of L_h u - 1 - eps q (float32 storage)", r.square().mean().sqrt(), 5e-3))
                    est = diag.source_estimates(u, perm, grid, keep)
                    rows.append(ver.le("modified-PDE", f"eps={eps} {s}: projected source of the true pressure equals 1 + eps * (constant part of q)", (est["projected_all"] - 1 - eps * ls).abs().max(), 2e-3))
    with np.load(a.data_path) as orig:
        perm = orig["val_input"][0, 0].astype(np.float64)
    (um,), _ = solver.solve(perm, [1.0 + 0.25 * q.cpu().numpy()])
    r = wf.strong_Lu(torch.from_numpy(um)[None].to(device), torch.from_numpy(perm)[None].to(device))[0] - 1.0
    rows.append(ver.le("sign", "solved field: max |L_h u - f + delta| with delta = -eps q", (r - 0.25 * q).abs().max(), 1e-7))
    return rows, hashes


def replay_checks(a, out: Path) -> tuple[list[dict], dict]:
    """A: run epoch 1 of the eight seed-0 configurations with the Step 4C trainer and compare with Step 4B-2."""
    rows, result = [], {}
    for kind in c4.KINDS_A:
        for f_init in c4.F_INITS["A"]:
            tag = c4.spec("A", kind, f_init, 0)["tag"]
            saved = drive.ref_dir(Path(a.runs_root), kind, f_init) / "updates.csv"
            if not saved.exists():
                rows.append(ver.row("replay", f"{tag}: Step 4B-2 updates.csv present", "", None, False))
                continue
            work = out / "replay" / tag
            shutil.rmtree(work, ignore_errors=True)  # only this verification's own scratch folder
            cmd = [sys.executable, str(HERE / "step4c_train.py"), "--exp", "A", "--kind", kind, "--f_init", str(f_init), "--data_path", a.data_path,
                   "--pretrained", a.pretrained, "--output_dir", str(work), "--runs_root", a.runs_root, "--device", a.device, "--replay_epochs", "1"]
            print(f"replaying epoch 1 of {tag}", flush=True)
            subprocess.run(cmd, check=True)
            new, old = c4.read_csv(work / "updates.csv"), c4.read_csv(saved)
            old = old[:len(new)]
            dl = max(abs(float(x[k]) - float(y[k])) / max(abs(float(y[k])), 1e-12) for x, y in zip(new, old)
                     for k in ("loss_data_normalized", "loss_residual", "loss_total"))
            df = max(abs(float(x["f_after"]) - float(y["f_after"])) for x, y in zip(new, old))
            ok = len(new) > 0 and dl <= TOL_REPLAY_LOSS and df <= TOL_REPLAY_F
            result[tag] = {"ok": ok, "updates": len(new), "max_relative_loss_difference": dl, "max_f_difference": df}
            rows.append(ver.le("replay", f"{tag}: largest relative loss difference over {len(new)} updates", dl, TOL_REPLAY_LOSS))
            rows.append(ver.le("replay", f"{tag}: largest difference of f after an update", df, TOL_REPLAY_F))
    return rows, result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", choices=["A", "B", "C"], required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--data_dir", default=str(c4.exp_dir("C") / "generated_data"))
    p.add_argument("--pretrained", required=True)
    p.add_argument("--out_dir", default="")
    p.add_argument("--runs_root", default=str(c4.ROOT))
    p.add_argument("--device", default="cuda")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--no_replay", action="store_true", help="smoke test only")
    a = p.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else c4.exp_dir(a.exp) / "verify"
    out.mkdir(parents=True, exist_ok=True)
    if (a.tiny or a.no_replay) and out.resolve() == (c4.exp_dir(a.exp) / "verify").resolve():
        raise SystemExit("smoke verification must not write into the production folder")
    device = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    args, step_run = cal.load_args(Path(a.runs_root), "pet", argparse.Namespace(tiny=a.tiny, num_workers=0))
    ds, u_scale = c4.datasets(a.data_path, a.data_path, args)
    rows = objective_checks(device)
    ref = Path(a.runs_root) / "step_4B2" / "verify" / "status.json"
    if ref.exists():
        old, now = c4.read_json(ref)["script_sha256"], c4.code_hashes()
        for f in FROZEN_4B:
            if f in old:
                rows.append(ver.row("preserved", f"{f} unchanged since the Step 4B-2 verification", "", None, old[f] == now[f]))
    else:
        rows.append(ver.row("preserved", "Step 4B-2 verification record present", "", None, False))
    rows += matched_checks(a, args, ds, device, a.exp)
    rows += gradient_checks(a, args, ds, u_scale, device, a.exp)
    data_hashes, replay = {}, {}
    if a.exp == "B":
        rows += scaling_checks(a, args, device)
    if a.exp == "C":
        extra, data_hashes = data_checks(a, args, device)
        rows += extra
    if a.exp == "A" and not a.no_replay:
        extra, replay = replay_checks(a, out)
        rows += extra
    failed = [r for r in rows if r["status"] == "FAIL"]
    # a failed replay only prevents REUSE of a seed-0 run (refs), it does not block training
    blocking = [r for r in failed if r["stage"] != "replay"]
    c4.write_csv(out / "verification.csv", rows)
    tr.atomic_json(out / "status.json", {"state": "failed" if blocking else "passed", "exp": a.exp, "tiny": a.tiny, "script_sha256": c4.code_hashes(),
                                         "data_sha256": data_hashes, "replay": replay, "failed": len(failed), "passed": sum(r["status"] == "PASS" for r in rows),
                                         "seconds": time.time() - t0, "at": time.strftime("%F %T"), "environment": pc.env_info(device)})
    for r in failed:
        print(f"FAIL [{r['stage']}] {r['check']}: {r['value']} {r['limit']}")
    print(f"verification 4C-{a.exp}: {sum(r['status'] == 'PASS' for r in rows)} PASS, {len(failed)} FAIL -> {'FAILED' if blocking else 'PASSED'}")
    return 1 if blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())

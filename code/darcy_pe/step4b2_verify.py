#!/usr/bin/env python3
"""Step 4B-2 verification before production: operator checks of Step 4B-1 (unchanged), the D10 checks, and a repeat of
the initial-gradient calibration with the 4B-2 code on the same 16 batches. No training; no weight changes."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import default_collate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import step4a_verify as ver  # noqa: E402
import step4b1_calibrate as cal  # noqa: E402
import step4b1_verify as v1b  # noqa: E402
import step4b2_diag as diag  # noqa: E402
import step4b2_physics as ph2  # noqa: E402
import step4b_physics as ph  # noqa: E402
import weak_form as wf  # noqa: E402
from data_utils import SparseDarcyDataset, boundary_indices, compute_train_u_scale  # noqa: E402

FILES = ("step4b2_train.py", "step4b2_physics.py", "step4b2_diag.py", "step4b2_verify.py", "step4b1_calibrate.py",
         "step4b1_verify.py", "step4b_physics.py", "step4a_verify.py", "weak_form.py", "darcy_pe.py", "pe_plan_step2.py",
         "pe_plan_step3.py", "pe_plan_common.py")
TOL_RECHECK = 1e-4  # relative; the 4B-1 float32/float64 difference was at most 2.9e-6


def code_hashes() -> dict:
    return pc.script_hashes([HERE / f for f in FILES])


def d10_operator_checks(device) -> list[dict]:
    rows, n = [], 141
    gen = torch.Generator().manual_seed(21)
    u, a, _ = v1b._fields(gen, n, device)
    d = v1b._rand((3, n, n), gen, device) + 0.7  # all nodes, boundary included
    g = ph.Grid4B(n, device=device)
    f = torch.tensor(1.0, dtype=torch.float64, device=device)
    t0 = ph2.physics_terms("weak", u, a, f, d, g, 1e-4)
    t1 = ph2.physics_terms("weak", u, a, f, d + 2.5, g, 1e-4)
    rows.append(ver.le("D10-1", "constant added to the raw correction on all nodes: max change of delta_c",
                       float((t1["delta_c_full"] - t0["delta_c_full"]).abs().max()), 1e-10))
    rows.append(ver.le("D10-1", "constant added to the raw correction: relative change of the physics objective",
                       abs(float(t1["res"] + t1["pen"] - t0["res"] - t0["pen"])) / float(t0["res"] + t0["pen"]), 1e-10))
    per = (t0["C"] * g.B).sum(1).abs() / (t0["C"] * g.B).abs().sum(1)
    for i, value in enumerate(per):
        rows.append(ver.le("D10-2", f"sum_k B_k C_k = 0, sample {i}: relative", value, 1e-10))
    x = d.clone().requires_grad_(True)
    tx = ph2.physics_terms("weak", u, a, f, x, g, 1e-4)
    (g_sum,) = torch.autograd.grad((tx["C"] * g.B).sum(), x, retain_graph=True)
    (g_one,) = torch.autograd.grad(tx["C"][:, 0].sum(), x)
    rows.append(ver.le("D10-3", "gradient passes through the mean: max |d(sum B C)/d delta| / max |d C_0/d delta|",
                       float(g_sum.abs().max() / g_one.abs().max()), 1e-10))
    rows.append(ver.row("D10-3", "boundary-node correction receives gradient", float(g_one[:, 0, :].abs().sum() + g_one[:, :, 0].abs().sum() > 0), "== 1",
                        bool(g_one[:, 0, :].abs().sum() + g_one[:, :, 0].abs().sum() > 0)))
    small = 13
    gs = ph.Grid4B(small, device=device)
    us, as_, _ = v1b._fields(gen, small, device, b=2)
    ds_ = v1b._rand((2, small, small), gen, device)

    def loss(u_, f_, d_):
        t = ph2.physics_terms("weak", u_, as_, f_, d_, gs, 1e-4)
        return (t["res"] + t["pen"]) * 1e-4
    ok = torch.autograd.gradcheck(loss, (us.clone().requires_grad_(True), f.clone().requires_grad_(True), ds_.clone().requires_grad_(True)),
                                  eps=1e-6, atol=1e-6, rtol=1e-4, raise_exception=False)
    rows.append(ver.row("D10-3", "gradcheck of the D10 weak objective (u, f, delta)", float(ok), "== 1", bool(ok)))
    return rows


def run(a) -> int:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    status = lambda state, **kw: (out / "status.json").write_text(  # noqa: E731
        json.dumps({"state": state, "at": time.strftime("%F %T"), "script_sha256": code_hashes(), "tiny": a.tiny, **kw}, indent=1), encoding="utf-8")
    status("running")
    t0 = time.time()
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    forks = [device] if device.type == "cuda" else []
    runs_root = Path(a.runs_root)
    sha = pc.sha256_file(a.pretrained)
    if sha != a.pretrained_sha:
        raise SystemExit(f"pretrained checkpoint sha256 {sha} != {a.pretrained_sha}; refusing to substitute")
    ck = torch.load(a.pretrained, map_location="cpu", weights_only=False)
    args, models, rjson = {}, {}, {}
    for arch in cal.ARCHS:
        args[arch], rjson[arch] = cal.load_args(runs_root, arch, a)
        models[arch] = cal.build(args[arch], ck, device).eval()
    n = args["pet"].resolution
    u_scale = compute_train_u_scale(a.data_path, n)
    ds = {s: SparseDarcyDataset(a.data_path, s, n, args["pet"].n_obs, args["pet"].sensor_seed, u_scale) for s in ("train", "val")}
    coords = torch.from_numpy(ds["train"].coords).to(device)
    sparse_idx = torch.cat([torch.from_numpy(ds["train"].obs_idx).to(device), boundary_indices(n, device)])
    grid = ph.Grid4B(n, torch.float32, device)
    before = {arch: cal.state_hash(m) for arch, m in models.items()}

    rows = v1b.run_all(device) + d10_operator_checks(device)
    cal.write_csv(out / "verification.csv", rows)
    print(f"operator + D10 checks: {sum(r['status'] == 'PASS' for r in rows)} PASS, {sum(r['status'] == 'FAIL' for r in rows)} FAIL ({time.time() - t0:.0f}s)", flush=True)
    cal.fail_if(rows, "operator verification")

    # D10-1 and D10-4 with the real correction network
    batch = pc.to_device(default_collate([ds["val"][0], ds["val"][1]]), device)
    with torch.no_grad():
        preds = {arch: dp.predict_points(m, batch, coords, args[arch].query_chunk_size).float() for arch, m in models.items()}
        full = preds["rpet"].reshape(2, n, n)
        a32 = batch["a"].float()
        raw = ph2.delta_all_nodes(models["rpet"], full, a32, coords, n)
        rows.append(ver.le("D10-4", "raw correction on ALL nodes at initialisation: max abs", float(raw.abs().max()), 0.0))
        again = dp.predict_points(models["rpet"], batch, coords, args["rpet"].query_chunk_size).float()
        rows.append(ver.row("D10-4", "R-PET predictions unchanged after evaluating the correction on the boundary", float(torch.equal(again, preds["rpet"])), "== 1", bool(torch.equal(again, preds["rpet"]))))
        rows.append(ver.row("D10-4", "initial PET and R-PET predictions bitwise equal", float(torch.equal(preds["pet"], preds["rpet"])), "== 1", bool(torch.equal(preds["pet"], preds["rpet"]))))
        if not a.tiny:
            want = rjson["pet"]["init_equivalence_with_plain_pet"]["prediction_sha256"]
            got = hashlib.sha256(preds["pet"].cpu().numpy().tobytes()).hexdigest()
            rows.append(ver.row("D10-4", "initial predictions equal the Step 2 record (hash)", float(got == want), "== 1", got == want))
        net = copy.deepcopy(models["rpet"])
        for layer in net.equation_correction.net:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.add_(0.05)  # non-zero correction, on a copy
        c0 = wf.center_weak(ph2.delta_all_nodes(net, full, a32, coords, n).double(), ph.Grid4B(n, device=device).W)[0]
        net.equation_correction.net[-1].bias.add_(1.5)
        c1 = wf.center_weak(ph2.delta_all_nodes(net, full, a32, coords, n).double(), ph.Grid4B(n, device=device).W)[0]
        rows.append(ver.le("D10-1", "real correction network, +1.5 on the output bias: max change of delta_c / max |delta_c|",
                           float((c1 - c0).abs().max() / c0.abs().max()), 1e-4))

    # D10-5: repeat the initial calibration with the 4B-2 code
    saved = {}
    with (runs_root / "step_4B1" / "calibration" / "calibration_per_batch.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            saved[(r["mode"], int(r["batch"]), r["config"], float(r["f_init"]))] = r
    batches = json.loads((runs_root / "step_4B1" / "calibration" / "calibration_config.json").read_text(encoding="utf-8"))["batch_ids"]
    if a.n_batches:
        batches = batches[:a.n_batches]
    check_rows, worst = [], {}
    for cfg, (arch, form) in ph2.CONFIG.items():
        ar = argparse.Namespace(**{**vars(args[arch]), "w_pde": ph2.W_PDE[cfg]})
        for f_init in ph2.F_INITS:
            fp = dp.FParam(f_init).to(device)
            for mode_train in (False, True):
                got = diag.group_gradients(ar, models[arch], fp, batches, ds["train"], coords, sparse_idx, u_scale, grid, form, mode_train, forks)
                for r in got:
                    old = saved[(r["mode"], r["batch"], cfg, f_init)]
                    rec = {"config": cfg, "f_init": f_init, "mode": r["mode"], "batch": r["batch"], "w_pde": ar.w_pde,
                           "R_raw": r["R_raw"], "R_weighted": r["R_weighted"], "cosine": r["cosine_obs_physics"],
                           "gnorm_equation_physics_weighted": r["gnorm_equation_physics_weighted"]}
                    for key, old_key in (("gnorm_obs", "gnorm_obs"), ("gnorm_physics", "gnorm_physics"), ("R_raw", "R_raw")):
                        ref = float(old[old_key])
                        rec[f"{key}_4B1"] = ref
                        rec[f"{key}_rel_diff"] = abs(r[key] - ref) / ref
                        worst[cfg] = max(worst.get(cfg, 0.0), rec[f"{key}_rel_diff"])
                    check_rows.append(rec)
        print(f"  calibration repeated for {cfg}: largest relative difference {worst[cfg]:.2e} ({time.time() - t0:.0f}s)", flush=True)
    cal.write_csv(out / "calibration_recheck.csv", check_rows)
    for cfg, value in worst.items():
        if a.tiny:
            rows.append(ver.row("D10-5", f"{cfg}: stand-in model, comparison with 4B-1 not applicable", value))
        else:
            rows.append(ver.le("D10-5", f"{cfg}: initial gradient norms and R_raw vs 4B-1, largest relative difference", value, TOL_RECHECK))
    unchanged = all(cal.state_hash(models[arch]) == before[arch] for arch in models)
    rows.append(ver.row("Q", "no weight changed during verification", float(unchanged), "== 1", unchanged))
    cal.write_csv(out / "verification.csv", rows)
    bad = [r for r in rows if r["status"] == "FAIL"]
    status("failed" if bad else "passed", failed=len(bad), environment=pc.env_info(device))
    cal.fail_if(rows, "Step 4B-2 verification")
    print(f"VERIFICATION PASSED: {sum(r['status'] == 'PASS' for r in rows)} checks ({time.time() - t0:.0f}s)", flush=True)
    return 0


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_path", required=True)
    p.add_argument("--pretrained", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--runs_root", default=str(HERE.parent.parent / "runs_new" / "pe_plan"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--pretrained_sha", default=cal.PRETRAINED_SHA)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--tiny", action="store_true", help="SMOKE TEST ONLY")
    p.add_argument("--n_batches", type=int, default=0, help="SMOKE TEST ONLY: fewer calibration batches")
    return p


if __name__ == "__main__":
    raise SystemExit(run(make_parser().parse_args()))

#!/usr/bin/env python3
"""Step 4D checks before production, per stage. No training except, for stages 3-6, a replay of epoch 1 of the Step 4C-C
constrained R-PET run (which also permits reuse of the Step 4C-C controls). Writes verification.csv and status.json."""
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
import pe_plan_common as pc  # noqa: E402
import step4a_verify as ver  # noqa: E402
import step4b2_train as tr  # noqa: E402
import step4b_physics as ph  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4d_basis as bs  # noqa: E402
import step4d_common as d  # noqa: E402
import step4d_projection as pj  # noqa: E402
import weak_form as wf  # noqa: E402

TOL_REPLAY_LOSS, TOL_REPLAY_F = 2e-2, 2e-4


def common_checks(a, device) -> list[dict]:
    rows = []
    ref = Path(a.runs_root) / "step_4C_C" / "verify" / "status.json"
    if ref.exists():
        old, now = c4.read_json(ref)["script_sha256"], c4.code_hashes()
        changed = [k for k in old if old[k] != now.get(k)]
        rows.append(ver.row("preserved", "all Step 4C code files are unchanged since the 4C-C verification", str(changed), None, not changed))
    else:
        rows.append(ver.row("preserved", "Step 4C-C verification record present", "", None, False))
    grid = ph.Grid4B(141, torch.float64, device)
    delta = torch.rand((3, 139, 139), dtype=torch.float64, generator=torch.Generator().manual_seed(0)).to(device).requires_grad_(True)
    dc = c4.applied_delta("E", delta, grid)
    C = wf.coverage_matched_A(dc, grid.V)
    rows.append(ver.le("centring", "sum_k B_k C_k = 0 for every sample (relative)", ((C * grid.B).sum(1).abs() / (C.abs() * grid.B.abs()).sum(1)).max(), 1e-10))
    single = c4.applied_delta("E", delta[1:2], grid)
    rows.append(ver.le("centring", "each sample is centred on its own", (single[0] - dc[1]).abs().max(), 1e-12))
    g = torch.autograd.grad(dc.square().sum(), delta)[0]
    W = grid.W[1:-1, 1:-1]
    want = 2 * (dc - (dc.sum(dim=(1, 2)) / W.sum())[:, None, None] * W)
    rows.append(ver.le("centring", "gradient passes through the weighted mean (matches the analytic form)", (g - want).abs().max() / want.abs().max(), 1e-10))
    return rows


def data_checks(a) -> tuple[list[dict], dict]:
    rows, hashes = [], {}
    folder = Path(a.gen_c)
    man = c4.read_json(folder / "manifest.json")
    for name, sha in man["files"].items():
        got = pc.sha256_file(folder / name)
        hashes[name] = got
        rows.append(ver.row("data", f"Step 4C-C {name} matches its manifest", got[:16], None, got == sha))
    rows.append(ver.row("data", "complete data set", man["limit"], "0", man["limit"] == 0 or a.tiny))
    rows.append(ver.row("data", "generated from the normalisation dataset", "", None, man["source_data_sha256"] == pc.sha256_file(a.data_path)))
    sha = pc.sha256_file(a.pretrained)
    rows.append(ver.row("checkpoint", "pretrained checkpoint sha256", sha[:16], None, a.tiny or sha == "e1ff15d83fb4387d66ff34d04bc50b1101ea2f199f893b0979679b1a884518ae"))
    return rows, hashes


def sensor_checks() -> list[dict]:
    from data_utils import fixed_sensor_indices
    rows = [ver.row("sensors", "1000 sensors are exactly the original set", "", None, np.array_equal(d.sensors(1000), fixed_sensor_indices(141, 1000, 123)))]
    for small, big in zip(d.N_OBS[::-1][:-1], d.N_OBS[::-1][1:]):
        rows.append(ver.row("sensors", f"{small} sensors are a subset of {big}", "", None, bool(np.isin(d.sensors(small), d.sensors(big)).all())))
    for n in d.N_OBS:
        idx = d.sensors(n)
        rows.append(ver.row("sensors", f"n={n}: unique interior nodes", len(np.unique(idx)), str(n),
                            len(np.unique(idx)) == n and ((idx // 141 > 0) & (idx // 141 < 140) & (idx % 141 > 0) & (idx % 141 < 140)).all()))
    return rows


def basis_checks() -> list[dict]:
    P = pj.matrix(wf.test_function_table())
    _, W = pj.weights(P)
    rows = []
    for name in d.STRUCTURED:
        psi, info = bs.build(name, W)
        _, D = bs.measurement(psi)
        rows += bs.check(name, psi, info, P, D, W)[0]
    return rows


def replay(a, out: Path) -> tuple[list[dict], dict]:
    """Epoch 1 of Step 4C-C E eps 0.5 f0 0.936 with the Step 4D trainer."""
    ref = Path(a.runs_root) / "step_4C_C" / "runs" / "E_eps0.50_f0.936_seed0" / "updates.csv"
    if not ref.exists():
        return [ver.row("replay", "Step 4C-C reference updates.csv present", "", None, False)], {}
    work = out / "replay"
    shutil.rmtree(work, ignore_errors=True)  # only this verification's own scratch folder
    cmd = [sys.executable, str(HERE / "step4d_train.py"), "--stage", "3", "--model", "neural", "--f_init", "0.936", "--epsilon", "0.5",
           "--data_path", a.data_path, "--gen_c", a.gen_c, "--pretrained", a.pretrained, "--output_dir", str(work), "--runs_root", a.runs_root,
           "--device", a.device, "--replay_epochs", "1"]
    print("replaying epoch 1 of the Step 4C-C constrained R-PET run", flush=True)
    subprocess.run(cmd, check=True)
    new, old = c4.read_csv(work / "updates.csv"), c4.read_csv(ref)
    old = old[:len(new)]
    dl = max(abs(float(x[k]) - float(y[k])) / max(abs(float(y[k])), 1e-12) for x, y in zip(new, old) for k in ("loss_data_normalized", "loss_residual", "loss_total"))
    df = max(abs(float(x["f_after"]) - float(y["f_after"])) for x, y in zip(new, old))
    ok = len(new) > 0 and dl <= TOL_REPLAY_LOSS and df <= TOL_REPLAY_F
    return ([ver.le("replay", f"largest relative loss difference over {len(new)} updates", dl, TOL_REPLAY_LOSS),
             ver.le("replay", "largest difference of f", df, TOL_REPLAY_F)], {"ok": ok, "max_relative_loss_difference": dl, "max_f_difference": df})


def stage2_checks(a, device) -> list[dict]:
    rows = []
    for eps in c4.EPSILONS_C:
        with np.load(c4.data_file(Path(a.gen_c), eps)) as z, np.load(Path(a.gen_c) / "evaluation_only_forcing.npz") as f:
            u = torch.from_numpy(z["val_target"][:8, 0]).double().to(device)
            perm = torch.from_numpy(z["val_input"][:8, 0]).double().to(device)
            q = torch.from_numpy(f["q"]).double().to(device)
        r = wf.strong_Lu(u, perm) - 1.0 - eps * q
        rows.append(ver.le("operator", f"eps={eps}: RMS of L_h u - 1 - eps q on stored (float32) fields", r.square().mean().sqrt(), 5e-3))
        fine = Path(a.runs_root) / "step_4C_C" / "runs" / f"B_eps{eps:.2f}_f0.936_seed0" / "final.pt"
        if not a.tiny:
            rows.append(ver.row("checkpoint", f"D2-D: fine-tuned PET checkpoint for eps={eps}", str(fine.name), None, fine.exists()
                                and pc.sha256_file(fine) == c4.read_json(fine.parent / "result.json")["final_pt_sha256"]))
    return rows


def stage6_checks(a) -> tuple[list[dict], dict]:
    import step4d_solver as rs
    rows, hashes = rs.verify(), {}
    folder = Path(a.gen_6)
    if (folder / "manifest.json").exists():
        man = c4.read_json(folder / "manifest.json")
        for name, sha in man["files"].items():
            got = pc.sha256_file(folder / name)
            hashes[name] = got
            rows.append(ver.row("data", f"{name} matches the manifest", got[:16], None, got == sha))
        rows.append(ver.row("data", "complete data set", man["limit"], "0", man["limit"] == 0 or a.tiny))
    elif not a.tiny:
        rows.append(ver.row("data", "Step 4D-6 data generated", "", None, False))
    return rows, hashes


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--gen_c", default=str(c4.exp_dir("C") / "generated_data"))
    p.add_argument("--gen_6", default=str(d.stage_dir(6) / "generated_data"))
    p.add_argument("--pretrained", required=True)
    p.add_argument("--runs_root", default=str(d.ROOT))
    p.add_argument("--out_dir", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--no_replay", action="store_true", help="smoke test only")
    a = p.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else d.stage_dir(a.stage) / "verify"
    out.mkdir(parents=True, exist_ok=True)
    if (a.tiny or a.no_replay) and out.resolve() == (d.stage_dir(a.stage) / "verify").resolve():
        raise SystemExit("smoke verification must not write into the production folder")
    device = torch.device(a.device)
    t0 = time.time()
    rows = common_checks(a, device)
    extra, hashes = data_checks(a)
    rows += extra
    replayed = {}
    if a.stage == 2:
        rows += stage2_checks(a, device)
    if a.stage >= 3:
        rows += basis_checks()
        if not a.no_replay:
            extra, replayed = replay(a, out)
            rows += extra
    if a.stage == 5:
        rows += sensor_checks()
    if a.stage == 6:
        extra, more = stage6_checks(a)
        rows += extra
        hashes.update(more)
    failed = [r for r in rows if r["status"] == "FAIL"]
    blocking = [r for r in failed if r["stage"] != "replay"]  # a failed replay only prevents reuse of 4C-C controls
    c4.write_csv(out / "verification.csv", rows)
    tr.atomic_json(out / "status.json", {"state": "failed" if blocking else "passed", "stage": a.stage, "tiny": a.tiny, "script_sha256": d.code_hashes(),
                                         "data_sha256": hashes, "replay": replayed, "failed": len(failed), "passed": sum(r["status"] == "PASS" for r in rows),
                                         "seconds": time.time() - t0, "at": time.strftime("%F %T"), "environment": pc.env_info(device)})
    for r in failed:
        print(f"FAIL [{r['stage']}] {r['check']}: {r['value']} {r['limit']}")
    print(f"verification 4D-{a.stage}: {sum(r['status'] == 'PASS' for r in rows)} PASS, {len(failed)} FAIL -> {'FAILED' if blocking else 'PASSED'}")
    return 1 if blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""CPU smoke test of Step 4D: every stage with a TINY untrained stand-in model, 2 epochs, 8 fields. Tests code paths and
bookkeeping, not results, and is NOT a GPU verification.
Usage: python test_step4d.py --data_path <darcy_clean.npz> --work <empty dir>"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import torch

import collect_step4d as col
import pe_plan_step3 as p3
import step4b1_calibrate as cal
import step4c_common as c4
import step4c_darcy_solver as solver4c
import step4c_train as st4c
import step4d_basis as bs
import step4d_common as d
import step4d_drive as drive
import step4d_mechanisms as me
import step4d_observability as obs
import step4d_oracle as orc
import step4d_projection as pj
import step4d_train as st
import step4d_verify as ver
import weak_form as wf

N = [0]


def ok(cond, name):
    if not cond:
        raise AssertionError(name)
    N[0] += 1
    print("PASS", name, flush=True)


def same(a: Path, b: Path, keys) -> bool:
    x, y = c4.read_csv(a), c4.read_csv(b)
    return len(x) == len(y) and all(float(p[k]) == float(q[k]) for p, q in zip(x, y) for k in keys)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args()
    work = Path(a.work)
    root = work / "root"
    for rel in (cal.RUN_JSON["pet"], cal.RUN_JSON["rpet"], "step_4B1/calibration/calibration_config.json"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(d.ROOT / rel, root / rel)
    args, _ = cal.load_args(root, "pet", argparse.Namespace(tiny=True, num_workers=0))
    torch.manual_seed(0)
    pre = work / "best.pt"
    torch.save({"model": cal.dp.build_model(args).state_dict()}, pre)
    sha = cal.pc.sha256_file(pre)
    gen, gen6 = work / "gen_c", work / "gen_6"
    ok(solver4c.main(["generate", "--data_path", a.data_path, "--out_dir", str(gen), "--limit", "8"]) == 0, "small Step 4C-C style data set")

    # ---- 4D-1 ------------------------------------------------------------------------------------
    ok(obs.main(["--data_dir", str(gen), "--out_dir", str(work / "s1"), "--runs_root", str(d.ROOT), "--device", "cpu"]) == 0,
       "4D-1 analysis: all internal checks pass")
    fam = c4.read_csv(work / "s1" / "projection_family_comparison.csv")
    ok(len(fam) == 16 and next(r for r in fam if r["family"] == "G" and r["centring"] == "matched_family_W")["rank_constrained"] == "0",
       "8 families x 2 centrings; G alone has no information once matched centring removes it")
    ok(col.main(["--stage", "1", "--dir", str(work / "s1"), "--collected", str(work / "collected")]) == 0, "4D-1 collection and plots")

    # ---- bases, mechanisms -------------------------------------------------------------------------
    P = pj.matrix(wf.test_function_table())
    _, W = pj.weights(P)
    for name, want in (("fourier", 24), ("legendre", 20), ("bspline", 24)):
        psi, info = bs.build(name, W)
        _, D = bs.measurement(psi)
        rows, _ = bs.check(name, psi, info, P, D, W)
        ok(info["independent"] == want and all(r["status"] != "FAIL" for r in rows), f"{name}: {want} independent functions, full rank, checks pass")
    ok(bs.main(["--data_dir", str(gen), "--out_dir", str(work / "s3_analytical"), "--limit", "4"]) == 0, "analytical structured recovery")
    ok(me.main(["generate", "--data_path", a.data_path, "--out_dir", str(gen6), "--mech", "C2,C3,C4,C5,C6", "--limit", "8"]) == 0,
       "mechanisms C2-C6 generated (8 fields per split)")
    ident = c4.read_csv(gen6 / "identifiability_summary.csv")
    ok(all(abs(float(r["mean_weighted_constant_m"])) < 1e-6 for r in ident if r["mechanism"] in ("C2", "C3"))
       and all(abs(float(r["mean_weighted_constant_m"])) > 1e-3 for r in ident if r["mechanism"] in ("C5", "C6")),
       "additive forcings have zero weighted mean, reactions do not")
    for mech, eps in (("C4", 0.25), ("C5", 0.5)):
        with np.load(gen6 / f"{mech}_eps{eps:.2f}.npz") as z, np.load(gen6 / f"{mech}_eps{eps:.2f}_evaluation_only_target.npz") as t:
            u, perm = torch.from_numpy(z["val_target"][:2, 0]).double(), torch.from_numpy(z["val_input"][:2, 0]).double()
            r = wf.strong_Lu(u, perm) - 1.0 + torch.from_numpy(t["val"][:2]).double()
            ok(float(r.square().mean().sqrt()) < 5e-3 and set(z.files) == {f"{s}_{k}" for s in ("train", "val", "test") for k in ("input", "target")},
               f"{mech}: L_h u - f + delta_true = 0 and the data file holds no hidden term")

    # ---- trainer equals the Step 4C trainer --------------------------------------------------------
    smoke = ["--tiny", "--smoke_epochs", "2", "--smoke_train", "8", "--smoke_eval", "3", "--pretrained_sha", sha]
    common = ["--data_path", a.data_path, "--pretrained", str(pre), "--runs_root", str(root), "--device", "cpu", "--num_workers", "0"]
    for kind, model in (("E", "neural"), ("B", "pet")):
        r4c = work / "root" / "step_4C_C" / "runs" / f"{kind}_eps0.50_f0.936_seed0"
        st4c.main(["--exp", "C", "--kind", kind, "--f_init", "0.936", "--epsilon", "0.5", "--data_dir", str(gen), "--output_dir", str(r4c), *common, *smoke])
        mine = work / f"equal_{model}"
        st.main(["--stage", "3", "--model", model, "--f_init", "0.936", "--epsilon", "0.5", "--gen_c", str(gen), "--output_dir", str(mine), *common, *smoke])
        ok(same(mine / "updates.csv", r4c / "updates.csv", ("loss_total", "loss_residual", "f_after", "grad_norm_preclip")),
           f"Step 4D trainer reproduces the Step 4C {kind} run bit for bit")
    for eps in (0.0, 0.1, 0.25):
        st4c.main(["--exp", "C", "--kind", "B", "--f_init", "0.936", "--epsilon", str(eps), "--data_dir", str(gen),
                   "--output_dir", str(work / "root" / "step_4C_C" / "runs" / f"B_eps{eps:.2f}_f0.936_seed0"), *common, *smoke])

    # resume and skip
    base = ["--stage", "3", "--model", "bspline", "--f_init", "2.0", "--epsilon", "0.25", "--gen_c", str(gen), *common, *smoke]
    st.main([*base, "--output_dir", str(work / "full")])
    try:
        st.main([*base, "--output_dir", str(work / "cut"), "--stop_after_epoch", "1"])
    except KeyboardInterrupt:
        pass
    ok((work / "cut" / "resume.pt").exists() and not (work / "cut" / "result.json").exists(), "interrupted run leaves a resume state only")
    st.main([*base, "--output_dir", str(work / "cut")])
    ok(same(work / "cut" / "updates.csv", work / "full" / "updates.csv", ("loss_total", "f_after")), "resumed run equals the uninterrupted one")
    ok(st.main([*base, "--output_dir", str(work / "full")]) == 0, "a verified complete run is skipped")

    probe = torch.rand((2, 141, 141), generator=torch.Generator().manual_seed(1))
    perm = torch.where(probe > 0.5, 12.0, 3.0)
    margs, _ = st.model_args(root, "neural", True, 0)
    net_model = cal.build(margs, torch.load(pre, map_location="cpu", weights_only=False), torch.device("cpu"))
    with torch.no_grad():
        net_model.equation_correction.net[-1].weight.fill_(0.01)
        xy = torch.from_numpy(d.datasets(gen / "darcy_sim_eps0.00.npz", a.data_path, 141, 1000, splits=("val",))[0]["val"].coords)
        mine = orc.correction(net_model.equation_correction.net, probe, perm, xy.reshape(141, 141, 2)[1:-1, 1:-1])
        theirs = p3.delta_of3(net_model, probe, perm, xy, 141)
    ok(torch.equal(mine, theirs) and float(theirs.abs().max()) > 0, "4D-2 evaluates the correction network exactly like the joint trainer")

    # ---- drivers, stages 2-6 -----------------------------------------------------------------------
    def driver(stage, only, **env):
        os.environ.update(env)
        return drive.main(["run", "--stage", str(stage), "--dir", str(work / f"s{stage}"), "--data_path", a.data_path, "--gen_c", str(gen),
                           "--gen_6", str(gen6), "--pretrained", str(pre), "--device", "cpu", "--tiny", "--runs_root", str(root),
                           "--pretrained_sha", sha, "--only", only, "--",
                           "--tiny", "--smoke_epochs", "2", "--smoke_train", "8", "--smoke_eval", "3"] + ([] if stage == 2 else ["--num_workers", "0"]))

    for s in orc.matrix():
        if s["epsilon"] == 0.5:
            ok(driver(2, s["tag"]) == 0, f"4D-2 {s['tag']}")
    ok(c4.read_json(work / "s2" / "runs" / "D2-D_eps0.50_seed0" / "result.json")["frozen_network_sha256_before"] is not None, "D2-D used a frozen checkpoint")
    for model in ("fourier", "legendre", "bspline"):
        ok(driver(3, d.spec(model, 0.936, 0.5)["tag"]) == 0, f"4D-3 {model}")
    ok(driver(3, d.spec("fourier", 0.936, 0.5, cond=True)["tag"], COND="1") == 0, "4D-3 optional conditional coefficients")
    os.environ.pop("COND")
    ok(driver(4, d.spec("fourier", 0.936, 0.5, w_pde=3.5e-3)["tag"], BASIS="fourier", STUDY="pde") == 0, "4D-4 weight run")
    for model in ("pet", "neural", "fourier"):
        ok(driver(5, d.spec(model, 0.936, 0.5, n_obs=100)["tag"], BASIS="fourier", W_PDE="3.5e-4", W_REG="1e-4") == 0, f"4D-5 {model} with 100 sensors")
    for mech, eps in (("C4", 0.25), ("C6", 0.5)):
        ok(driver(6, d.spec("neural", 0.936, eps, mech=mech)["tag"], MECH=mech) == 0, f"4D-6 {mech} neural")
    for i in (0, 1):
        ok(drive.partition(f"{i}/2") == (i, 2), f"partition {i}/2")
    try:
        drive.partition("2/2")
        ok(False, "bad partition")
    except SystemExit:
        ok(True, "partition 2/2 is refused")
    saved = {k: os.environ.pop(k) for k in ("BASIS", "W_PDE", "W_REG", "STUDY", "MECH") if k in os.environ}
    try:
        d.matrix(5, {})
        ok(False, "guard")
    except SystemExit:
        ok(True, "later stages refuse to run without explicit BASIS / weights")
    os.environ.update(saved)

    # verification, baseline, calibration
    for stage in (2, 3, 5, 6):
        rc = ver.main(["--stage", str(stage), "--data_path", a.data_path, "--gen_c", str(gen), "--gen_6", str(gen6), "--pretrained", str(pre),
                       "--runs_root", str(d.ROOT), "--device", "cpu", "--tiny", "--no_replay", "--out_dir", str(work / f"s{stage}" / "verify")])
        ok(rc == 0, f"verification 4D-{stage} passes")
    ok(drive.main(["baseline", "--stage", "5", "--dir", str(work / "s5"), "--data_path", a.data_path, "--gen_c", str(gen), "--pretrained", str(pre),
                   "--device", "cpu", "--tiny", "--runs_root", str(root), "--smoke_eval", "2"]) == 0, "4D-5 frozen baseline at all sensor counts")
    ok(len(c4.read_csv(work / "s5" / "baseline" / "frozen_summary.csv")) == 10, "5 sensor counts x val/test")
    os.environ.update(BASIS="fourier", STUDY="pde")
    import step4d_weights as we
    specs = [d.spec("fourier", 0.936, 0.5, w_pde=w) for w in (3.5e-5, 1e-2)]
    nsp = argparse.Namespace(stage=4, dir=str(work / "s4"), data_path=a.data_path, gen_c=str(gen), gen_6=str(gen6), pretrained=str(pre), runs_root=str(root),
                             device="cpu", val_only=True, tiny=True, pretrained_sha=sha, extra=["--tiny", "--num_workers", "0", "--smoke_train", "8", "--smoke_eval", "3"])
    ok(we.calibrate(specs, work / "s4", lambda s, out: drive.command(s, nsp, out)) == 0, "4D-4 gradient calibration without training")
    ok(not any((work / "s4" / "calibration").rglob("updates.csv")), "calibration performs no optimizer update")

    # collectors (partial matrices)
    os.environ.update(BASIS="fourier", STUDY="pde", W_PDE="3.5e-4", W_REG="1e-4", MECH="C4,C6")
    for stage in (2, 3, 4, 5, 6):
        col.main(["--stage", str(stage), "--dir", str(work / f"s{stage}"), "--collected", str(work / "collected"), "--partial", "--tiny"])
        summ = work / f"s{stage}" / ("summary_pde" if stage == 4 else "summary")
        text = (summ / "validation.txt").read_text(encoding="utf-8")
        fails = [line for line in text.splitlines() if line.startswith("FAIL") and "verification" not in line]
        ok((summ / "individual_runs.csv").exists() and not fails, f"4D-{stage} collector: tables written, no failed check {fails[:2]}")
    ok(len(list((work / "collected").glob("*.tar.gz"))) >= 6, "six archives written")
    print(f"ALL PASSED: {N[0]} checks")

#!/usr/bin/env python3
"""CPU smoke test of Step 4B-1 with a TINY untrained stand-in model (not a GPU verification).
Usage: python test_step4b1.py --data_path <darcy_clean.npz> --work <empty dir>"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import collect_pe_plan_step4b1 as col
import step4b1_calibrate as cal

N = [0]


def ok(cond, name):
    if not cond:
        raise AssertionError(name)
    N[0] += 1
    print("PASS", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    runs = cal.HERE.parent.parent / "runs_new" / "pe_plan"
    ns = argparse.Namespace(tiny=True, num_workers=0)
    args, _ = cal.load_args(runs, "pet", ns)
    torch.manual_seed(0)
    model = cal.dp.build_model(args)
    pre = work / "best.pt"
    torch.save({"model": model.state_dict()}, pre)
    base = ["--data_path", a.data_path, "--pretrained", str(pre), "--tiny", "--num_workers", "0", "--n_batches", "2"]
    parse = cal.make_parser().parse_args
    try:
        cal.run(parse(base + ["--out_dir", str(work / "badsha")]))
        ok(False, "wrong sha refused")
    except SystemExit as e:
        ok("refusing to substitute" in str(e), "wrong pretrained sha refused")
    base += ["--pretrained_sha", cal.pc.sha256_file(pre)]
    out = work / "cal"
    ok(cal.run(parse(base + ["--out_dir", str(out)])) == 0, "tiny calibration completes")
    try:
        cal.run(parse(base + ["--out_dir", str(out)]))
        ok(False, "overwrite refused")
    except SystemExit as e:
        ok("non-empty" in str(e), "overwrite refused")
    per = list(csv.DictReader((out / "calibration_per_batch.csv").open()))
    ok(len(per) == 2 * 2 * 2 * 3 * 2, "rows: modes x batches x archs x formulations x f_init")
    # independent check of one gradient norm and one candidate weight
    r = [x for x in per if x["mode"] == "eval" and x["batch"] == "0" and x["arch"] == "pet" and x["formulation"] == "strong" and x["f_init"] == "0.936"][0]
    cand = [x for x in csv.DictReader((out / "candidate_weights.csv").open()) if x["mode"] == "eval" and x["batch"] == "0" and x["config"] == "A" and x["f_init"] == "0.936"][0]
    ok(abs(float(cand["lambda_for_R_0.1"]) - 0.1 * float(r["gnorm_obs"]) / float(r["gnorm_physics"])) < 1e-12 * float(cand["lambda_for_R_0.1"]), "lambda = R * |g_obs| / |g_phys|")
    cfg = json.loads((out / "calibration_config.json").read_text())
    ids = cfg["batch_ids"][0]
    import darcy_pe as dp
    ds = cal.SparseDarcyDataset(a.data_path, "train", 141, 1000, 123, cfg["u_scale"])
    pet_args = cal.load_args(runs, "pet", ns)[0]
    m = cal.build(pet_args, torch.load(pre, weights_only=False), torch.device("cpu")).eval()
    coords = torch.from_numpy(ds.coords)
    sparse = torch.cat([torch.from_numpy(ds.obs_idx), cal.boundary_indices(141, torch.device("cpu"))])
    total = 0
    for mb in ids:
        batch = cal.default_collate([ds[i] for i in mb])
        fp = dp.FParam(0.936)
        pb = {k: v[:2] for k, v in batch.items()}
        full = dp.predict_points(m, pb, coords, 1024).reshape(2, 141, 141)
        loss = (dp.operator(full * cfg["u_scale"], pb["a"]) - fp()).square().mean()
        g = torch.autograd.grad(loss / len(ids), list(m.parameters()), allow_unused=True, materialize_grads=True)
        total = total + torch.cat([x.ravel() for x in g]).double()
    ok(abs(float(total.norm()) - float(r["gnorm_physics"])) / float(total.norm()) < 1e-5, "strong-form gradient norm reproduced independently (training operator, accumulation)")
    pet = [x for x in per if x["arch"] == "pet"]
    rpet = [x for x in per if x["arch"] == "rpet"]
    ok(all(abs(float(a_["gnorm_physics"]) - float(b_["gnorm_physics"])) <= 1e-5 * float(a_["gnorm_physics"]) for a_, b_ in zip(pet, rpet) if a_["mode"] == "eval"),
       "at initialisation the backbone physics gradient of R-PET equals PET (zero correction)")
    ok(col.main(["--dir", str(out), "--archive_dir", str(work / "arc"), "--smoke"]) == 0, "collector passes (smoke)")
    ok(col.main(["--dir", str(out), "--no_archive"]) == 1, "strict validation rejects a stand-in CPU run")
    print(f"ALL CHECKS PASSED ({N[0]})")

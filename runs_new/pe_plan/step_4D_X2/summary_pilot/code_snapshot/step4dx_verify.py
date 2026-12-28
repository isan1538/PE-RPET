#!/usr/bin/env python3
"""Step 4D-X checks before any production run: the reused mechanism, identical shared initialisation, strength 0,
constant/sensor behaviour, chunking, logits, gradients, leakage, centring, and (stages 2, 3) an epoch-1 replay of the
Step 4C-C PET and constrained R-PET runs. Writes verification.csv and status.json."""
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
import step4a_verify as ver  # noqa: E402
import step4b2_train as tr  # noqa: E402
import step4b_physics as ph  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4d_common as d  # noqa: E402
import step4d_train as st4d  # noqa: E402
import step4d_verify as ver4d  # noqa: E402
import step4dx_attention as att  # noqa: E402
import step4dx_common as dx  # noqa: E402
import step4dx_models as xm  # noqa: E402
import weak_form as wf  # noqa: E402

REPLAY = {"XA": "B_eps0.50_f0.936_seed0", "XD": "E_eps0.50_f0.936_seed0"}


def builds(a, device) -> dict:
    """arch -> (model, args): exactly as the trainer builds them."""
    ck = torch.load(a.pretrained, map_location="cpu", weights_only=False)
    out = {}
    for arch, (model_name, cross, _) in dx.ARCHS.items():
        args, _ = st4d.model_args(a.runs_root, model_name, a.tiny, 0)
        args.seed = 0
        dp.seed_everything(0)
        out[arch] = (xm.build(args, ck, device, cross), args)
    return out


def model_checks(a, device) -> list[dict]:
    R, E = ver.row, ver.le
    rows = []
    sha = pc.sha256_file(HERE / "rpet_darcy" / "models.py")
    rows.append(R("mechanism", "models.py is byte-identical to the validated R-PET file", sha[:16], None, sha == dx.MODELS_PY_SHA))
    models = builds(a, device)
    rows.append(R("parity", "identical shared backbone weights in all six", "", None, len({p2.backbone_hash(m) for m, _ in models.values()}) == 1))
    for group, names in (("PET", ("XA", "XB", "XC")), ("R-PET", ("XD", "XE", "XF"))):
        rows.append(R("parity", f"{group}: identical correction initialisation", "", None,
                      len({str(p2.correction_fingerprint(models[n][0])) for n in names}) == 1))
        keys = {tuple(models[n][0].state_dict()) for n in names}
        count = {sum(p.numel() for p in models[n][0].parameters()) for n in names}
        rows.append(R("parity", f"{group}: the bias adds no parameter and no checkpoint key", str(sorted(count)), None, len(keys) == 1 and len(count) == 1))
    data = c4.data_file(Path(a.gen_c), 0.5)
    ds, u_scale = d.datasets(data, a.data_path, models["XA"][1].resolution, 1000, splits=("train", "val"))
    batch = c4.train_batch(ds["val"], [0, 1], device)
    coords = torch.from_numpy(ds["val"].coords).to(device)
    q = att.diagnostic_queries(coords, 64 if a.tiny else 256)

    def predict(m, b=batch, chunk=4096, points=q):
        m.eval()
        with torch.no_grad():
            return dp.predict_points(m, b, points, chunk)

    pred = {k: predict(m) for k, (m, _) in models.items()}
    rows.append(E("parity", "XA with the switch off equals the unswitched model", (predict(xm.attach(models["XA"][0], "none")) - pred["XA"]).abs().max(), 0.0))
    for arch in ("XB", "XC"):
        m = models[arch][0]
        zero = predict(xm.attach(m, m.cfg.cross_bias, 0.0))
        xm.attach(m, dx.ARCHS[arch][1])
        rows.append(E("parity", f"{arch}: strength 0 equals ordinary cross-attention", (zero - pred["XA"]).abs().max() / pred["XA"].abs().max(), 1e-6))
        change = float((pred[arch] - pred["XA"]).abs().max() / pred["XA"].abs().max())
        rows.append(R("active", f"{arch}: the bias changes the prediction", change, ">1e-6", change > 1e-6))
        rows.append(E("active", f"{arch}: and reproducibly", (predict(m) - pred[arch]).abs().max(), 0.0))
        rows.append(E("chunking", f"{arch}: query chunks of 7 equal one pass", (predict(m, chunk=7) - pred[arch]).abs().max() / pred[arch].abs().max(), 1e-5))
        with torch.no_grad():
            logits, bias, _, _ = att.layer(m, batch["ctx_feat"], batch["ctx_pos"], q)
        rows.append(R("shape", f"{arch}: bias is (fields, queries, sensors)", str(tuple(bias.shape)), None,
                      tuple(bias.shape) == (2, len(q), batch["ctx_pos"].shape[1]) and logits.shape[-2:] == bias.shape[-2:]))
        rows.append(E("logits", f"{arch}: softmax(logits + bias) reproduces the layer output", max(r["reconstruction_error"] for r in att.statistics(m, batch, q)), 1e-5))
    sensor = models["XC"][0].cross_green
    constant = models["XB"][0].cross_green
    with torch.no_grad():
        pos = batch["ctx_pos"]
        query = q.unsqueeze(0).expand(2, -1, -1)
        diff = (sensor.bias(sensor.sensor_response(pos, batch["ctx_feat"][..., 1]), query)
                - constant.bias(constant.sensor_response(pos, batch["ctx_feat"][..., 1]), query)).abs().max()
        rows.append(R("constant_vs_sensor", "they differ for the real two-valued permeability", float(diff), ">1e-3", float(diff) > 1e-3))
        flat = torch.full_like(batch["ctx_feat"][..., 1], 7.0)
        diff = (sensor.bias(sensor.sensor_response(pos, flat), query) - constant.bias(constant.sensor_response(pos, flat), query)).abs().max()
        rows.append(E("constant_vs_sensor", "uniform permeability: sensor bias equals constant bias (row normalisation removes the scale)", diff, 1e-4))
    for arch in ("XC", "XF"):
        m = models[arch][0]
        hidden = {**batch, "a": torch.rand_like(batch["a"]) * 9 + 3}
        rows.append(E("leakage", f"{arch}: changing the permeability away from the sensors changes nothing", (predict(m, hidden) - pred[arch]).abs().max(), 0.0))
    rows.append(R("leakage", "the training step receives only sensor values, positions and permeability", str(c4.TRAIN_KEYS), None,
                  set(c4.TRAIN_KEYS) == {"ctx_feat", "ctx_pos", "a"}))
    # gradients through the projections with the bias on, and a trainable source
    m, args = models["XF"]
    m.train()
    fparam = dp.FParam(0.936).to(device)
    n = args.resolution
    grid = ph.Grid4B(n, torch.float32, device)
    full = dp.predict_points(m, batch, coords, args.query_chunk_size).reshape(2, n, n)
    _, raw = st4d.correction_of("neural", m, None, grid, coords, n)
    terms = c4.physics_terms("E", full.float() * u_scale, batch["a"].float(), fparam(), raw(full, batch["a"].float(), None), grid, d.W_REG)
    (full.square().mean() + terms["res"] + terms["pen"]).backward()
    for name, p in m.named_parameters():
        if name.startswith(("cross.q_proj.weight", "cross.k_proj.weight", "cross.v_proj.weight", "cross.out_proj.weight")):
            g = 0.0 if p.grad is None else float(p.grad.norm())
            rows.append(R("gradient", f"{name} receives a gradient with the bias on", g, ">0", g > 0))
    rows.append(R("gradient", "the source parameter is trainable", float(fparam.log_f.grad), "!=0", float(fparam.log_f.grad) != 0))
    m.zero_grad(set_to_none=True)
    grid64 = ph.Grid4B(n, torch.float64, device)
    delta = torch.rand((2, n - 2, n - 2), dtype=torch.float64, generator=torch.Generator().manual_seed(0)).to(device)
    C = wf.coverage_matched_A(c4.applied_delta("E", delta, grid64), grid64.V)
    rows.append(E("centring", "sum_k B_k C_k = 0 for every field (relative)", ((C * grid64.B).sum(1).abs() / (C.abs() * grid64.B.abs()).sum(1)).max(), 1e-10))
    orders = [tr.epoch_orders(16, argparse.Namespace(batch_size=4, seed=0, num_workers=0), 2) for _ in range(2)]
    rows.append(R("matching", "batch order depends only on the seed", "", None, orders[0] == orders[1]))
    return rows


def replay(a, out: Path, stage: int) -> tuple[list[dict], dict]:
    rows, ok = [], True
    for arch, ref_tag in REPLAY.items():
        ref = Path(a.runs_root) / "step_4C_C" / "runs" / ref_tag / "updates.csv"
        if not ref.exists():
            rows.append(ver.row("replay", f"Step 4C-C {ref_tag} updates.csv present", "", None, False))
            ok = False
            continue
        work = out / f"replay_{arch}"
        shutil.rmtree(work, ignore_errors=True)  # only this verification's own scratch folder
        cmd = [sys.executable, str(HERE / "step4dx_train.py"), "--stage", str(stage), "--arch", arch, "--f_init", "0.936", "--epsilon", "0.5",
               "--data_path", a.data_path, "--gen_c", a.gen_c, "--pretrained", a.pretrained, "--output_dir", str(work),
               "--runs_root", a.runs_root, "--device", a.device, "--replay_epochs", "1"]
        print(f"replaying epoch 1 of Step 4C-C {ref_tag} as {arch}", flush=True)
        subprocess.run(cmd, check=True)
        new, old = c4.read_csv(work / "updates.csv"), c4.read_csv(ref)
        old = old[: len(new)]
        dl = max(abs(float(x[k]) - float(y[k])) / max(abs(float(y[k])), 1e-12) for x, y in zip(new, old)
                 for k in ("loss_data_normalized", "loss_residual", "loss_total"))
        df = max(abs(float(x["f_after"]) - float(y["f_after"])) for x, y in zip(new, old))
        rows += [ver.le("replay", f"{arch}: largest relative loss difference over {len(new)} updates", dl, ver4d.TOL_REPLAY_LOSS),
                 ver.le("replay", f"{arch}: largest difference of f", df, ver4d.TOL_REPLAY_F)]
        ok = ok and bool(new) and dl <= ver4d.TOL_REPLAY_LOSS and df <= ver4d.TOL_REPLAY_F
    return rows, {"ok": ok}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--gen_c", default=str(c4.exp_dir("C") / "generated_data"))
    p.add_argument("--pretrained", required=True)
    p.add_argument("--runs_root", default=str(c4.ROOT))
    p.add_argument("--out_dir", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--no_replay", action="store_true", help="smoke test only")
    a = p.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else dx.stage_dir(a.stage) / "verify"
    out.mkdir(parents=True, exist_ok=True)
    if (a.tiny or a.no_replay) and out.resolve() == (dx.stage_dir(a.stage) / "verify").resolve():
        raise SystemExit("smoke verification must not write into the production folder")
    device = torch.device(a.device)
    t0 = time.time()
    rows, hashes = ver4d.data_checks(a)
    rows += model_checks(a, device)
    replayed = {}
    if a.stage >= 2 and not a.no_replay:
        extra, replayed = replay(a, out, a.stage)
        rows += extra
    failed = [r for r in rows if r["status"] == "FAIL"]
    blocking = [r for r in failed if r["stage"] != "replay"]  # a failed replay only prevents reuse of the 4C-C controls
    c4.write_csv(out / "verification.csv", rows)
    tr.atomic_json(out / "status.json", {"state": "failed" if blocking else "passed", "stage": a.stage, "tiny": a.tiny, "device": str(device),
                                         "script_sha256": dx.code_hashes(), "data_sha256": hashes, "replay": replayed, "failed": len(failed),
                                         "passed": sum(r["status"] == "PASS" for r in rows), "seconds": time.time() - t0,
                                         "at": time.strftime("%F %T"), "environment": pc.env_info(device)})
    for r in failed:
        print(f"FAIL [{r['stage']}] {r['check']}: {r['value']} {r['limit']}")
    print(f"verification 4D-X{a.stage}: {sum(r['status'] == 'PASS' for r in rows)} PASS, {len(failed)} FAIL -> {'FAILED' if blocking else 'PASSED'}")
    return 1 if blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())

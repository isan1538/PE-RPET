#!/usr/bin/env python3
"""Step 4B-2: ONE matched production run (configuration A-F, one f_init). Same protocol as the Step 2/3 runs (model
initialisation, data, sensors, batch order, data and boundary losses, AdamW, schedule, clipping of the network only,
float32) with the approved physics objective (step4b2_physics, full domain) and fixed weights.

Resumable: the state is saved after every epoch; a run with the same code and arguments continues from it. A verified
complete run is skipped. Nothing is ever overwritten by a different configuration."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, default_collate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import darcy_pe_v2 as v2  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import pe_plan_step2 as p2  # noqa: E402
import step4b1_calibrate as cal  # noqa: E402
import step4b2_diag as diag  # noqa: E402
import step4b2_physics as ph2  # noqa: E402
import step4b2_verify as ver2  # noqa: E402
import step4b_physics as ph  # noqa: E402
from data_utils import SparseDarcyDataset, boundary_indices, compute_train_u_scale  # noqa: E402

PROTOCOL = {"seed": 0, "epochs": 60, "batch_size": 4, "grad_accum": 2, "pde_batch_size": 2, "pde_every": 1, "lr": 5e-5,
            "lr_f": 5e-3, "weight_decay": 1e-4, "grad_clip": 1.0, "warmup_frac": 0.02, "min_lr_ratio": 0.02, "w_data": 1.0,
            "w_bc": 1.0, "eval_batch_size": 2, "query_chunk_size": 1024, "beta1": 0.9, "beta2": 0.99, "amp": False,
            "dropout": 0.05, "w_delta_reg": 1e-4, "allow_tf32": False, "diag_train_n": 128}


def diag_epochs(total: int) -> list[int]:
    return sorted(e for e in {0, 1, 3, 5, 6, 10, total} | set(range(5, total + 1, 5)) if e <= total)


def epoch_orders(n: int, args, epochs: int):
    """The batch order of every epoch exactly as the training DataLoader of Steps 2/3 produces it (own generator)."""
    loader = DataLoader(list(range(n)), batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
                        num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    return [[[int(i) for i in ids] for ids in loader] for _ in range(epochs)]


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def rng_state(device):
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "numpy": np.random.get_state(), "python": random.getstate()}


def set_rng_state(state, device) -> None:
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", choices=sorted(ph2.CONFIG), required=True)
    p.add_argument("--f_init", type=float, required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--pretrained", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--verify_status", default="", help="status.json of a passed step4b2_verify.py with the same code")
    p.add_argument("--runs_root", default=str(HERE.parent.parent / "runs_new" / "pe_plan"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--pretrained_sha", default=cal.PRETRAINED_SHA)
    p.add_argument("--num_workers", type=int, default=4)
    # SMOKE TESTS ONLY
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--smoke_epochs", type=int, default=0)
    p.add_argument("--smoke_train", type=int, default=0)
    p.add_argument("--smoke_eval", type=int, default=0)
    p.add_argument("--stop_after_epoch", type=int, default=0, help="test of resume: exit as if interrupted")
    return p


def run(cli) -> int:
    out = Path(cli.output_dir)
    arch, form = ph2.CONFIG[cli.config]
    a_like = argparse.Namespace(tiny=cli.tiny, num_workers=cli.num_workers)
    args, step_run = cal.load_args(Path(cli.runs_root), arch, a_like)
    args.f_init, args.w_pde, args.method = cli.f_init, ph2.W_PDE[cli.config], arch
    args.diag_groups = 1 if cli.tiny else 4
    production = not cli.tiny
    if production:
        bad = {k: (getattr(args, k), v) for k, v in PROTOCOL.items() if getattr(args, k) != v}
        if args.w_delta_reg != ph2.W_DELTA_REG:
            bad["w_delta_reg"] = (args.w_delta_reg, ph2.W_DELTA_REG)
        if cli.f_init not in ph2.F_INITS:
            bad["f_init"] = (cli.f_init, ph2.F_INITS)
        if cli.smoke_epochs or cli.smoke_train or cli.smoke_eval:
            bad["smoke options"] = ("set", "not allowed in production")
        if not cli.verify_status:
            bad["verify_status"] = ("missing", "required")
        if bad:
            raise SystemExit(f"configuration mismatch with the approved protocol: {bad}")
    epochs = cli.smoke_epochs or args.epochs
    device = torch.device(cli.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    forks = [device] if device.type == "cuda" else []

    hashes = ver2.code_hashes()
    identity = {"config": cli.config, "f_init": cli.f_init, "w_pde": args.w_pde, "w_delta_reg": args.w_delta_reg, "epochs": epochs,
                "tiny": cli.tiny, "smoke": [cli.smoke_train, cli.smoke_eval], "script_sha256": hashes,
                "protocol": {k: getattr(args, k) for k in PROTOCOL if k != "epochs"}, "torch": torch.__version__,
                "data_sha256": pc.sha256_file(cli.data_path), "pretrained_sha256": pc.sha256_file(cli.pretrained)}
    config_hash = digest(identity)
    if (out / "result.json").exists():
        res = json.loads((out / "result.json").read_text(encoding="utf-8"))
        if res.get("config_hash") == config_hash and (out / "final.pt").exists() and pc.sha256_file(out / "final.pt") == res.get("final_pt_sha256"):
            print(f"verified complete, skipping: {out}", flush=True)
            return 0
        raise SystemExit(f"{out} holds a result for a DIFFERENT configuration or a changed checkpoint; not touched (use RESTART=1)")
    resume = out / "resume.pt"
    if out.exists() and any(out.iterdir()) and not resume.exists():
        raise SystemExit(f"{out} is not empty and has no resume state; not touched (use RESTART=1)")
    out.mkdir(parents=True, exist_ok=True)

    if identity["pretrained_sha256"] != cli.pretrained_sha:
        raise SystemExit(f"pretrained checkpoint sha256 {identity['pretrained_sha256']} != {cli.pretrained_sha}")
    verify = None
    if production:
        verify = json.loads(Path(cli.verify_status).read_text(encoding="utf-8"))
        if verify.get("state") != "passed" or verify.get("tiny") or verify.get("script_sha256") != hashes:
            raise SystemExit("verification is missing, failed, or was run with different code; run 'verify' again")
        if torch.__version__ != step_run["environment"]["torch"] or device.type != "cuda":
            raise SystemExit(f"environment mismatch: torch {torch.__version__} on {device.type}; Steps 2/3 used {step_run['environment']['torch']} on cuda")

    u_scale = compute_train_u_scale(cli.data_path, args.resolution)
    ds = {s: SparseDarcyDataset(cli.data_path, s, args.resolution, args.n_obs, args.sensor_seed, u_scale) for s in ("train", "val", "test")}
    n_train = cli.smoke_train or len(ds["train"])
    orders = epoch_orders(n_train, args, epochs)  # before any CUDA work

    dp.seed_everything(args.seed)
    ck = torch.load(cli.pretrained, map_location="cpu", weights_only=False)
    model = cal.build(args, ck, device)
    coords = torch.from_numpy(ds["train"].coords).to(device)
    obs_idx = torch.from_numpy(ds["train"].obs_idx).to(device)
    sparse_idx = torch.cat([obs_idx, boundary_indices(args.resolution, device)])
    fparam = dp.FParam(cli.f_init).to(device)
    grid32 = ph.Grid4B(args.resolution, torch.float32, device)
    grid64 = ph.Grid4B(args.resolution, torch.float64, device)
    keep = diag.family_keep(grid64, device)
    state0 = v2.flat_state(model)

    idx = {"val": list(range(len(ds["val"]))), "test": list(range(len(ds["test"]))),
           "train_subset": list(range(min(args.diag_train_n, len(ds["train"])))), "train_full": list(range(len(ds["train"])))}
    if cli.smoke_eval:
        idx = {k: v[:cli.smoke_eval] for k, v in idx.items()}
    calib_dir = Path(cli.runs_root) / "step_4B1" / "calibration"
    calib_cfg = json.loads((calib_dir / "calibration_config.json").read_text(encoding="utf-8"))
    groups = calib_cfg["batch_ids"][:args.diag_groups]
    if not cli.tiny:
        first = [b for group in calib_cfg["batch_ids"] for b in group]
        if orders[0][:len(first)] != first:
            raise SystemExit("batch order differs from the Step 4B-1 calibration order")

    with torch.no_grad(), torch.random.fork_rng(devices=forks):
        val2 = pc.to_device(default_collate([ds["val"][0], ds["val"][1]]), device)
        model.eval()
        pred_sha = hashlib.sha256(dp.predict_points(model, val2, coords, args.query_chunk_size).float().cpu().numpy().tobytes()).hexdigest()
    matched = {"backbone_sha256_at_init": p2.backbone_hash(model), "correction_init_fingerprints_sha256": p2.correction_fingerprint(model),
               "initial_prediction_sha256": pred_sha, "data_sha256": identity["data_sha256"],
               "obs_idx_sha256": hashlib.sha256(ds["train"].obs_idx.tobytes()).hexdigest(),
               "pretrained_sha256": identity["pretrained_sha256"], "batch_order_sha256": digest(orders), "u_scale": u_scale}
    if production:
        want = {"backbone_sha256_at_init": step_run["backbone_sha256_at_init"],
                "correction_init_fingerprints_sha256": step_run["correction_init_fingerprints_sha256"],
                "initial_prediction_sha256": step_run["init_equivalence_with_plain_pet"]["prediction_sha256"],
                "data_sha256": step_run["data_sha256"], "obs_idx_sha256": step_run["obs_idx_sha256"]}
        wrong = [k for k, v in want.items() if matched[k] != v]
        if wrong:
            raise SystemExit(f"initialisation does not match the Step 2/3 record: {wrong}")

    params = list(model.parameters())
    _, group_of = diag.param_groups(model)
    optimizer = torch.optim.AdamW([{"params": params, "lr": args.lr, "weight_decay": args.weight_decay},
                                   {"params": list(fparam.parameters()), "lr": args.lr_f, "weight_decay": 0.0}],
                                  betas=(args.beta1, args.beta2))
    per_epoch = math.ceil(len(orders[0]) / args.grad_accum)
    total = max(1, epochs * per_epoch)
    warm = max(1, int(args.warmup_frac * total))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        pr = (step - warm) / max(total - warm, 1)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * pr))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    tables = {k: [] for k in ("history", "updates", "diagnostics", "source_estimates", "grad_diag", "model_diag")}
    eval_epochs = diag_epochs(epochs)
    start, update, seconds_before = 1, 0, 0.0
    if resume.exists():
        saved = torch.load(resume, map_location=device, weights_only=False)
        if saved["config_hash"] != config_hash:
            raise SystemExit("resume state belongs to different code or arguments; not continuing (use RESTART=1)")
        model.load_state_dict(saved["model"])
        with torch.no_grad():
            fparam.log_f.copy_(saved["log_f"])
        optimizer.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        tables, start, update, seconds_before = saved["tables"], saved["epoch"] + 1, saved["update"], saved["seconds"]
        set_rng_state(saved["rng"], device)
        print(f"resuming after epoch {saved['epoch']} (update {update})", flush=True)

    record = {"step": "4B-2", "config": cli.config, "name": ph2.NAMES[cli.config], "method": arch, "formulation": form,
              "f_init": cli.f_init, "seed": args.seed, "w_pde": args.w_pde, "w_delta_reg": args.w_delta_reg,
              "effective_regularization_coefficient": args.w_pde * args.w_delta_reg, "epochs": epochs, "updates_planned": total,
              "diagnostic_epochs": eval_epochs, "diagnostic_update_groups": groups, "config_hash": config_hash,
              "precision": "float32 training and physics; float64 operators in diagnostics; no autocast; tf32 off",
              "matched": matched, "identity": identity, "args": vars(args), "command": " ".join(sys.argv),
              "parameters": {g: sum(p.numel() for p, gr in zip(params, group_of) if gr == g) for g in diag.GROUPS},
              "git": pc.git_info(HERE), "environment": pc.env_info(device), "verification": None if verify is None else verify.get("at")}
    if not (out / "run.json").exists():
        atomic_json(out / "run.json", record)
    else:
        with (out / "restarts.txt").open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%F %T')} resumed at epoch {start}: {' '.join(sys.argv)}\n")

    def write_tables():
        for name, rows in tables.items():
            if rows:
                v2.write_rows(out / f"{name}.csv", rows) if name in ("history", "updates") else cal.write_csv(out / f"{name}.csv", rows)

    def measure(epoch: int):
        t0 = time.perf_counter()
        f_now = float(fparam())
        with torch.random.fork_rng(devices=forks):
            for split in ("val", "train_subset"):
                summary, rows = diag.evaluate_split(args, model, f_now, ds["val" if split == "val" else "train"], idx[split], coords,
                                                    obs_idx, u_scale, grid64, form, keep, args.eval_batch_size)
                pc.finite_or_raise(summary, f"diagnostics[{epoch},{split}]")
                tables["diagnostics"].append({"epoch": epoch, "update": update, "split": split, **summary})
                tables["source_estimates"] += [{"epoch": epoch, "split": split, "learned_f": f_now, **r} for r in diag.source_table(rows, args.f_true)]
            for mode_train in (False, True):
                got = diag.group_gradients(args, model, fparam, groups, ds["train"], coords, sparse_idx, u_scale, grid32, form, mode_train, forks)
                for r in got:
                    pc.finite_or_raise(r, f"grad_diag[{epoch}]")
                tables["grad_diag"] += [{"epoch": epoch, "update": update, **r} for r in got]
            ae = p2.attention_effect(model, ds["val"], idx["val"][:2], coords, args, device)
            tables["model_diag"].append({"epoch": epoch, "network_relative_weight_shift": float((v2.flat_state(model) - state0).norm() / state0.norm()),
                                         "attention_effect_rel_l2_change": None if ae is None else ae["relative_l2_change"],
                                         **{f"param_norm_{k}": v for k, v in p2.correction_norms(model).items()}})
        model.train()
        v = [r for r in tables["diagnostics"] if r["epoch"] == epoch and r["split"] == "val"][-1]
        print(f"  diagnostics epoch {epoch:3d}: val rel L2 {v['pressure_rel_l2']:.5f}  learned f {f_now:.5f}  ({time.perf_counter() - t0:.0f}s)", flush=True)

    def check_epoch0():
        saved = {}
        import csv
        with (calib_dir / "calibration_per_batch.csv").open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["config"] == cli.config and float(r["f_init"]) == cli.f_init:
                    saved[(r["mode"], int(r["batch"]))] = float(r["gnorm_physics"])
        worst = max(abs(r["gnorm_physics"] - saved[(r["mode"], r["batch"])]) / saved[(r["mode"], r["batch"])] for r in tables["grad_diag"])
        if worst > ver2.TOL_RECHECK:
            raise SystemExit(f"epoch-0 physics gradient differs from the calibration by {worst:.2e}; stopping before training")
        print(f"  epoch-0 gradients match the calibration (largest relative difference {worst:.2e})", flush=True)

    t_start = time.perf_counter()
    elapsed = lambda: seconds_before + time.perf_counter() - t_start  # noqa: E731
    model.train()
    if not resume.exists():
        print("epoch 0 measurements (before any update)", flush=True)
        state = rng_state(device)
        measure(0)
        set_rng_state(state, device)
        if production:
            check_epoch0()
        write_tables()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    n = args.resolution
    for epoch in range(start, epochs + 1):
        te = time.perf_counter()
        model.train()
        batches = orders[epoch - 1]
        f_before_epoch, log_f_before_epoch = float(fparam()), float(fparam.log_f)
        first_row = len(tables["updates"])
        acc: dict = {}
        optimizer.zero_grad(set_to_none=True)
        picks = []
        for bi, ids in enumerate(batches):
            batch = {k: v.to(device) for k, v in default_collate([ds["train"][i] for i in ids]).items()}
            pred = dp.predict_points(model, batch, coords[sparse_idx], max(args.query_chunk_size, len(sparse_idx)))
            data = F.mse_loss(pred[:, :args.n_obs].float(), batch["ctx_feat"][..., 0].float())
            bc = (pred[:, args.n_obs:].float() * u_scale).square().mean()
            pick = torch.randperm(len(ids), device=device)[:min(args.pde_batch_size, len(ids))]
            picks.append(pick.tolist())
            pb = {k: v[pick] for k, v in batch.items()}
            full = dp.predict_points(model, pb, coords, args.query_chunk_size).reshape(len(pick), n, n)
            a = pb["a"].float()
            u = full.float() * u_scale
            f_value = fparam()
            delta = ph2.raw_delta(form, model, full, a, coords, n)
            t = ph2.physics_terms(form, u, a, f_value, delta, grid32, args.w_delta_reg)
            phys = t["res"] + t["pen"]
            loss = args.w_data * data + args.w_bc * bc + args.w_pde * phys
            if u.dtype != torch.float32 or phys.dtype != torch.float32:
                raise RuntimeError("physics must be float32")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {bi}")
            (loss / args.grad_accum).backward()
            with torch.no_grad():
                Lu = dp.operator(u, a)
                m = {"loss_data_normalized": data, "loss_bc_physical": bc, "loss_residual": t["res"], "L_delta": t["L_delta"],
                     "penalty_reg_weighted": t["pen"], "loss_physics": phys, "loss_total": loss,
                     "strong_resid_mean_train": (Lu - f_value).mean(), "strong_resid_mse_train": (Lu - f_value).square().mean(),
                     "f_ls_strong_batch": Lu.mean()}
                if delta is not None:
                    dc = t["delta_c"]
                    m.update(corr_raw_rms=delta.square().mean().sqrt(), corr_raw_max_abs=delta.abs().max(),
                             corr_centered_rms=dc.square().mean().sqrt(), corr_centered_max_abs=dc.abs().max())
                    c_dc, _ = ph2.centred(form, delta.detach(), grid32)
                    if form == "weak":
                        one = torch.ones_like(grid32.W)[None]
                        mean_c = ph2.wf.integrate_product(c_dc, grid32.W[None])[:, 0] / ph2.wf.integrate_product(one, grid32.W[None])[0, 0]
                    else:
                        w = torch.ones_like(c_dc[0]) if form == "strong" else grid32.W[1:-1, 1:-1]
                        mean_c = (c_dc * w).sum(dim=(1, 2)) / w.sum()
                    m["corr_weighted_mean_max_abs"] = mean_c.abs().max()
                    if t["C"] is not None:
                        den = (t["C"] * grid32.B).abs().sum()
                        m["identity_sum_BC_relative"] = (t["C"] * grid32.B).sum(1).abs().max() / den if float(den) > 0 else den
                values = torch.stack([x.detach().float() for x in m.values()]).tolist()
            for key, value in zip(m, values):
                if key.endswith("max_abs") or key.startswith("identity"):
                    acc[key] = max(acc.get(key, 0.0), value)
                else:
                    acc.setdefault(key, []).append(value)
            if (bi + 1) % args.grad_accum and bi + 1 != len(batches):
                continue
            norms = {g: torch.linalg.vector_norm(torch.stack([p.grad.norm() for p, gr in zip(params, group_of) if gr == g and p.grad is not None] or [torch.zeros((), device=device)]))
                     for g in diag.GROUPS}
            log_f_grad = float(fparam.log_f.grad)
            pre = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
            post = float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params if p.grad is not None])))
            if not (math.isfinite(pre) and math.isfinite(post) and math.isfinite(log_f_grad)):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch}, batch {bi}")
            lr_net, lr_f = optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"]
            lf0, f0 = float(fparam.log_f), float(fparam())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sched.step()
            update += 1
            row = {"update": update, "epoch": epoch, "lr_net": lr_net, "lr_f": lr_f,
                   **{k: (sum(v) / len(v) if isinstance(v, list) else v) for k, v in acc.items()},
                   "grad_norm_preclip": pre, "grad_norm_postclip": post, "clipped": int(pre + 1e-6 > args.grad_clip),
                   "grad_norm_backbone_preclip": float(norms["backbone"]), "grad_norm_attention_preclip": float(norms["attention"]),
                   "grad_norm_equation_preclip": float(norms["equation"]), "log_f_grad_weighted": log_f_grad,
                   "log_f_grad_raw": log_f_grad / args.w_pde, "log_f_before": lf0, "log_f_update": float(fparam.log_f) - lf0,
                   "f_before": f0, "f_after": float(fparam())}
            tables["updates"].append(row)
            acc = {}
        rows = tables["updates"][first_row:]
        mean = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
        hist = {"epoch": epoch, "update": update, "f_value": float(fparam()), "f_change": float(fparam()) - f_before_epoch,
                "log_f_change": float(fparam.log_f) - log_f_before_epoch, "lr_net_end": sched.get_last_lr()[0], "lr_f_end": sched.get_last_lr()[1],
                **{k: mean(k) for k in ("loss_data_normalized", "loss_bc_physical", "loss_residual", "L_delta", "penalty_reg_weighted",
                                        "loss_physics", "loss_total", "grad_norm_preclip", "grad_norm_postclip")},
                "loss_physics_weighted": args.w_pde * mean("loss_physics"), "fraction_updates_clipped": mean("clipped"),
                "physics_pick_sha256": digest(picks), "seconds": time.perf_counter() - te,
                "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None}
        pc.finite_or_raise(hist, f"history[{epoch}]")
        tables["history"].append(hist)
        print(f"epoch {epoch:3d}  f {hist['f_value']:.5f}  data {hist['loss_data_normalized']:.3e}  bc {hist['loss_bc_physical']:.3e}  "
              f"physics {hist['loss_physics']:.3e}  |g| {hist['grad_norm_preclip']:.3e}  clipped {hist['fraction_updates_clipped']:.2f}  ({hist['seconds']:.0f}s)", flush=True)
        state = rng_state(device)
        if epoch in eval_epochs:
            measure(epoch)
        set_rng_state(state, device)
        write_tables()
        torch.save({"config_hash": config_hash, "epoch": epoch, "update": update, "seconds": elapsed(), "model": model.state_dict(),
                    "log_f": fparam.log_f.detach().cpu(), "optimizer": optimizer.state_dict(), "scheduler": sched.state_dict(),
                    "rng": state, "tables": tables}, out / "resume.tmp")
        os.replace(out / "resume.tmp", resume)
        atomic_json(out / "status.json", {"state": "running", "epoch": epoch, "of": epochs, "update": update, "f": hist["f_value"],
                                          "epoch_seconds": hist["seconds"], "at": time.strftime("%F %T")})
        if cli.stop_after_epoch and epoch >= cli.stop_after_epoch:
            raise KeyboardInterrupt("stopped on request (resume test)")

    # ---- final diagnostics on the reloaded, frozen checkpoint (float64 operators) -------------------------------
    final_path = out / "final.pt"
    torch.save({"model": model.state_dict(), "log_f": fparam.log_f.detach().cpu(), "f_value": float(fparam()), "u_scale": u_scale,
                "args": vars(args), "config_hash": config_hash}, final_path)
    saved = torch.load(final_path, map_location=device, weights_only=False)
    with torch.random.fork_rng(devices=forks):
        frozen = dp.build_model(args).to(device)
    frozen.load_state_dict(saved["model"], strict=True)
    f_final = float(saved["log_f"].exp())
    frozen.eval()
    final, per_field, sources = {}, [], []
    with torch.random.fork_rng(devices=forks):
        for split in ("val", "test", "train_subset", "train_full"):
            summary, rows = diag.evaluate_split(args, frozen, f_final, ds["train" if split.startswith("train") else split], idx[split], coords,
                                                obs_idx, u_scale, grid64, form, keep, args.eval_batch_size)
            pc.finite_or_raise(summary, f"final[{split}]")
            final[split] = summary
            sources += [{"split": split, "learned_f": f_final, **r} for r in diag.source_table(rows, args.f_true)]
            if split != "train_subset":
                per_field += [{"split": split, **r} for r in rows]
    cal.write_csv(out / "final_per_field.csv", per_field)
    cal.write_csv(out / "final_source_estimates.csv", sources)
    updates = tables["updates"]
    result = {"step": "4B-2", "status": "complete", "config": cli.config, "name": ph2.NAMES[cli.config], "method": arch, "formulation": form,
              "f_init": cli.f_init, "seed": args.seed, "w_pde": args.w_pde, "epochs_run": epochs, "updates": update, "config_hash": config_hash,
              "matched": matched, "learned_source": {"f_value": f_final, "abs_error_vs_1": abs(f_final - args.f_true),
                                                    "pct_error_vs_1": 100 * abs(f_final - args.f_true) / args.f_true,
                                                    "note": "the trained parameter; post-training estimates are listed separately"},
              "post_training_diagnostics": final, "fraction_updates_clipped": sum(r["clipped"] for r in updates) / len(updates),
              "network_relative_weight_shift": float((v2.flat_state(frozen) - state0).norm() / state0.norm()),
              "train_seconds_including_diagnostics": elapsed(),
              "peak_memory_gb": max((r["peak_memory_gb"] or 0.0) for r in tables["history"]) or None,
              "final_pt_sha256": pc.sha256_file(final_path), "test_used_for_selection": False}
    pc.finite_or_raise(result, "result")
    atomic_json(out / "result.json", result)
    atomic_json(out / "status.json", {"state": "complete", "epoch": epochs, "of": epochs, "update": update, "f": f_final, "at": time.strftime("%F %T")})
    resume.unlink(missing_ok=True)  # the resume state of THIS run only; final.pt holds the model
    print("RESULT " + json.dumps({"config": cli.config, "f_init": cli.f_init, "learned_f": f_final, "val_rel_l2": final["val"]["pressure_rel_l2"]}), flush=True)
    return 0


def main(argv=None) -> int:
    cli = make_parser().parse_args(argv)
    try:
        return run(cli)
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001
        out = Path(cli.output_dir)
        if out.is_dir():
            atomic_json(out / "status.json", {"state": "failed", "error": repr(exc), "traceback": traceback.format_exc(), "at": time.strftime("%F %T")})
        raise


if __name__ == "__main__":
    raise SystemExit(main())

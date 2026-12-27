#!/usr/bin/env python3
"""Step 4D-X2/X3: ONE joint training run of architecture XA..XF. A versioned copy of step4d_train.py (itself the
Step 4C-C loop); the differences are the cross-attention bias, attention measurements and per-group gradient norms.
With --arch XA or XD the training trajectory equals Step 4C-C PET / constrained R-PET."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import darcy_pe_v2 as v2  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import pe_plan_step2 as p2  # noqa: E402
import pe_plan_step3 as p3  # noqa: E402
import step4b1_calibrate as cal  # noqa: E402
import step4b2_diag as diag  # noqa: E402
import step4b2_train as tr  # noqa: E402
import step4b_physics as ph  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4d_common as d  # noqa: E402
import step4d_diagnostics as dg  # noqa: E402
import step4d_projection as pj  # noqa: E402
import step4d_train as st4d  # noqa: E402
import step4dx_attention as att  # noqa: E402
import step4dx_common as dx  # noqa: E402
import step4dx_models as xm  # noqa: E402
from data_utils import boundary_indices  # noqa: E402


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=(2, 3), required=True, help="4D-X2 or 4D-X3")
    p.add_argument("--arch", choices=sorted(dx.ARCHS), required=True)
    p.add_argument("--cross_strength", type=float, default=dx.CROSS_STRENGTH, help="verification only (0 = ordinary attention)")
    p.add_argument("--no_attention_diagnostics", action="store_true", help="verification only")
    p.add_argument("--f_init", type=float, required=True)
    p.add_argument("--epsilon", type=float, required=True)
    p.add_argument("--n_obs", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--initial_gradients_only", action="store_true", help="epoch-0 measurements only, no update")
    p.add_argument("--val_only", action="store_true", help="no test evaluation")
    p.add_argument("--data_path", required=True, help="original darcy_clean.npz (normalisation)")
    p.add_argument("--gen_c", default=str(c4.exp_dir("C") / "generated_data"))
    p.add_argument("--pretrained", required=True)
    p.add_argument("--pretrained_sha", default=cal.PRETRAINED_SHA)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--verify_status", default="")
    p.add_argument("--runs_root", default=str(d.ROOT))
    p.add_argument("--device", default="cuda")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--replay_epochs", type=int, default=0, help="verification: first N epochs of the real schedule")
    # SMOKE TESTS ONLY
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--smoke_epochs", type=int, default=0)
    p.add_argument("--smoke_train", type=int, default=0)
    p.add_argument("--smoke_eval", type=int, default=0)
    p.add_argument("--stop_after_epoch", type=int, default=0)
    return p


def run(cli) -> int:
    out = Path(cli.output_dir)
    s = dx.spec(cli.arch, cli.f_init, cli.epsilon, n_obs=cli.n_obs, seed=cli.seed)
    cli.model, cli.mech, cli.w_pde, cli.w_reg, cli.cond, cli.calibrate_only = s["model"], "C1", d.W_PDE, d.W_REG, False, cli.initial_gradients_only
    method, kind, _ = d.MODELS[cli.model]
    name = dx.ARCHS[cli.arch][2]
    args, step_run = st4d.model_args(cli.runs_root, cli.model, cli.tiny, cli.num_workers)
    args.f_init, args.w_pde, args.seed, args.f_true = cli.f_init, cli.w_pde, cli.seed, 1.0
    args.w_delta_reg, args.n_obs = cli.w_reg, cli.n_obs
    args.diag_groups = 1 if cli.tiny else 4
    production = not cli.tiny
    if production:
        bad = {k: (getattr(args, k), v) for k, v in tr.PROTOCOL.items() if k not in ("seed", "w_delta_reg") and getattr(args, k) != v}
        if cli.f_init not in d.F_INITS:
            bad["f_init"] = (cli.f_init, d.F_INITS)
        if cli.smoke_epochs or cli.smoke_train or cli.smoke_eval or cli.stop_after_epoch:
            bad["smoke options"] = ("set", "not allowed")
        if cli.cross_strength != dx.CROSS_STRENGTH and not cli.replay_epochs:
            bad["cross_strength"] = (cli.cross_strength, dx.CROSS_STRENGTH)
        if cli.no_attention_diagnostics:
            bad["no_attention_diagnostics"] = ("set", "not allowed")
        if not cli.verify_status and not cli.replay_epochs:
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

    hashes = dx.code_hashes()
    data_path, target_path = d.data_paths(s, cli.data_path, Path(cli.gen_c), Path(cli.gen_c))
    identity = {**s, "epochs": epochs, "tiny": cli.tiny, "cross_bias_strength": cli.cross_strength, "cross_green_grid": dx.CROSS_GRID, "cross_green_floor": dx.CROSS_FLOOR,
                "val_only": cli.val_only, "smoke": [cli.smoke_train, cli.smoke_eval], "script_sha256": hashes, "torch": torch.__version__,
                "protocol": {k: getattr(args, k) for k in tr.PROTOCOL if k not in ("epochs", "seed")},
                "data_sha256": pc.sha256_file(data_path), "normalisation_data_sha256": pc.sha256_file(cli.data_path),
                "pretrained_sha256": pc.sha256_file(cli.pretrained)}
    config_hash = tr.digest(identity)
    if not cli.calibrate_only and (out / "result.json").exists():
        res = c4.read_json(out / "result.json")
        if res.get("config_hash") == config_hash and (out / "final.pt").exists() and pc.sha256_file(out / "final.pt") == res.get("final_pt_sha256"):
            print(f"verified complete, skipping: {out}", flush=True)
            return 0
        raise SystemExit(f"{out} holds a result for a DIFFERENT configuration or a changed checkpoint; not touched (use RESTART=1)")
    resume = out / "resume.pt"
    if not cli.calibrate_only and out.exists() and any(out.iterdir()) and not resume.exists():
        raise SystemExit(f"{out} is not empty and has no resume state; not touched (use RESTART=1)")
    if identity["pretrained_sha256"] != cli.pretrained_sha:
        raise SystemExit(f"pretrained checkpoint sha256 {identity['pretrained_sha256']} != {cli.pretrained_sha}")
    verify = None
    if production:
        if torch.__version__ != step_run["environment"]["torch"] or device.type != "cuda":
            raise SystemExit(f"environment mismatch: torch {torch.__version__} on {device.type}")
        if not cli.replay_epochs:
            verify = c4.read_json(cli.verify_status)
            if verify.get("state") != "passed" or verify.get("tiny") or verify.get("script_sha256") != hashes:
                raise SystemExit("verification is missing, failed, or was run with different code; run 'verify' again")
    out.mkdir(parents=True, exist_ok=True)

    ds, u_scale = d.datasets(data_path, cli.data_path, args.resolution, cli.n_obs)
    target = d.load_target(target_path, cli.mech, cli.epsilon)  # evaluation only; the training step never receives it
    n_train = cli.smoke_train or len(ds["train"])
    orders = tr.epoch_orders(n_train, args, epochs)

    dp.seed_everything(args.seed)
    ck = torch.load(cli.pretrained, map_location="cpu", weights_only=False)
    model = xm.build(args, ck, device, s["cross_bias"], cli.cross_strength)
    args.cross_bias, args.cross_bias_strength = s["cross_bias"], cli.cross_strength
    structured = None
    coords = torch.from_numpy(ds["train"].coords).to(device)
    obs_idx = torch.from_numpy(ds["train"].obs_idx).to(device)
    sparse_idx = torch.cat([obs_idx, boundary_indices(args.resolution, device)])
    fparam = dp.FParam(cli.f_init).to(device)
    grid32 = ph.Grid4B(args.resolution, torch.float32, device)
    grid64 = ph.Grid4B(args.resolution, torch.float64, device)
    keep = diag.family_keep(grid64, device)
    observer = pj.Observer(device, args.resolution)
    state0 = v2.flat_state(model)
    n = args.resolution
    applied64, _ = st4d.correction_of(cli.model, model, structured, grid64, coords, n)
    _, raw = st4d.correction_of(cli.model, model, structured, grid32, coords, n)

    def terms_of(batch, full, a):
        ctx = dg.context_of(model, batch) if (structured is not None and cli.cond) else None
        return c4.physics_terms(kind, full.float() * u_scale, a, fparam(), raw(full, a, ctx), grid32, cli.w_reg)

    idx = {"val": list(range(len(ds["val"]))), "test": list(range(len(ds["test"]))),
           "train_subset": list(range(min(args.diag_train_n, len(ds["train"])))), "train_full": list(range(len(ds["train"])))}
    if cli.smoke_eval:
        idx = {k: v[:cli.smoke_eval] for k, v in idx.items()}
    calib = c4.read_json(Path(cli.runs_root) / "step_4B1" / "calibration" / "calibration_config.json")
    groups = calib["batch_ids"][:args.diag_groups]
    if cli.tiny and cli.smoke_train:
        groups = [[orders[0][0], orders[0][1 % len(orders[0])]]]

    with torch.no_grad(), torch.random.fork_rng(devices=forks):
        model.eval()
        b = c4.train_batch(ds["val"], [0, 1], device)
        pred_sha = hashlib.sha256(dp.predict_points(model, b, coords, args.query_chunk_size).float().cpu().numpy().tobytes()).hexdigest()
    matched = {"backbone_sha256_at_init": p2.backbone_hash(model), "correction_init_fingerprints_sha256": p2.correction_fingerprint(model),
               "initial_prediction_sha256": pred_sha, "obs_idx_sha256": hashlib.sha256(ds["train"].obs_idx.tobytes()).hexdigest(),
               "pretrained_sha256": identity["pretrained_sha256"], "batch_order_sha256": tr.digest(orders), "u_scale": u_scale}
    if production:
        if identity["normalisation_data_sha256"] != step_run["data_sha256"]:
            raise SystemExit("normalisation dataset differs from the Step 2/3 record")
        if matched["backbone_sha256_at_init"] != step_run["backbone_sha256_at_init"]:
            raise SystemExit("initialisation does not match the Step 2/3 record (backbone)")
        if cli.n_obs == 1000 and matched["obs_idx_sha256"] != step_run["obs_idx_sha256"]:
            raise SystemExit("the 1000 sensors differ from the Step 2/3 record")

    params = list(model.parameters())
    _, group_of = diag.param_groups(model)
    pgroups = [{"params": params, "lr": args.lr, "weight_decay": args.weight_decay},
               {"params": list(fparam.parameters()), "lr": args.lr_f, "weight_decay": 0.0}]
    coef_params = [] if structured is None else list(structured.parameters())
    if coef_params:
        pgroups.append({"params": coef_params, "lr": cli.lr_coef, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(pgroups, betas=(args.beta1, args.beta2))
    total = max(1, epochs * math.ceil(len(orders[0]) / args.grad_accum))
    warm = max(1, int(args.warmup_frac * total))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        pr = (step - warm) / max(total - warm, 1)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * pr))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    tables = {k: [] for k in ("history", "updates", "diagnostics", "grad_diag", "model_diag", "coefficients", "attention")}
    eval_epochs = tr.diag_epochs(epochs)
    start, update, seconds_before = 1, 0, 0.0
    if resume.exists() and not cli.calibrate_only:
        saved = torch.load(resume, map_location=device, weights_only=False)
        if saved["config_hash"] != config_hash:
            raise SystemExit("resume state belongs to different code or arguments; not continuing (use RESTART=1)")
        model.load_state_dict(saved["model"])
        if structured is not None:
            structured.load_state_dict(saved["structured"])
        with torch.no_grad():
            fparam.log_f.copy_(saved["log_f"])
        optimizer.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        tables, start, update, seconds_before = saved["tables"], saved["epoch"] + 1, saved["update"], saved["seconds"]
        tr.set_rng_state(saved["rng"], device)
        print(f"resuming after epoch {saved['epoch']} (update {update})", flush=True)

    trainable = {"network": sum(p.numel() for p, g in zip(params, group_of) if g == "backbone"),
                 "attention_correction": sum(p.numel() for p, g in zip(params, group_of) if g == "attention"),
                 "equation_correction": sum(p.numel() for p, g in zip(params, group_of) if g == "equation"),
                 "coefficients": sum(p.numel() for p in coef_params), "source": 1}
    names = [nm for nm, _ in model.named_parameters()]
    attention_sets = {"cross_attention": [p for nm, p in zip(names, params) if nm.startswith("cross.")],
                      "self_attention": [p for nm, p in zip(names, params) if nm.startswith("blocks.") and ".attn." in nm]}
    bias_calls = [0, 0]  # forward passes of the cross layer: [with a physics bias, total]

    def count(_module, inputs):
        bias_calls[1] += 1
        bias_calls[0] += len(inputs) > 2 and inputs[2] is not None

    model.cross.register_forward_pre_hook(count)
    queries = att.diagnostic_queries(coords)
    record = {"step": "4D-X", "stage": cli.stage, "trainable_parameters_added_by_cross_bias": 0, **s, "name": name, "method": method, "objective_kind": kind, "epochs": epochs,
              "updates_planned": total, "diagnostic_epochs": eval_epochs, "config_hash": config_hash, "matched": matched, "identity": identity,
              "trainable_parameters": trainable, "basis": None if structured is None else {k: v for k, v in structured.info.items() if k != "labels"},
              "model_inputs": list(c4.TRAIN_KEYS), "args": vars(args), "command": " ".join(sys.argv), "git": pc.git_info(HERE),
              "cross_attention_parameters": sum(p.numel() for p in attention_sets["cross_attention"]),
              "environment": pc.env_info(device), "verification": None if verify is None else verify.get("at")}
    if not (out / "run.json").exists():
        tr.atomic_json(out / "run.json", record)
    else:
        with (out / "restarts.txt").open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%F %T')} resumed at epoch {start}\n")

    def write_tables():
        for key, rows in tables.items():
            c4.write_csv(out / f"{key}.csv", rows)

    ev = dict(observer=observer, batch_size=args.eval_batch_size, need_context=bool(structured is not None and cli.cond))

    def measure(epoch: int):
        t0 = time.perf_counter()
        f_now = float(fparam())
        with torch.random.fork_rng(devices=forks):
            for split in ("val", "train_subset"):
                src = "val" if split == "val" else "train"
                summary, _, _ = dg.evaluate(args, model, f_now, ds[src], idx[split], coords, obs_idx, u_scale, grid64, keep, applied64,
                                            target=target[src], **ev)
                pc.finite_or_raise(summary, f"diagnostics[{epoch},{split}]")
                tables["diagnostics"].append({"epoch": epoch, "update": update, "split": split, **summary})
            for mode_train in (False, True):
                got = dg.group_gradients(args, model, fparam, groups, ds["train"], coords, sparse_idx, u_scale, grid32, terms_of,
                                         structured, mode_train, forks)
                for r in got:
                    pc.finite_or_raise(r, f"grad_diag[{epoch}]")
                tables["grad_diag"] += [{"epoch": epoch, "update": update, **r} for r in got]
            tables["model_diag"].append({"epoch": epoch, "network_relative_weight_shift": float((v2.flat_state(model) - state0).norm() / state0.norm()),
                                         **{f"param_norm_{k}": v for k, v in p2.correction_norms(model).items()}})
            if structured is not None and not cli.cond:
                tables["coefficients"] += [{"epoch": epoch, "j": j, "coefficient": float(v)} for j, v in enumerate(structured.c.detach().cpu())]
        if not cli.no_attention_diagnostics:
            with torch.random.fork_rng(devices=forks):
                batch = c4.train_batch(ds["val"], [i for i in (0, 1, 2, 3) if i < len(ds["val"])], device)
                tables["attention"] += [{"epoch": epoch, "update": update, **r} for r in att.statistics(model, batch, queries)]
        model.train()
        v = tables["diagnostics"][-2]
        print(f"  diagnostics epoch {epoch:3d}: val rel L2 {v['pressure_rel_l2']:.5f}  learned f {f_now:.5f}  ({time.perf_counter() - t0:.0f}s)", flush=True)

    t_start = time.perf_counter()
    elapsed = lambda: seconds_before + time.perf_counter() - t_start  # noqa: E731
    model.train()
    if cli.calibrate_only:
        measure(0)
        write_tables()
        return 0
    if not resume.exists() and not cli.replay_epochs:
        print("epoch 0 measurements (before any update)", flush=True)
        state = tr.rng_state(device)
        measure(0)
        tr.set_rng_state(state, device)
        write_tables()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start, epochs + 1):
        te = time.perf_counter()
        model.train()
        batches = orders[epoch - 1]
        f0_epoch = float(fparam())
        first_row, acc, picks = len(tables["updates"]), {}, []
        bias_calls[0] = bias_calls[1] = 0
        optimizer.zero_grad(set_to_none=True)
        for bi, ids in enumerate(batches):
            batch = c4.train_batch(ds["train"], ids, device)
            pred = dp.predict_points(model, batch, coords[sparse_idx], max(args.query_chunk_size, len(sparse_idx)))
            data = F.mse_loss(pred[:, :args.n_obs].float(), batch["ctx_feat"][..., 0].float())
            bc = (pred[:, args.n_obs:].float() * u_scale).square().mean()
            pick = torch.randperm(len(ids), device=device)[:min(args.pde_batch_size, len(ids))]
            picks.append(pick.tolist())
            pb = {k: v[pick] for k, v in batch.items()}
            full = dp.predict_points(model, pb, coords, args.query_chunk_size).reshape(len(pick), n, n)
            a = pb["a"].float()
            f_value = fparam()
            t = terms_of(pb, full, a)
            phys = t["res"] + t["pen"]
            loss = args.w_data * data + args.w_bc * bc + args.w_pde * phys
            if full.dtype != torch.float32 or phys.dtype != torch.float32:
                raise RuntimeError("physics must be float32")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {bi}")
            (loss / args.grad_accum).backward()
            with torch.no_grad():
                Lu = dp.operator(full.float() * u_scale, a)
                m = {"loss_data_normalized": data, "loss_bc_physical": bc, "loss_residual": t["res"], "L_delta": t["L_delta"],
                     "loss_physics": phys, "loss_total": loss, "strong_resid_mse_train": (Lu - f_value).square().mean()}
                if t["delta_c"] is not None:
                    app = t["delta_c"]
                    m.update(corr_applied_rms=app.square().mean().sqrt(), corr_applied_max_abs=app.abs().max())
                values = torch.stack([x.detach().float() for x in m.values()]).tolist()
            for key, value in zip(m, values):
                if key.endswith("max_abs"):
                    acc[key] = max(acc.get(key, 0.0), value)
                else:
                    acc.setdefault(key, []).append(value)
            if (bi + 1) % args.grad_accum and bi + 1 != len(batches):
                continue
            norms = {g: float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p, gr in zip(params, group_of) if gr == g and p.grad is not None]
                                                                   or [torch.zeros((), device=device)]))) for g in diag.GROUPS}
            if coef_params:
                norms["coefficients"] = float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in coef_params])))
            lf_grad = float(fparam.log_f.grad)
            for key, group_params in attention_sets.items():
                norms[key + "_projections"] = float(torch.linalg.vector_norm(torch.stack(
                    [p.grad.norm() for p in group_params if p.grad is not None])))
            pre = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))  # coefficients, like f, are not clipped
            if not (math.isfinite(pre) and math.isfinite(lf_grad)):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch}, batch {bi}")
            f0 = float(fparam())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sched.step()
            update += 1
            tables["updates"].append({"update": update, "epoch": epoch, "lr_net": optimizer.param_groups[0]["lr"],
                                      **{k: (sum(v) / len(v) if isinstance(v, list) else v) for k, v in acc.items()},
                                      "grad_norm_preclip": pre, "clipped": int(pre + 1e-6 > args.grad_clip),
                                      **{f"grad_norm_{g}_preclip": v for g, v in norms.items()},
                                      "log_f_grad_weighted": lf_grad, "f_before": f0, "f_after": float(fparam())})
            acc = {}
        if s["cross_bias"] != "none" and bias_calls[0] != bias_calls[1]:
            raise RuntimeError(f"cross-attention bias inactive in {bias_calls[1] - bias_calls[0]} of {bias_calls[1]} training passes")
        rows = tables["updates"][first_row:]
        mean = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
        hist = {"epoch": epoch, "update": update, "f_value": float(fparam()), "f_change": float(fparam()) - f0_epoch,
                **{k: mean(k) for k in ("loss_data_normalized", "loss_bc_physical", "loss_residual", "L_delta", "loss_physics", "loss_total", "grad_norm_preclip")},
                "fraction_updates_clipped": mean("clipped"), "physics_pick_sha256": tr.digest(picks),
                "cross_passes_with_bias": bias_calls[0], "cross_passes": bias_calls[1], "seconds": time.perf_counter() - te,
                "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None}
        pc.finite_or_raise(hist, f"history[{epoch}]")
        tables["history"].append(hist)
        print(f"epoch {epoch:3d}/{epochs}  f {hist['f_value']:.5f}  data {hist['loss_data_normalized']:.3e}  physics {hist['loss_physics']:.3e}  "
              f"({hist['seconds']:.0f}s, about {hist['seconds'] * (epochs - epoch) / 60:.0f} min left)", flush=True)
        if cli.replay_epochs and epoch >= cli.replay_epochs:
            write_tables()
            return 0
        state = tr.rng_state(device)
        if epoch in eval_epochs:
            measure(epoch)
        tr.set_rng_state(state, device)
        write_tables()
        torch.save({"config_hash": config_hash, "epoch": epoch, "update": update, "seconds": elapsed(), "model": model.state_dict(),
                    "structured": None if structured is None else structured.state_dict(), "log_f": fparam.log_f.detach().cpu(),
                    "optimizer": optimizer.state_dict(), "scheduler": sched.state_dict(), "rng": state, "tables": tables}, out / "resume.tmp")
        os.replace(out / "resume.tmp", resume)
        tr.atomic_json(out / "status.json", {"state": "running", "epoch": epoch, "of": epochs, "f": hist["f_value"],
                                             "epoch_seconds": hist["seconds"], "at": time.strftime("%F %T")})
        if cli.stop_after_epoch and epoch >= cli.stop_after_epoch:
            raise KeyboardInterrupt("stopped on request (resume test)")

    # ---- final diagnostics on the reloaded, frozen checkpoint ----------------------------------------
    final_path = out / "final.pt"
    torch.save({"model": model.state_dict(), "structured": None if structured is None else structured.state_dict(),
                "log_f": fparam.log_f.detach().cpu(), "u_scale": u_scale, "args": vars(args), "config_hash": config_hash}, final_path)
    saved = torch.load(final_path, map_location=device, weights_only=False)
    with torch.random.fork_rng(devices=forks):
        frozen = dp.build_model(args).to(device)
    frozen.load_state_dict(saved["model"], strict=True)
    frozen = xm.attach(frozen, s["cross_bias"], cli.cross_strength)
    frozen.eval()
    if structured is not None:
        structured.load_state_dict(saved["structured"])
    applied_final, _ = st4d.correction_of(cli.model, frozen, structured, grid64, coords, n)
    f_final = float(saved["log_f"].exp())
    final, per_field, maps = {}, [], {}
    splits = [x for x in ("val", "test", "train_subset", "train_full") if not (cli.val_only and x == "test")]
    with torch.random.fork_rng(devices=forks):
        for split in splits:
            src = "train" if split.startswith("train") else split
            summary, rows, got = dg.evaluate(args, frozen, f_final, ds[src], idx[split], coords, obs_idx, u_scale, grid64, keep,
                                             applied_final, target=target[src], map_ids=d.MAP_SAMPLES.get(split, ()), **ev)
            pc.finite_or_raise(summary, f"final[{split}]")
            final[split] = summary
            if split != "train_subset":
                per_field += [{"split": split, **r} for r in rows]
            maps.update({f"{split}{i}_{k}": v for i, m in got.items() for k, v in m.items()})
    c4.write_csv(out / "final_per_field.csv", per_field)
    if maps:
        np.savez_compressed(out / "correction_maps.npz", **maps)
    updates = tables["updates"]
    result = {"step": "4D-X", "status": "complete", "stage": cli.stage, **s, "epochs_run": epochs, "updates": update,
              "source_updates": update, "correction_updates": 0 if cli.model == "pet" else update, "config_hash": config_hash,
              "matched": matched, "trainable_parameters": trainable,
              "learned_source": {"f_value": f_final, "f_initial": cli.f_init, "f_true": 1.0, "signed_error": f_final - 1.0,
                                 "abs_error": abs(f_final - 1.0), "pct_error": 100 * abs(f_final - 1.0)},
              "post_training_diagnostics": final, "fraction_updates_clipped": sum(r["clipped"] for r in updates) / len(updates),
              "train_seconds_including_diagnostics": elapsed(),
              "peak_memory_gb": max((r["peak_memory_gb"] or 0.0) for r in tables["history"]) or None,
              "final_pt_sha256": pc.sha256_file(final_path), "test_used_for_selection": False, "test_evaluated": not cli.val_only}
    pc.finite_or_raise(result, "result")
    tr.atomic_json(out / "result.json", result)
    tr.atomic_json(out / "status.json", {"state": "complete", "epoch": epochs, "of": epochs, "f": f_final, "at": time.strftime("%F %T")})
    resume.unlink(missing_ok=True)
    print("RESULT " + json.dumps({"tag": out.name, "learned_f": f_final, "val_rel_l2": final["val"]["pressure_rel_l2"]}), flush=True)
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
            tr.atomic_json(out / "status.json", {"state": "failed", "error": repr(exc), "traceback": traceback.format_exc(), "at": time.strftime("%F %T")})
        raise


if __name__ == "__main__":
    raise SystemExit(main())

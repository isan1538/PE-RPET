#!/usr/bin/env python3
"""Step 4C: ONE training run (experiment A, B or C). The training protocol is step4b2_train's: same initialisation,
optimizer, schedule, batch construction, clipping, float32 and diagnostic epochs. Resumable after every epoch; a
verified complete run is skipped; nothing of another configuration is overwritten."""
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
import step4b1_calibrate as cal  # noqa: E402
import step4b2_diag as diag  # noqa: E402
import step4b2_train as tr  # noqa: E402
import step4b_physics as ph  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4c_diagnostics as d4  # noqa: E402
from data_utils import boundary_indices  # noqa: E402


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", choices=["A", "B", "C"], required=True)
    p.add_argument("--kind", choices=sorted(c4.KINDS), required=True)
    p.add_argument("--f_init", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--f_true", type=float, default=1.0, help="B: pressure scaling factor. Never a model input.")
    p.add_argument("--epsilon", type=float, default=0.0, help="C: which generated data file (evaluation label)")
    p.add_argument("--data_path", required=True, help="original darcy_clean.npz (A, B, and normalisation of C)")
    p.add_argument("--data_dir", default="", help="C: folder with the generated data")
    p.add_argument("--pretrained", required=True)
    p.add_argument("--pretrained_sha", default=cal.PRETRAINED_SHA)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--verify_status", default="")
    p.add_argument("--independent_pretrain", action="store_true", help="OPTIONAL study: another pretrained checkpoint (needs approval)")
    p.add_argument("--runs_root", default=str(c4.ROOT))
    p.add_argument("--device", default="cuda")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--replay_epochs", type=int, default=0, help="verification: run the first N epochs of the real schedule, then stop")
    # SMOKE TESTS ONLY
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--smoke_epochs", type=int, default=0)
    p.add_argument("--smoke_train", type=int, default=0)
    p.add_argument("--smoke_eval", type=int, default=0)
    p.add_argument("--stop_after_epoch", type=int, default=0)
    return p


def run(cli) -> int:
    out = Path(cli.output_dir)
    method, form, constrained, w_pde, _ = c4.KINDS[cli.kind]
    args, step_run = cal.load_args(Path(cli.runs_root), method, argparse.Namespace(tiny=cli.tiny, num_workers=cli.num_workers))
    args.method, args.f_init, args.w_pde, args.seed, args.f_true = method, cli.f_init, w_pde, cli.seed, cli.f_true
    args.diag_groups = 1 if cli.tiny else 4
    production = not cli.tiny
    if production:
        bad = {k: (getattr(args, k), v) for k, v in tr.PROTOCOL.items() if k != "seed" and getattr(args, k) != v}
        if cli.f_init not in c4.F_INITS[cli.exp]:
            bad["f_init"] = (cli.f_init, c4.F_INITS[cli.exp])
        if args.w_delta_reg != c4.W_DELTA_REG:
            bad["w_delta_reg"] = (args.w_delta_reg, c4.W_DELTA_REG)
        if cli.smoke_epochs or cli.smoke_train or cli.smoke_eval or cli.stop_after_epoch:
            bad["smoke options"] = ("set", "not allowed")
        if not cli.verify_status and not cli.replay_epochs:
            bad["verify_status"] = ("missing", "required")
        if (cli.exp == "A" and (cli.f_true != 1.0 or cli.epsilon != 0.0)) or (cli.exp == "B" and cli.epsilon != 0.0) or (cli.exp == "C" and cli.f_true != 1.0):
            bad["experiment"] = (cli.exp, "f_true/epsilon do not belong to this experiment")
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

    hashes = c4.code_hashes()
    data_path = c4.data_file(cli.data_dir, cli.epsilon) if cli.exp == "C" else Path(cli.data_path)
    identity = {"exp": cli.exp, "kind": cli.kind, "f_init": cli.f_init, "seed": cli.seed, "f_true": cli.f_true, "epsilon": cli.epsilon,
                "w_pde": w_pde, "w_delta_reg": args.w_delta_reg, "epochs": epochs, "tiny": cli.tiny,
                "smoke": [cli.smoke_train, cli.smoke_eval], "script_sha256": hashes, "torch": torch.__version__,
                "protocol": {k: getattr(args, k) for k in tr.PROTOCOL if k not in ("epochs", "seed")},
                "data_sha256": pc.sha256_file(data_path), "normalisation_data_sha256": pc.sha256_file(cli.data_path),
                "pretrained_sha256": pc.sha256_file(cli.pretrained),
                "independent_pretrain": cli.independent_pretrain}
    config_hash = tr.digest(identity)
    if (out / "result.json").exists():
        res = c4.read_json(out / "result.json")
        if res.get("config_hash") == config_hash and (out / "final.pt").exists() and pc.sha256_file(out / "final.pt") == res.get("final_pt_sha256"):
            print(f"verified complete, skipping: {out}", flush=True)
            return 0
        raise SystemExit(f"{out} holds a result for a DIFFERENT configuration or a changed checkpoint; not touched (use RESTART=1)")
    resume = out / "resume.pt"
    if out.exists() and any(out.iterdir()) and not resume.exists():
        raise SystemExit(f"{out} is not empty and has no resume state; not touched (use RESTART=1)")
    if identity["pretrained_sha256"] != cli.pretrained_sha:
        raise SystemExit(f"pretrained checkpoint sha256 {identity['pretrained_sha256']} != {cli.pretrained_sha}")
    verify = None
    if production:
        if torch.__version__ != step_run["environment"]["torch"] or device.type != "cuda":
            raise SystemExit(f"environment mismatch: torch {torch.__version__} on {device.type}")
        if not cli.replay_epochs:
            verify = c4.read_json(cli.verify_status)
            if verify.get("state") != "passed" or verify.get("tiny") or verify.get("exp") != cli.exp or verify.get("script_sha256") != hashes:
                raise SystemExit("verification is missing, failed, or was run with different code; run 'verify' again")
            if cli.exp == "C" and verify.get("data_sha256", {}).get(data_path.name) != identity["data_sha256"]:
                raise SystemExit("the data file differs from the verified one")
    out.mkdir(parents=True, exist_ok=True)

    scale = cli.f_true if cli.exp == "B" else 1.0
    ds, u_scale = c4.datasets(data_path, cli.data_path, args, scale)
    forcing = None
    if cli.exp == "C":  # evaluation only; the training step never receives it
        with np.load(Path(cli.data_dir) / "evaluation_only_forcing.npz") as z:
            forcing = torch.from_numpy(z["q"]).double()
    n_train = cli.smoke_train or len(ds["train"])
    orders = tr.epoch_orders(n_train, args, epochs)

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
    calib = c4.read_json(Path(cli.runs_root) / "step_4B1" / "calibration" / "calibration_config.json")
    groups = calib["batch_ids"][:args.diag_groups]
    if cli.tiny and cli.smoke_train:
        groups = [[orders[0][0], orders[0][1 % len(orders[0])]]]

    # initial predictions on the ORIGINAL validation fields: the same model for every experiment and source value
    base, _ = c4.datasets(cli.data_path, cli.data_path, args, 1.0, splits=("val",))
    with torch.no_grad(), torch.random.fork_rng(devices=forks):
        model.eval()
        b = c4.train_batch(base["val"], [0, 1], device)
        pred_sha = hashlib.sha256(dp.predict_points(model, b, coords, args.query_chunk_size).float().cpu().numpy().tobytes()).hexdigest()
    matched = {"backbone_sha256_at_init": p2.backbone_hash(model), "correction_init_fingerprints_sha256": p2.correction_fingerprint(model),
               "initial_prediction_sha256": pred_sha, "obs_idx_sha256": hashlib.sha256(ds["train"].obs_idx.tobytes()).hexdigest(),
               "pretrained_sha256": identity["pretrained_sha256"], "batch_order_sha256": tr.digest(orders), "u_scale": u_scale}
    if production:
        want = {"backbone_sha256_at_init": step_run["backbone_sha256_at_init"], "obs_idx_sha256": step_run["obs_idx_sha256"],
                "initial_prediction_sha256": step_run["init_equivalence_with_plain_pet"]["prediction_sha256"]}
        if cli.independent_pretrain:  # another checkpoint: its backbone and predictions necessarily differ
            want = {"obs_idx_sha256": step_run["obs_idx_sha256"]}
        elif cli.seed == 0:
            want["correction_init_fingerprints_sha256"] = step_run["correction_init_fingerprints_sha256"]
        if identity["normalisation_data_sha256"] != step_run["data_sha256"]:
            raise SystemExit("normalisation dataset differs from the Step 2/3 record")
        wrong = [k for k, v in want.items() if matched[k] != v]
        if wrong:
            raise SystemExit(f"initialisation does not match the Step 2/3 record: {wrong}")

    params = list(model.parameters())
    _, group_of = diag.param_groups(model)
    optimizer = torch.optim.AdamW([{"params": params, "lr": args.lr, "weight_decay": args.weight_decay},
                                   {"params": list(fparam.parameters()), "lr": args.lr_f, "weight_decay": 0.0}],
                                  betas=(args.beta1, args.beta2))
    total = max(1, epochs * math.ceil(len(orders[0]) / args.grad_accum))
    warm = max(1, int(args.warmup_frac * total))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        pr = (step - warm) / max(total - warm, 1)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * pr))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    tables = {k: [] for k in ("history", "updates", "diagnostics", "source_estimates", "grad_diag", "model_diag")}
    eval_epochs = tr.diag_epochs(epochs)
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
        tr.set_rng_state(saved["rng"], device)
        print(f"resuming after epoch {saved['epoch']} (update {update})", flush=True)

    record = {"step": "4C", "experiment": cli.exp, "kind": cli.kind, "name": c4.KINDS[cli.kind][4], "method": method, "formulation": form,
              "constrained": constrained, "f_init": cli.f_init, "seed": cli.seed, "f_true": cli.f_true, "epsilon": cli.epsilon,
              "w_pde": w_pde, "w_delta_reg": args.w_delta_reg, "epochs": epochs, "updates_planned": total, "diagnostic_epochs": eval_epochs,
              "diagnostic_update_groups": groups, "config_hash": config_hash, "matched": matched, "identity": identity,
              "seed_protocol": "fine-tuning seed robustness with a fixed pretrained model (shuffle, dropout, physics picks, correction init)",
              "data_note": {"A": "original dataset", "B": "original pressure multiplied by f_true (rescaled discretisation and boundary values)",
                            "C": "controlled same-discretisation simulation"}[cli.exp],
              "model_inputs": list(c4.TRAIN_KEYS), "args": vars(args), "command": " ".join(sys.argv),
              "git": pc.git_info(HERE), "environment": pc.env_info(device), "verification": None if verify is None else verify.get("at")}
    if not (out / "run.json").exists():
        tr.atomic_json(out / "run.json", record)
    else:
        with (out / "restarts.txt").open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%F %T')} resumed at epoch {start}\n")

    def write_tables():
        for name, rows in tables.items():
            c4.write_csv(out / f"{name}.csv", rows)

    ev = dict(f_true=cli.f_true, forcing=forcing, epsilon=cli.epsilon, batch_size=args.eval_batch_size)

    def measure(epoch: int):
        t0 = time.perf_counter()
        f_now = float(fparam())
        with torch.random.fork_rng(devices=forks):
            for split in ("val", "train_subset"):
                summary, rows, _ = d4.evaluate(args, model, cli.kind, f_now, ds["val" if split == "val" else "train"], idx[split],
                                               coords, obs_idx, u_scale, grid64, keep, **ev)
                pc.finite_or_raise(summary, f"diagnostics[{epoch},{split}]")
                tables["diagnostics"].append({"epoch": epoch, "update": update, "split": split, **summary})
                tables["source_estimates"] += [{"epoch": epoch, "split": split, "learned_f": f_now, **r} for r in d4.source_table(rows, cli.f_true)]
            for mode_train in (False, True):
                got = d4.group_gradients(args, model, cli.kind, fparam, groups, ds["train"], coords, sparse_idx, u_scale, grid32, mode_train, forks)
                for r in got:
                    pc.finite_or_raise(r, f"grad_diag[{epoch}]")
                tables["grad_diag"] += [{"epoch": epoch, "update": update, **r} for r in got]
            tables["model_diag"].append({"epoch": epoch, "network_relative_weight_shift": float((v2.flat_state(model) - state0).norm() / state0.norm()),
                                         **{f"param_norm_{k}": v for k, v in p2.correction_norms(model).items()}})
        model.train()
        v = tables["diagnostics"][-2]
        print(f"  diagnostics epoch {epoch:3d}: val rel L2 {v['pressure_rel_l2']:.5f}  learned f {f_now:.5f}  ({time.perf_counter() - t0:.0f}s)", flush=True)

    t_start = time.perf_counter()
    elapsed = lambda: seconds_before + time.perf_counter() - t_start  # noqa: E731
    model.train()
    if not resume.exists() and not cli.replay_epochs:
        print("epoch 0 measurements (before any update)", flush=True)
        state = tr.rng_state(device)
        measure(0)
        tr.set_rng_state(state, device)
        write_tables()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    n = args.resolution
    for epoch in range(start, epochs + 1):
        te = time.perf_counter()
        model.train()
        batches = orders[epoch - 1]
        f0_epoch, lf0_epoch = float(fparam()), float(fparam.log_f)
        first_row, acc, picks = len(tables["updates"]), {}, []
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
            u = full.float() * u_scale
            f_value = fparam()
            delta = c4.raw_delta(model, full, a, coords, n)
            t = c4.physics_terms(cli.kind, u, a, f_value, delta, grid32, args.w_delta_reg)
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
                     "strong_resid_mse_train": (Lu - f_value).square().mean(), "f_ls_strong_batch": Lu.mean()}
                if delta is not None:
                    app = t["delta_c"]
                    w = c4.mean_weight(cli.kind, grid32, delta)
                    m.update(corr_raw_rms=delta.square().mean().sqrt(), corr_raw_max_abs=delta.abs().max(),
                             corr_applied_rms=app.square().mean().sqrt(), corr_applied_max_abs=app.abs().max(),
                             corr_applied_weighted_mean_max_abs=((app * w).sum(dim=(1, 2)) / w.sum()).abs().max())
                    if constrained and t["C"] is not None:
                        den = (t["C"] * grid32.B).abs().sum()
                        m["identity_sum_BC_relative_max_abs"] = (t["C"] * grid32.B).sum(1).abs().max() / den if float(den) > 0 else den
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
            lf_grad = float(fparam.log_f.grad)
            pre = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
            post = float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params if p.grad is not None])))
            if not (math.isfinite(pre) and math.isfinite(post) and math.isfinite(lf_grad)):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch}, batch {bi}")
            lr_net, lr_f = optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"]
            lf0, f0 = float(fparam.log_f), float(fparam())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sched.step()
            update += 1
            tables["updates"].append({"update": update, "epoch": epoch, "lr_net": lr_net, "lr_f": lr_f,
                                      **{k: (sum(v) / len(v) if isinstance(v, list) else v) for k, v in acc.items()},
                                      "grad_norm_preclip": pre, "grad_norm_postclip": post, "clipped": int(pre + 1e-6 > args.grad_clip),
                                      **{f"grad_norm_{g}_preclip": v for g, v in norms.items()},
                                      "log_f_grad_weighted": lf_grad, "log_f_grad_raw": lf_grad / args.w_pde,
                                      "log_f_update": float(fparam.log_f) - lf0, "f_before": f0, "f_after": float(fparam())})
            acc = {}
        rows = tables["updates"][first_row:]
        mean = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
        hist = {"epoch": epoch, "update": update, "f_value": float(fparam()), "f_change": float(fparam()) - f0_epoch,
                "log_f_change": float(fparam.log_f) - lf0_epoch,
                **{k: mean(k) for k in ("loss_data_normalized", "loss_bc_physical", "loss_residual", "L_delta", "loss_physics", "loss_total", "grad_norm_preclip")},
                "fraction_updates_clipped": mean("clipped"), "physics_pick_sha256": tr.digest(picks), "seconds": time.perf_counter() - te,
                "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None}
        pc.finite_or_raise(hist, f"history[{epoch}]")
        tables["history"].append(hist)
        print(f"epoch {epoch:3d}  f {hist['f_value']:.5f}  data {hist['loss_data_normalized']:.3e}  physics {hist['loss_physics']:.3e}  ({hist['seconds']:.0f}s)", flush=True)
        if cli.replay_epochs and epoch >= cli.replay_epochs:
            write_tables()
            return 0
        state = tr.rng_state(device)
        if epoch in eval_epochs:
            measure(epoch)
        tr.set_rng_state(state, device)
        write_tables()
        torch.save({"config_hash": config_hash, "epoch": epoch, "update": update, "seconds": elapsed(), "model": model.state_dict(),
                    "log_f": fparam.log_f.detach().cpu(), "optimizer": optimizer.state_dict(), "scheduler": sched.state_dict(),
                    "rng": state, "tables": tables}, out / "resume.tmp")
        os.replace(out / "resume.tmp", resume)
        tr.atomic_json(out / "status.json", {"state": "running", "epoch": epoch, "of": epochs, "f": hist["f_value"],
                                             "epoch_seconds": hist["seconds"], "at": time.strftime("%F %T")})
        if cli.stop_after_epoch and epoch >= cli.stop_after_epoch:
            raise KeyboardInterrupt("stopped on request (resume test)")

    # ---- final diagnostics on the reloaded, frozen checkpoint ----------------------------------------
    final_path = out / "final.pt"
    torch.save({"model": model.state_dict(), "log_f": fparam.log_f.detach().cpu(), "f_value": float(fparam()), "u_scale": u_scale,
                "args": vars(args), "config_hash": config_hash}, final_path)
    saved = torch.load(final_path, map_location=device, weights_only=False)
    with torch.random.fork_rng(devices=forks):
        frozen = dp.build_model(args).to(device)
    frozen.load_state_dict(saved["model"], strict=True)
    frozen.eval()
    f_final = float(saved["log_f"].exp())
    final, per_field, sources, maps = {}, [], [], {}
    with torch.random.fork_rng(devices=forks):
        for split in ("val", "test", "train_subset", "train_full"):
            summary, rows, got = d4.evaluate(args, frozen, cli.kind, f_final, ds["train" if split.startswith("train") else split], idx[split],
                                             coords, obs_idx, u_scale, grid64, keep, map_ids=c4.MAP_SAMPLES.get(split, ()), **ev)
            pc.finite_or_raise(summary, f"final[{split}]")
            final[split] = summary
            sources += [{"split": split, "learned_f": f_final, **r} for r in d4.source_table(rows, cli.f_true)]
            if split != "train_subset":
                per_field += [{"split": split, **r} for r in rows]
            maps.update({f"{split}{i}_{k}": v for i, m in got.items() for k, v in m.items()})
    c4.write_csv(out / "final_per_field.csv", per_field)
    c4.write_csv(out / "final_source_estimates.csv", sources)
    if maps:
        np.savez_compressed(out / "correction_maps.npz", **maps)
    updates = tables["updates"]
    result = {"step": "4C", "status": "complete", "experiment": cli.exp, "kind": cli.kind, "tag": out.name, "f_init": cli.f_init,
              "seed": cli.seed, "f_true": cli.f_true, "epsilon": cli.epsilon, "w_pde": w_pde, "epochs_run": epochs, "updates": update,
              "config_hash": config_hash, "matched": matched,
              "learned_source": {"f_value": f_final, "signed_error": f_final - cli.f_true, "abs_error": abs(f_final - cli.f_true),
                                 "pct_error": 100 * abs(f_final - cli.f_true) / cli.f_true},
              "post_training_diagnostics": final, "fraction_updates_clipped": sum(r["clipped"] for r in updates) / len(updates),
              "train_seconds_including_diagnostics": elapsed(),
              "peak_memory_gb": max((r["peak_memory_gb"] or 0.0) for r in tables["history"]) or None,
              "final_pt_sha256": pc.sha256_file(final_path), "test_used_for_selection": False}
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

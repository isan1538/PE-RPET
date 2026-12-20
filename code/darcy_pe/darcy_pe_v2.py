#!/usr/bin/env python3
"""Darcy runs for the PE-RPET plan (Claude_PE_RPET.md), version 2. Step 1A: restart control.

This is a NEW file; `darcy_pe.py` is untouched and is imported for the exact loss / operator /
model code, so the training step is the reference step (same `dp.losses`, same optimizer groups,
same warm-up + cosine schedule, same boundary and data terms, same batch order).

Step 1A = plain PET, continued from the original pretrained data-stage checkpoint with
--w_pde 0 (physics term kept in the graph but multiplied by 0, so the random-number stream and the
cost are those of the reference), boundary loss kept, f frozen at --f_init (parameter estimation is
UNAVAILABLE in this run). Network learning rate, schedule and restart are unchanged.

What this script adds to the reference run (none of it touches the training random stream; every
measurement runs inside torch.random.fork_rng and uses no DataLoader):
  * epoch-zero measurements before any update, then at epochs 0,1,3,6, every --eval_every epochs and
    at the end (diagnostics.csv, one row per evaluation point and split);
  * gradient norms of the data / boundary / physics terms on the same network parameters, on a fixed
    batch (grad_diag.csv), including the check that the physics term adds exactly zero gradient;
  * final diagnostics on the reloaded final.pt (a frozen checkpoint), on fixed samples;
  * run.json with every argument, the differences from the reference run.json, code revision,
    script and data / checkpoint hashes, environment; status.json; command.txt.
Nothing is overwritten: the output directory must not exist or must be empty.

Usage: see run_pe_plan_step1a.sh.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402
from data_utils import (SparseDarcyDataset, boundary_indices, compute_train_u_scale,  # noqa: E402
                        write_json)

ALLOWED_DIFFERENCES = {"output_dir", "w_pde", "overwrite", "device", "gpu", "num_workers"}
STEP_1A = {"method": "pet", "w_pde": 0.0, "exclude_jump_cells": False, "f_init": 0.936, "seed": 0}


def make_parser():
    p = dp.make_parser()
    p.add_argument("--plan_step", default="", help="label stored in run.json; '1A' / '1B' enforce their constraints")
    p.add_argument("--config_name", default="")
    p.add_argument("--freeze_f", action="store_true",
                   help="f is NOT trained: requires_grad False, checked unchanged; estimation unavailable")
    p.add_argument("--reference_run_json", default="",
                   help="run.json of the reference run; arguments are compared, differences recorded")
    p.add_argument("--no_reference_check", action="store_true", help="smoke tests only")
    p.add_argument("--diag_train_n", type=int, default=128, help="fixed training subset for train metrics")
    p.add_argument("--diag_grad_n", type=int, default=4, help="fixed batch (first n training fields) for gradients")
    return p


def load_reference(args) -> dict | None:
    if args.no_reference_check:
        return None
    if not args.reference_run_json:
        raise SystemExit("--reference_run_json is required (or --no_reference_check for smoke tests)")
    return json.loads(Path(args.reference_run_json).read_text(encoding="utf-8"))


def compare_with_reference(args, ref: dict) -> dict:
    ref_args, cur = ref["args"], vars(args)
    diffs, bad = {}, []
    for k, rv in ref_args.items():
        if k not in cur:
            diffs[k] = {"reference": rv, "this_run": "<absent>"}
            bad.append(k)
        elif cur[k] != rv:
            diffs[k] = {"reference": rv, "this_run": cur[k]}
            if k not in ALLOWED_DIFFERENCES and k not in ("data_path", "init_checkpoint"):
                bad.append(k)
    new_args = sorted(k for k in cur if k not in ref_args)
    if bad:
        raise SystemExit(f"arguments differ from the reference run.json and are not allowed to: {bad}\n"
                         f"{json.dumps({k: diffs[k] for k in bad}, indent=1)}")
    return {"differences": diffs, "arguments_not_in_reference": new_args,
            "reference_file": str(args.reference_run_json)}


STEP_1B_WEIGHTS = (1e-5, 1e-4, 1e-3, 1e-2)


def enforce_step(args) -> None:
    if args.plan_step == "1B":
        # Step 1B: same restart as 1A, f trainable from 0.936, physics weight from the approved list.
        for key, want in {"method": "pet", "exclude_jump_cells": False, "f_init": 0.936, "seed": 0, "lr": 5e-5,
                          "lr_f": 0.005, "epochs": 60}.items():
            if getattr(args, key) != want:
                raise SystemExit(f"Step 1B requires --{key} {want}, got {getattr(args, key)}")
        if args.freeze_f:
            raise SystemExit("Step 1B requires trainable f (no --freeze_f)")
        if args.w_pde not in STEP_1B_WEIGHTS:
            raise SystemExit(f"Step 1B --w_pde must be one of {STEP_1B_WEIGHTS}, got {args.w_pde}")
        return
    if args.plan_step != "1A":
        return
    for key, want in STEP_1A.items():
        if getattr(args, key) != want:
            raise SystemExit(f"Step 1A requires --{key} {want}, got {getattr(args, key)}")
    if not args.freeze_f:
        raise SystemExit("Step 1A requires --freeze_f")
    if args.lr != 5e-5:
        raise SystemExit("Step 1A must not change the network learning rate (5e-5)")


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def flat_state(model) -> torch.Tensor:
    return torch.cat([v.detach().float().reshape(-1).cpu() for v in model.state_dict().values()
                      if v.dtype.is_floating_point])


def main() -> None:
    args = make_parser().parse_args()
    if args.overwrite:
        raise SystemExit("--overwrite is not supported: runs never overwrite")
    if args.method != "pet":
        raise SystemExit("darcy_pe_v2.py (Step 1A) supports --method pet only")
    if args.amp:
        raise SystemExit("--amp is not supported here (reference runs are fp32)")
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output_dir exists and is not empty: {out}  (no overwriting; move or rename it)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")
    status = {"state": "running", "epoch": 0}
    write_json(out / "status.json", status)
    try:
        run(args, out, status)
    except BaseException as exc:  # noqa: BLE001
        write_json(out / "status.json", {"state": "failed", "error": repr(exc),
                                         "traceback": traceback.format_exc(), "at": time.strftime("%F %T")})
        raise


def run(args, out: Path, status: dict) -> None:
    enforce_step(args)
    ref = load_reference(args)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(args.gpu)
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = args.allow_tf32
    dp.seed_everything(args.seed)
    ckpt = dp.adopt_checkpoint_architecture(args)
    if ckpt is None:
        raise SystemExit("--init_checkpoint is required: Step 1A continues the pretrained data-stage network")
    cmp_ref = compare_with_reference(args, ref) if ref is not None else None
    u_scale = compute_train_u_scale(args.data_path, args.resolution)
    if ckpt.get("u_scale") is not None and abs(float(ckpt["u_scale"]) - u_scale) > 1e-6 * u_scale:
        raise RuntimeError(f"u_scale mismatch: checkpoint {ckpt['u_scale']} vs data {u_scale}")
    if ref is not None:  # never silently substitute a checkpoint
        ri = ref["init_info"]
        same = (ckpt.get("epoch") == ri["epoch"]
                and abs(float(ckpt.get("best_metric")) - float(ri["best_metric"])) < 1e-12
                and abs(float(ckpt["u_scale"]) - float(ri["u_scale"])) < 1e-12)
        if not same:
            raise RuntimeError("checkpoint epoch / best_metric / u_scale differ from the reference run.json: "
                               f"{ckpt.get('epoch')}, {ckpt.get('best_metric')}, {ckpt.get('u_scale')} vs {ri}")

    ds = {s: SparseDarcyDataset(args.data_path, s, args.resolution, args.n_obs, args.sensor_seed, u_scale)
          for s in ("train", "val", "test")}
    train_ds = ds["train"] if args.train_limit <= 0 else Subset(ds["train"], range(args.train_limit))
    g = torch.Generator().manual_seed(args.seed)
    kw = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda",
          "persistent_workers": args.num_workers > 0}
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g, **kw)

    coords = torch.from_numpy(ds["train"].coords).to(device)
    obs_idx = torch.from_numpy(ds["train"].obs_idx).to(device)
    sparse_idx = torch.cat([obs_idx, boundary_indices(args.resolution, device)])

    model = dp.build_model(args).to(device)
    init_info = dp.load_weights(model, ckpt)
    if init_info["missing"] or init_info["unexpected"]:
        raise RuntimeError(f"PET must load with no missing / unexpected keys: {init_info}")
    fparam = dp.FParam(args.f_init).to(device)
    f_fixed = float(fparam())
    log_f0 = fparam.log_f.detach().clone()
    if args.freeze_f:
        fparam.requires_grad_(False)
    state0 = flat_state(model)
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    ref_f = {split: dp.reference_f(ds[split], device) for split in ("train", "val")}
    n_val, n_test = len(ds["val"]), len(ds["test"])
    n_sub = min(args.diag_train_n, len(ds["train"]))
    idx_train_sub = list(range(n_sub))
    lim = args.val_limit if args.val_limit > 0 else None   # smoke tests only; production uses all
    idx_val, idx_test = list(range(min(n_val, lim or n_val))), list(range(min(n_test, lim or n_test)))
    n_train_full = len(ds["train"]) if args.train_limit <= 0 else min(args.train_limit, len(ds["train"]))
    idx_grad = list(range(min(args.diag_grad_n, len(ds["train"]))))
    exp_cells = (args.resolution - 2) ** 2

    record = {
        "plan_step": args.plan_step, "config_name": args.config_name, "method": args.method,
        "seed": args.seed, "script": "darcy_pe_v2.py", "command": " ".join(sys.argv),
        "parameter_estimation": {"available": not args.freeze_f,
                                 "note": ("f frozen at f_init; any f value in this run is the fixed input, "
                                          "not an estimate" if args.freeze_f else "f trainable")},
        "f_fixed_value": f_fixed if args.freeze_f else None, "f_nominal": args.f_true,
        "f_reference_discrete_true_fields": ref_f,
        "init_checkpoint": args.init_checkpoint, "init_checkpoint_sha256": pc.sha256_file(args.init_checkpoint),
        "init_info": init_info, "data_path": args.data_path, "data_sha256": pc.sha256_file(args.data_path),
        "u_scale": u_scale, "sizes": {"train": len(ds["train"]), "val": n_val, "test": n_test},
        "sensor_seed": args.sensor_seed, "n_obs": args.n_obs,
        "obs_idx_sha256": __import__("hashlib").sha256(ds["train"].obs_idx.tobytes()).hexdigest(),
        "diagnostic_samples": {"train_subset": f"train[0:{n_sub}]", "val": f"val[0:{len(idx_val)}]",
                               "test": "test (final only)", "gradient_batch": f"train{idx_grad}"},
        "interior_cells_per_sample": exp_cells, "trainable_network_parameters": n_train_params,
        "trainable_f": not args.freeze_f,
        "comparison_with_reference_run_json": cmp_ref,
        "rng_note": ("Evaluations run inside torch.random.fork_rng and use no DataLoader, so the training "
                     "random stream is that of an evaluation-free run. The reference run evaluated through "
                     "DataLoaders every 5 epochs, which consumed global RNG there; dropout masks can differ "
                     "from the reference after the first evaluation. Batch order is unchanged (own generator)."),
        "units": pc.UNITS, "git": pc.git_info(HERE), "environment": pc.env_info(device),
        "script_sha256": pc.script_hashes([HERE / "darcy_pe_v2.py", HERE / "pe_plan_common.py",
                                           HERE / "darcy_pe.py"]),
        "args": vars(args),
    }
    write_json(out / "run.json", record)
    print("RUN " + json.dumps({k: record[k] for k in ("plan_step", "config_name", "f_fixed_value",
                                                       "trainable_network_parameters", "init_checkpoint_sha256")}),
          flush=True)

    optimizer = torch.optim.AdamW(
        [{"params": list(model.parameters()), "lr": args.lr, "weight_decay": args.weight_decay},
         {"params": list(fparam.parameters()), "lr": args.lr_f, "weight_decay": 0.0}],
        betas=(args.beta1, args.beta2))
    per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total = max(1, args.epochs * per_epoch)
    warm = max(1, int(args.warmup_frac * total))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        pr = (step - warm) / max(total - warm, 1)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * pr))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    eval_epochs = {0, 1, 3, 6, args.epochs} | {e for e in range(1, args.epochs + 1) if e % args.eval_every == 0}
    eval_epochs = sorted(e for e in eval_epochs if e <= args.epochs)
    diag_rows: list[dict] = []
    grad_rows: list[dict] = []
    eval_seconds = [0.0]
    fork_devices = [args.gpu] if device.type == "cuda" else []

    def measure(epoch: int, update: int, mdl) -> None:
        t0 = time.perf_counter()
        f_now = float(fparam())
        with torch.random.fork_rng(devices=fork_devices):
            for split, d, idx in (("val", ds["val"], idx_val), ("train_subset", ds["train"], idx_train_sub)):
                row = pc.evaluate_set(args, mdl, f_now, d, idx, coords, obs_idx, u_scale, device,
                                      args.eval_batch_size)
                row = {"epoch": epoch, "update": update, "split": split, **row}
                pc.finite_or_raise(row, f"diagnostics[{epoch},{split}]")
                diag_rows.append(row)
            gd = pc.gradient_diagnostics(args, mdl, fparam, ds["train"], idx_grad, coords, sparse_idx, u_scale, device)
            gd_flat = {k: v for k, v in gd.items() if not isinstance(v, (dict, list))}
            gd_flat = {"epoch": epoch, "update": update, **gd_flat, **{f"w_{k}": v for k, v in gd["weights"].items()}}
            pc.finite_or_raise(gd_flat, f"grad_diag[{epoch}]")
            grad_rows.append(gd_flat)
        if args.freeze_f and gd["grad_norm_pde_weighted"] != 0.0 and args.w_pde == 0.0:
            raise RuntimeError(f"physics term has non-zero weighted gradient with w_pde=0: {gd['grad_norm_pde_weighted']}")
        if args.w_pde == 0.0 and gd["max_abs_grad_diff_total_vs_data_bc"] != 0.0:
            raise RuntimeError("total gradient differs from data+bc gradient although w_pde=0: "
                               f"{gd['max_abs_grad_diff_total_vs_data_bc']}")
        write_rows(out / "diagnostics.csv", diag_rows)
        write_rows(out / "grad_diag.csv", grad_rows)
        eval_seconds[0] += time.perf_counter() - t0
        v = [r for r in diag_rows if r["epoch"] == epoch and r["split"] == "val"][-1]
        print(f"  eval epoch {epoch:3d}: val rel L2 {v['pressure_rel_l2']:.5f}  mean_Lu_all {v['mean_Lu_all']:.5f}  "
              f"|g_pde,w| {gd['grad_norm_pde_weighted']:.3e}  |g_data,w| {gd['grad_norm_data_weighted']:.3e}", flush=True)

    fh = (out / "f_history.csv").open("w", newline="", encoding="utf-8")
    fw = csv.writer(fh)
    fw.writerow(["update", "epoch", "f_value", "f_is_estimate", "lr_net", "lr_f", "data_loss_normalized",
                 "bc_loss_physical", "pde_loss_physical", "grad_norm_preclip", "mean_residual_train_window",
                 "f_ls_batch_train_window"])
    fw.writerow([0, 0, f_fixed, not args.freeze_f, 0, 0, "", "", "", "", "", ""])
    hist_rows: list[dict] = []

    print("epoch 0 measurements (before any update)", flush=True)
    measure(0, 0, model)

    update = 0
    t_start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    acc = dict.fromkeys(("data", "pde", "bc", "mean_r", "f_ls", "gn", "ngn", "k"), 0.0)
    f_unchanged = True
    for epoch in range(1, args.epochs + 1):
        te = time.perf_counter()
        sums, nb, gsum, gcount = np.zeros(3), 0, 0.0, 0
        model.train()
        for bi, batch in enumerate(train_loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            boundary = (bi + 1) % args.grad_accum == 0 or bi + 1 == len(train_loader)
            with_pde = update % args.pde_every == 0
            d, p, b, st = dp.losses(args, model, fparam, batch, coords, sparse_idx, u_scale, with_pde)
            loss = args.w_data * d + args.w_bc * b + args.w_pde * p
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {bi}: {float(loss)}")
            (loss / args.grad_accum).backward()
            sums += [float(d), float(p), float(b)]
            nb += 1
            acc["data"] += float(d); acc["pde"] += float(p); acc["bc"] += float(b); acc["k"] += 1
            if with_pde:
                acc["mean_r"] += st["mean_r"]; acc["f_ls"] += st["f_ls_batch"]
            if boundary:
                gn = torch.nn.utils.clip_grad_norm_(list(model.parameters()), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                sched.step()
                update += 1
                acc["gn"] += float(gn); acc["ngn"] += 1; gsum += float(gn); gcount += 1
                if update % args.log_every == 0 or update == total:
                    k = max(acc["k"], 1)
                    fw.writerow([update, epoch, float(fparam()), not args.freeze_f, sched.get_last_lr()[0],
                                 sched.get_last_lr()[1], acc["data"] / k, acc["bc"] / k, acc["pde"] / k,
                                 acc["gn"] / max(acc["ngn"], 1), acc["mean_r"] / k, acc["f_ls"] / k])
                    fh.flush()
                    acc = dict.fromkeys(acc, 0.0)
                if args.max_updates and update >= args.max_updates:
                    break
        if args.freeze_f:
            same = bool(torch.equal(fparam.log_f.detach(), log_f0))
            f_unchanged = f_unchanged and same
            if not same:
                raise RuntimeError(f"f changed although frozen (epoch {epoch}): {float(fparam())} vs {f_fixed}")
        row = {"epoch": epoch, "update": update, "f_value": float(fparam()),
               "lr_net": sched.get_last_lr()[0], "lr_f": sched.get_last_lr()[1],
               "data_loss_normalized_raw": sums[0] / nb, "bc_loss_physical_raw": sums[2] / nb,
               "pde_loss_physical_raw": sums[1] / nb,
               "data_loss_weighted": args.w_data * sums[0] / nb, "bc_loss_weighted": args.w_bc * sums[2] / nb,
               "pde_loss_weighted": args.w_pde * sums[1] / nb,
               "grad_norm_preclip_mean": gsum / max(gcount, 1), "seconds": time.perf_counter() - te}
        pc.finite_or_raise(row, f"history[{epoch}]")
        hist_rows.append(row)
        write_rows(out / "history.csv", hist_rows)
        write_json(out / "status.json", {"state": "running", "epoch": epoch, "update": update,
                                         "at": time.strftime("%F %T")})
        print(f"epoch {epoch:3d}  f {row['f_value']:.5f} (frozen)  data {row['data_loss_normalized_raw']:.3e}  "
              f"bc {row['bc_loss_physical_raw']:.3e}  pde_raw {row['pde_loss_physical_raw']:.3e}  "
              f"|g| {row['grad_norm_preclip_mean']:.3e}  ({row['seconds']:.0f}s)", flush=True)
        if epoch in eval_epochs:
            measure(epoch, update, model)
        if args.max_updates and update >= args.max_updates:
            break
    fh.close()
    train_seconds = time.perf_counter() - t_start

    # ---- final diagnostics on the reloaded, frozen checkpoint ------------------------------------
    final_path = out / "final.pt"
    torch.save({"model": model.state_dict(), "log_f": fparam.log_f.detach().cpu(), "f_value": float(fparam()),
                "f_is_estimate": not args.freeze_f, "u_scale": u_scale, "args": vars(args)}, final_path)
    frozen = dp.build_model(args).to(device)
    frozen.load_state_dict(torch.load(final_path, map_location=device, weights_only=False)["model"])
    same_weights = all(torch.equal(a_, b_) for a_, b_ in zip(model.state_dict().values(), frozen.state_dict().values()))
    f_final = float(fparam())
    shift = float((flat_state(frozen) - state0).norm() / state0.norm())
    final = {}
    with torch.random.fork_rng(devices=fork_devices):
        for name, d, idx in (("val", ds["val"], idx_val), ("test", ds["test"], idx_test),
                             ("train_subset", ds["train"], idx_train_sub),
                             ("train_full", ds["train"], list(range(n_train_full)))):
            final[name] = pc.evaluate_set(args, frozen, f_final, d, idx, coords, obs_idx, u_scale, device,
                                          args.eval_batch_size)
    pc.finite_or_raise(final, "final")
    final_val_logged = [r for r in diag_rows if r["split"] == "val"][-1]
    result = {
        "plan_step": args.plan_step, "config_name": args.config_name, "method": args.method, "seed": args.seed,
        "status": "complete", "updates": update, "epochs_run": len(hist_rows),
        "parameter_estimation": {
            "available": not args.freeze_f,
            "f_value": f_final, "f_fixed_initial_value": f_fixed,
            "f_bitwise_unchanged": bool(f_unchanged) if args.freeze_f else None,
            "abs_diff_vs_nominal_f1": abs(f_final - args.f_true),
            "pct_diff_vs_nominal_f1": 100 * abs(f_final - args.f_true) / args.f_true,
            "note": ("fixed input, NOT an estimate" if args.freeze_f else "estimate"),
        },
        "final_checkpoint_diagnostics_computed": final,
        "final_checkpoint_equals_memory_weights": bool(same_weights),
        "logged_val_at_last_eval_epoch": {k: final_val_logged[k] for k in
                                          ("epoch", "pressure_rel_l2", "pressure_unobserved_rel_l2")},
        "network_relative_weight_shift_vs_pretrained_computed": shift,
        "zero_physics_gradient_check": {
            "w_pde": args.w_pde,
            "max_over_evaluations_of_max_abs_grad_diff_total_vs_data_bc":
                max(r["max_abs_grad_diff_total_vs_data_bc"] for r in grad_rows),
            "max_over_evaluations_of_weighted_physics_grad_norm":
                max(r["grad_norm_pde_weighted"] for r in grad_rows),
            "n_evaluations": len(grad_rows)},
        "evaluation_epochs": eval_epochs,
        "train_seconds_including_evals": train_seconds, "eval_seconds": eval_seconds[0],
        "peak_memory_gb": (torch.cuda.max_memory_allocated(args.gpu) / 1e9 if device.type == "cuda" else None),
        "f_reference_discrete_true_fields": ref_f,
        "labels": {"final_checkpoint_diagnostics_computed": "computed post-hoc on the reloaded final.pt, fixed samples",
                   "history.csv / f_history.csv": "training-window averages (moving), not frozen-checkpoint values"},
    }
    pc.finite_or_raise(result, "result")
    write_json(out / "result.json", result)
    write_json(out / "status.json", {"state": "complete", "at": time.strftime("%F %T"), "updates": update})
    print("RESULT " + json.dumps({"status": "complete", "updates": update,
                                  "val_rel_l2": final["val"]["pressure_rel_l2"],
                                  "f_bitwise_unchanged": result["parameter_estimation"]["f_bitwise_unchanged"]}), flush=True)


if __name__ == "__main__":
    main()

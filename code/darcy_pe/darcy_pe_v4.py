#!/usr/bin/env python3
"""Darcy runs for the PE-RPET plan (Claude_PE_RPET.md), version 4. Step 3: zero-mean equation correction.

NEW file (darcy_pe_v3.py and everything else is untouched). It is darcy_pe_v3.py with exactly one scientific change,
switched on by --zero_mean_equation_correction: the learned equation correction is replaced, in the physics residual
AND in its penalty, by delta_c = delta - sum(w delta)/sum(w), computed per sample over the complete interior grid with
the exact physics-loss weights w (pe_plan_step3.center_delta; gradients pass through the mean; empty masks raise).

Step 3 protocol = the Step 2 full R-PET (both corrections) protocol: --method rpet (no --no_* flag), --exclude_jump_cells,
--w_pde 0.01, w_delta_reg 1e-4, f trainable, f_init 0.936 or 2.0, seed 0, 60 epochs, lr 5e-5, lr_f 0.005, the same
pretrained PET checkpoint (sha256 must equal Step 1A's), the same data / sensors / splits. --control_run_json is the
completed Step 2 full R-PET run.json of the same start: every argument must equal it except the allowed set below, and
the checkpoint, data, sensor, backbone and correction-initialisation hashes and the initial prediction hash must equal
the control's. Without --zero_mean_equation_correction (plan step 3 refuses it) the code path is the Step 2 one.

Everything darcy_pe_v3.py records is still recorded; in addition raw and centered correction statistics, the maximum
per-sample weighted mean, residuals before / after for both, the source implied by the pressure field and by the true
pressure, parameter errors, gradient diagnostics with the applied correction. Nothing is overwritten.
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
import darcy_pe_v2 as v2  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import pe_plan_step2 as p2  # noqa: E402
import pe_plan_step3 as p3  # noqa: E402
import darcy_pe_v3 as v3  # noqa: E402
from data_utils import (SparseDarcyDataset, boundary_indices, compute_train_u_scale,  # noqa: E402
                        write_json)

ALLOWED_DIFFERENCES = v3.ALLOWED_DIFFERENCES
STEP_2_STARTS = v3.STEP_2_STARTS
# arguments that may differ from the Step 2 full R-PET control run.json (everything else must be equal)
CONTROL_ALLOWED = {"output_dir", "overwrite", "device", "gpu", "num_workers", "data_path", "init_checkpoint",
                   "plan_step", "config_name", "control_run_json", "zero_mean_equation_correction"}


def make_parser():
    p = v3.make_parser()
    p.add_argument("--zero_mean_equation_correction", action="store_true",
                   help="Step 3: center the equation correction per sample with the physics-loss weights")
    p.add_argument("--control_run_json", default="",
                   help="Step 2 full R-PET run.json (same start): matched-configuration check")
    return p


compare_with_reference = v3.compare_with_reference


def enforce_step(args) -> None:
    if args.plan_step != "3":
        return  # unit tests / smoke runs only; production runs use --plan_step 3
    must = {"exclude_jump_cells": True, "w_pde": 0.01, "seed": 0, "lr": 5e-5, "lr_f": 0.005, "epochs": 60,
            "beta_residual_attn": 0.1, "w_delta_reg": 1e-4, "freeze_f": False, "freeze_network": False,
            "alternate": False, "method": "rpet", "no_attention_correction": False,
            "no_equation_correction": False, "zero_mean_equation_correction": True}
    for key, want in must.items():
        if getattr(args, key) != want:
            raise SystemExit(f"Step 3 requires --{key} {want}, got {getattr(args, key)}")
    if args.f_init not in STEP_2_STARTS:
        raise SystemExit(f"Step 3 --f_init must be one of {STEP_2_STARTS}, got {args.f_init}")
    if not args.config_name:
        raise SystemExit("Step 3 requires --config_name")
    if not args.control_run_json:
        raise SystemExit("Step 3 requires --control_run_json (the Step 2 full R-PET run.json of the same start)")


def check_control(args, ctrl: dict) -> dict:
    """Arguments of this run versus the completed Step 2 full R-PET control. Raises on any disallowed difference."""
    ca, cur = ctrl["args"], vars(args)
    diffs, bad = {}, []
    for k in sorted(set(ca) | set(cur)):
        if k not in ca:
            diffs[k] = {"control": "<absent>", "this_run": cur[k]}
            if k not in ("zero_mean_equation_correction", "control_run_json"):
                bad.append(k)
        elif k not in cur:
            diffs[k] = {"control": ca[k], "this_run": "<absent>"}
            bad.append(k)
        elif ca[k] != cur[k]:
            diffs[k] = {"control": ca[k], "this_run": cur[k]}
            if k not in CONTROL_ALLOWED:
                bad.append(k)
    if ctrl.get("variant") != "rpet_AE_full":
        bad.append("variant")
    if bad:
        raise SystemExit("this run is not matched to the Step 2 full R-PET control (stop and report):\n"
                         + json.dumps({k: diffs.get(k, ctrl.get(k)) for k in bad}, indent=1))
    return {"control_file": str(args.control_run_json), "differences": diffs,
            "control_variant": ctrl.get("variant"), "control_git_commit": (ctrl.get("git") or {}).get("commit")}


def variant_name(args) -> str:
    a, e = p2.want_modules(args)
    if getattr(args, "zero_mean_equation_correction", False) and (a, e) == (True, True):
        return "rpet_AE_zeromean"
    return {(False, False): "pet_neither", (True, False): "rpet_A_attention_only",
            (False, True): "rpet_E_equation_only", (True, True): "rpet_AE_full"}[(a, e)]


def main() -> None:
    args = make_parser().parse_args()
    if args.overwrite:
        raise SystemExit("--overwrite is not supported: runs never overwrite")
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
    ref = v2.load_reference(args)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(args.gpu)
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = args.allow_tf32
    fork_devices = [args.gpu] if device.type == "cuda" else []
    dp.seed_everything(args.seed)
    ckpt = dp.adopt_checkpoint_architecture(args)
    if ckpt is None:
        raise SystemExit("--init_checkpoint is required")
    ckpt_sha = pc.sha256_file(args.init_checkpoint)
    if args.step1a_run_json:
        s1a = json.loads(Path(args.step1a_run_json).read_text(encoding="utf-8"))
        if s1a.get("init_checkpoint_sha256") != ckpt_sha:
            raise RuntimeError(f"checkpoint sha256 {ckpt_sha} differs from Step 1A's {s1a.get('init_checkpoint_sha256')}")
    elif args.plan_step == "3":
        raise SystemExit("--step1a_run_json is required for --plan_step 3")
    ctrl, cmp_ctrl = None, None
    if args.control_run_json:
        ctrl = json.loads(Path(args.control_run_json).read_text(encoding="utf-8"))
        cmp_ctrl = check_control(args, ctrl)
        if ctrl.get("init_checkpoint_sha256") != ckpt_sha:
            raise RuntimeError(f"checkpoint sha256 {ckpt_sha} differs from the control's {ctrl.get('init_checkpoint_sha256')}")
    center = bool(args.zero_mean_equation_correction)
    cmp_ref = compare_with_reference(args, ref) if ref is not None else None
    u_scale = compute_train_u_scale(args.data_path, args.resolution)
    if ckpt.get("u_scale") is not None and abs(float(ckpt["u_scale"]) - u_scale) > 1e-6 * u_scale:
        raise RuntimeError(f"u_scale mismatch: checkpoint {ckpt['u_scale']} vs data {u_scale}")
    ref_ckpt_note = None
    if ref is not None:
        ri = ref["init_info"]
        same = (ckpt.get("epoch") == ri["epoch"] and abs(float(ckpt.get("best_metric")) - float(ri["best_metric"])) < 1e-12
                and abs(float(ckpt["u_scale"]) - float(ri["u_scale"])) < 1e-12)
        if args.method == "pet" and not same:
            raise RuntimeError("PET checkpoint epoch / best_metric / u_scale differ from the PET reference run.json: "
                               f"{ckpt.get('epoch')}, {ckpt.get('best_metric')}, {ckpt.get('u_scale')} vs {ri}")
        if abs(float(ckpt["u_scale"]) - float(ri["u_scale"])) > 1e-12:
            raise RuntimeError("u_scale differs from the reference run.json")
        ref_ckpt_note = {"reference_run_init_checkpoint": ref["args"].get("init_checkpoint"),
                         "reference_run_init_info": ri, "this_run_init_checkpoint": args.init_checkpoint,
                         "same_checkpoint_as_reference": bool(same)}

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

    # ---- model: built and initialised without touching the global random stream -------------------
    with torch.random.fork_rng(devices=fork_devices):
        model = dp.build_model(args)
    p2.reinit_correction(model, args.seed, fork_devices)
    model = model.to(device)
    init_info = dp.load_weights(model, ckpt)
    sd, ck = model.state_dict(), ckpt["model"]
    expected_missing = sorted(k for k in sd if k.startswith((p2.ATT, p2.EQ)))
    if sorted(init_info["missing"]) != expected_missing or init_info["unexpected"]:
        raise RuntimeError("checkpoint load: missing keys must be exactly the new correction modules and nothing "
                           f"unexpected: missing {init_info['missing']} expected {expected_missing} "
                           f"unexpected {init_info['unexpected']}")
    n_equal = sum(bool(torch.equal(sd[k].cpu(), v.cpu())) for k, v in ck.items())
    if n_equal != len(ck):
        raise RuntimeError(f"backbone tensors differ from the checkpoint: {len(ck) - n_equal} of {len(ck)}")
    modules = p2.module_report(model, args)
    fp = p2.correction_fingerprint(model)
    bb_hash = p2.backbone_hash(model)
    norms_init = p2.correction_norms(model)
    a_pet = argparse_copy(args, method="pet")
    with torch.random.fork_rng(devices=fork_devices):
        ref_pet = dp.build_model(a_pet).to(device)
    ref_pet.load_state_dict(ck, strict=True)
    pet_params = sum(p.numel() for p in ref_pet.parameters())
    if modules["params_backbone"] != pet_params:
        raise RuntimeError(f"backbone parameter count {modules['params_backbone']} != plain PET {pet_params}")
    idx_eq = list(range(min(2, len(ds["val"]))))
    equiv, _ = p2.init_equivalence(args, model, ref_pet, ds["val"], idx_eq, coords, device)
    if equiv["max_abs_diff_vs_plain_pet_normalized"] > equiv["tolerance_used_for_stop"]:
        raise RuntimeError(f"initial predictions differ from plain PET with the same backbone: {equiv}")
    del ref_pet
    if device.type == "cuda":
        torch.cuda.empty_cache()
    att_init = p2.attention_effect(model, ds["val"], idx_eq, coords, args, device)
    ctrl_match = None if ctrl is None else {
        "data_sha256": pc.sha256_file(args.data_path) == ctrl.get("data_sha256"),
        "obs_idx_sha256": __import__("hashlib").sha256(ds["train"].obs_idx.tobytes()).hexdigest() == ctrl.get("obs_idx_sha256"),
        "backbone_sha256_at_init": bb_hash == ctrl.get("backbone_sha256_at_init"),
        "correction_init_fingerprints": fp == ctrl.get("correction_init_fingerprints_sha256"),
        "init_prediction_sha256": equiv["prediction_sha256"] == (ctrl.get("init_equivalence_with_plain_pet") or {}).get("prediction_sha256"),
        "trainable_parameters_incl_f": None,  # filled below
    }

    fparam = dp.FParam(args.f_init).to(device)
    f_init_value = float(fparam())
    state0 = v2.flat_state(model)
    n_train_params = sum(p.numel() for p in list(model.parameters()) + list(fparam.parameters()) if p.requires_grad)
    if ctrl_match is not None:
        ctrl_match["trainable_parameters_incl_f"] = n_train_params == ctrl.get("trainable_parameters_incl_f")
    if ctrl_match is not None and not all(ctrl_match.values()):
        raise RuntimeError(f"not matched to the Step 2 control: {ctrl_match}")
    ref_f = {split: dp.reference_f(ds[split], device) for split in ("train", "val")}
    n_val, n_test = len(ds["val"]), len(ds["test"])
    n_sub = min(args.diag_train_n, len(ds["train"]))
    idx_train_sub = list(range(n_sub))
    lim = args.val_limit if args.val_limit > 0 else None
    idx_val, idx_test = list(range(min(n_val, lim or n_val))), list(range(min(n_test, lim or n_test)))
    n_train_full = len(ds["train"]) if args.train_limit <= 0 else min(args.train_limit, len(ds["train"]))
    idx_grad = list(range(min(args.diag_grad_n, len(ds["train"]))))
    has_eq = model.equation_correction is not None

    record = {
        "plan_step": args.plan_step, "config_name": args.config_name, "method": args.method,
        "variant": variant_name(args), "seed": args.seed, "script": "darcy_pe_v4.py", "command": " ".join(sys.argv),
        "parameter_estimation": {"available": True, "note": "f trainable"},
        "f_init": f_init_value, "f_nominal": args.f_true, "f_reference_discrete_true_fields": ref_f,
        "init_checkpoint": args.init_checkpoint, "init_checkpoint_sha256": ckpt_sha,
        "init_info": init_info, "data_path": args.data_path, "data_sha256": pc.sha256_file(args.data_path),
        "u_scale": u_scale, "sizes": {"train": len(ds["train"]), "val": n_val, "test": n_test},
        "sensor_seed": args.sensor_seed, "n_obs": args.n_obs,
        "obs_idx_sha256": __import__("hashlib").sha256(ds["train"].obs_idx.tobytes()).hexdigest(),
        "diagnostic_samples": {"train_subset": f"train[0:{n_sub}]", "val": f"val[0:{len(idx_val)}]",
                               "test": "test (final only)", "gradient_batch": f"train{idx_grad}",
                               "init_equivalence": f"val{idx_eq}"},
        "modules": modules, "correction_init_fingerprints_sha256": fp, "backbone_sha256_at_init": bb_hash,
        "correction_param_norms_at_init": norms_init,
        "init_equivalence_with_plain_pet": equiv,
        "backbone_tensors_equal_checkpoint": {"checked": len(ck), "equal": n_equal},
        "missing_keys_filled_by_fresh_init": init_info["missing"],
        "attention_effect_at_init": att_init,
        "trainable_parameters_incl_f": n_train_params, "trainable_f": True,
        "comparison_with_reference_run_json": cmp_ref, "reference_checkpoint_note": ref_ckpt_note,
        "zero_mean_equation_correction": center,
        "centering_definition": ("delta_c = delta - sum(w*delta)/sum(w) per sample over the complete interior grid with "
                                 "the physics-loss weights w (non-jump cells); mean not detached; delta_c in the residual "
                                 "and in the penalty; empty mask raises; no centering across samples or query chunks"),
        "control_run_json": args.control_run_json, "comparison_with_step2_control": cmp_ctrl,
        "matched_to_step2_control": ctrl_match,
        "rng_note": ("Model built inside torch.random.fork_rng; correction modules initialised in their own seeded forks; "
                     "the global stream seen by training is therefore the same in all four variants. The saved nojump "
                     "reference runs evaluated through DataLoaders every 5 epochs (consuming global RNG) and built the "
                     "model on the global stream, so their dropout masks differ from these runs. Batch order is "
                     "unchanged (own generator)."),
        "units": pc.UNITS, "git": pc.git_info(HERE), "environment": pc.env_info(device),
        "script_sha256": pc.script_hashes([HERE / "darcy_pe_v4.py", HERE / "pe_plan_step3.py", HERE / "darcy_pe_v3.py", HERE / "pe_plan_step2.py",
                                           HERE / "pe_plan_common.py", HERE / "darcy_pe_v2.py", HERE / "darcy_pe.py"]),
        "args": vars(args),
    }
    write_json(out / "run.json", record)
    print("RUN " + json.dumps({k: record[k] for k in ("plan_step", "config_name", "variant", "f_init",
                                                       "trainable_parameters_incl_f", "init_checkpoint_sha256")}),
          flush=True)
    print("MODULES " + json.dumps(modules), flush=True)
    print("INIT-EQUIVALENCE " + json.dumps(equiv), flush=True)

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

    def measure(epoch: int, update: int, mdl) -> None:
        t0 = time.perf_counter()
        f_now = float(fparam())
        with torch.random.fork_rng(devices=fork_devices):
            for split, d, idx in (("val", ds["val"], idx_val), ("train_subset", ds["train"], idx_train_sub)):
                row = p3.evaluate_set3(args, mdl, f_now, d, idx, coords, obs_idx, u_scale, device, args.eval_batch_size, center)
                row = {"epoch": epoch, "update": update, "split": split, **row}
                pc.finite_or_raise(row, f"diagnostics[{epoch},{split}]")
                diag_rows.append(row)
            gd = p3.gradient_diagnostics3(args, mdl, fparam, ds["train"], idx_grad, coords, sparse_idx, u_scale, device, center)
            ae = p2.attention_effect(mdl, ds["val"], idx_eq, coords, args, device)
            gd_flat = {k: v for k, v in gd.items() if not isinstance(v, (dict, list))}
            gd_flat = {"epoch": epoch, "update": update, "f_used": f_now, **gd_flat,
                       "attention_effect_rel_l2_change": None if ae is None else ae["relative_l2_change"],
                       "attention_effect_max_abs_change": None if ae is None else ae["max_abs_change_normalized"],
                       **{f"param_norm_{k}": v for k, v in p2.correction_norms(mdl).items()}}
            pc.finite_or_raise(gd_flat, f"grad_diag[{epoch}]")
            grad_rows.append(gd_flat)
        v2.write_rows(out / "diagnostics.csv", diag_rows)
        v2.write_rows(out / "grad_diag.csv", grad_rows)
        eval_seconds[0] += time.perf_counter() - t0
        v = [r for r in diag_rows if r["epoch"] == epoch and r["split"] == "val"][-1]
        cm = v.get("correction_mean_active")
        print(f"  eval epoch {epoch:3d}: val rel L2 {v['pressure_rel_l2']:.5f}  f {f_now:.5f}  field-implied f "
              f"{v['field_implied_f_active']:.5f}  corr mean {('n/a' if cm is None else f'{cm:.3e}')}  "
              f"|g_pde,w| {gd['grad_norm_pde_as_trained_weighted']:.3e}  |g_data,w| {gd['grad_norm_data_weighted']:.3e}",
              flush=True)

    fh = (out / "f_history.csv").open("w", newline="", encoding="utf-8")
    fw = csv.writer(fh)
    fw.writerow(["update", "epoch", "f_value", "f_is_estimate", "lr_net", "lr_f", "data_loss_normalized",
                 "bc_loss_physical", "pde_loss_physical", "grad_norm_preclip", "mean_residual_train_window",
                 "f_ls_batch_train_window", "mean_delta_applied_train_window", "mean_delta_raw_train_window",
                 "max_abs_sample_mean_raw_train_window", "max_abs_sample_mean_applied_train_window"])
    fw.writerow([0, 0, f_init_value, True, 0, 0, "", "", "", "", "", "", "", "", "", ""])
    hist_rows: list[dict] = []

    print("epoch 0 measurements (before any update)", flush=True)
    measure(0, 0, model)

    update = 0
    t_start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    acc = dict.fromkeys(("data", "pde", "bc", "mean_r", "f_ls", "mean_delta", "mean_delta_raw", "mx_raw", "mx_app",
                         "gn", "ngn", "k"), 0.0)
    for epoch in range(1, args.epochs + 1):
        te = time.perf_counter()
        sums, nb, gsum, gcount = np.zeros(3), 0, 0.0, 0
        model.train()
        for bi, batch in enumerate(train_loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            boundary = (bi + 1) % args.grad_accum == 0 or bi + 1 == len(train_loader)
            with_pde = update % args.pde_every == 0
            d, p, b, st = p3.losses3(args, model, fparam, batch, coords, sparse_idx, u_scale, with_pde, center)
            loss = args.w_data * d + args.w_bc * b + args.w_pde * p
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {bi}: {float(loss)}")
            (loss / args.grad_accum).backward()
            sums += [float(d), float(p), float(b)]
            nb += 1
            acc["data"] += float(d); acc["pde"] += float(p); acc["bc"] += float(b); acc["k"] += 1
            if with_pde:
                acc["mean_r"] += st["mean_r"]; acc["f_ls"] += st["f_ls_batch"]
                if has_eq:
                    acc["mean_delta"] += st["mean_delta"]; acc["mean_delta_raw"] += st["mean_delta_raw"]
                    acc["mx_raw"] = max(acc["mx_raw"], st["max_abs_sample_mean_raw"])
                    acc["mx_app"] = max(acc["mx_app"], st["max_abs_sample_mean_applied"])
            if boundary:
                gn = torch.nn.utils.clip_grad_norm_(list(model.parameters()), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                sched.step()
                update += 1
                acc["gn"] += float(gn); acc["ngn"] += 1; gsum += float(gn); gcount += 1
                if update % args.log_every == 0 or update == total:
                    k = max(acc["k"], 1)
                    fw.writerow([update, epoch, float(fparam()), True, sched.get_last_lr()[0], sched.get_last_lr()[1],
                                 acc["data"] / k, acc["bc"] / k, acc["pde"] / k, acc["gn"] / max(acc["ngn"], 1),
                                 acc["mean_r"] / k, acc["f_ls"] / k, (acc["mean_delta"] / k) if has_eq else "",
                                 (acc["mean_delta_raw"] / k) if has_eq else "", acc["mx_raw"] if has_eq else "",
                                 acc["mx_app"] if has_eq else ""])
                    fh.flush()
                    acc = dict.fromkeys(acc, 0.0)
                if args.max_updates and update >= args.max_updates:
                    break
        row = {"epoch": epoch, "update": update, "f_value": float(fparam()),
               "lr_net": sched.get_last_lr()[0], "lr_f": sched.get_last_lr()[1],
               "data_loss_normalized_raw": sums[0] / nb, "bc_loss_physical_raw": sums[2] / nb,
               "pde_loss_physical_raw": sums[1] / nb,
               "data_loss_weighted": args.w_data * sums[0] / nb, "bc_loss_weighted": args.w_bc * sums[2] / nb,
               "pde_loss_weighted": args.w_pde * sums[1] / nb,
               "grad_norm_preclip_mean": gsum / max(gcount, 1), "seconds": time.perf_counter() - te}
        pc.finite_or_raise(row, f"history[{epoch}]")
        hist_rows.append(row)
        v2.write_rows(out / "history.csv", hist_rows)
        write_json(out / "status.json", {"state": "running", "epoch": epoch, "update": update,
                                         "at": time.strftime("%F %T")})
        print(f"epoch {epoch:3d}  f {row['f_value']:.5f}  data {row['data_loss_normalized_raw']:.3e}  "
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
                "f_is_estimate": True, "u_scale": u_scale, "args": vars(args)}, final_path)
    saved = torch.load(final_path, map_location=device, weights_only=False)
    with torch.random.fork_rng(devices=fork_devices):
        frozen = dp.build_model(args).to(device)
    frozen.load_state_dict(saved["model"], strict=True)
    f_frozen = dp.FParam(1.0).to(device)
    f_frozen.log_f.data.copy_(saved["log_f"].to(device))
    same_weights = all(torch.equal(a_, b_) for a_, b_ in zip(model.state_dict().values(), frozen.state_dict().values()))
    f_final = float(f_frozen())
    shift = float((v2.flat_state(frozen) - state0).norm() / state0.norm())
    final = {}
    with torch.random.fork_rng(devices=fork_devices):
        for name, d, idx in (("val", ds["val"], idx_val), ("test", ds["test"], idx_test),
                             ("train_subset", ds["train"], idx_train_sub),
                             ("train_full", ds["train"], list(range(n_train_full)))):
            final[name] = p3.evaluate_set3(args, frozen, f_final, d, idx, coords, obs_idx, u_scale, device,
                                           args.eval_batch_size, center)
        final_grad = p3.gradient_diagnostics3(args, frozen, f_frozen, ds["train"], idx_grad, coords, sparse_idx,
                                              u_scale, device, center)
        att_final = p2.attention_effect(frozen, ds["val"], idx_eq, coords, args, device)
    pc.finite_or_raise(final, "final")
    pc.finite_or_raise(final_grad, "final_grad")
    norms_final = p2.correction_norms(frozen)
    final_val_logged = [r for r in diag_rows if r["split"] == "val"][-1]

    def summary(split):
        s = final[split]
        return {"field_implied_f_active": s["field_implied_f_active"], "field_implied_f_all": s["field_implied_f_all"],
                "fitted_f": f_final, "mean_correction_active": s.get("correction_mean_active"),
                "mean_corrected_residual_active": s.get("resid_mean_after_correction_active"),
                "mean_residual_before_correction_active": s["resid_mean_before_active"],
                "resid_mse_before_active": s["resid_mse_at_f_active"],
                "resid_mse_after_active": s.get("resid_mse_after_correction_active")}

    def summary3(s):
        keys = [k for k in s if k.startswith(("raw_", "centered_", "true_raw_", "true_centered_"))]
        return {**{k: s[k] for k in keys},
                "field_implied_f_active": s["field_implied_f_active"], "field_implied_f_all": s["field_implied_f_all"],
                "true_pressure_implied_f_active": s["true_mean_Lu_active"], "true_pressure_implied_f_all": s["true_mean_Lu_all"],
                "fitted_f": f_final, "mean_residual_before_correction_active": s["resid_mean_before_active"],
                "resid_mse_before_active": s["resid_mse_at_f_active"],
                "pressure_rel_l2": s["pressure_rel_l2"], "pressure_unobserved_rel_l2": s["pressure_unobserved_rel_l2"]}

    result = {
        "plan_step": args.plan_step, "config_name": args.config_name, "method": args.method,
        "variant": variant_name(args), "seed": args.seed, "status": "complete", "updates": update,
        "epochs_run": len(hist_rows),
        "parameter_estimation": {"available": True, "f_initial": f_init_value, "f_value": f_final,
                                 "abs_diff_vs_nominal_f1": abs(f_final - args.f_true),
                                 "pct_diff_vs_nominal_f1": 100 * abs(f_final - args.f_true) / args.f_true,
                                 "note": "estimate"},
        "matched_to_step2_control": ctrl_match,
        "step2_summary_final_checkpoint_computed": {s: summary(s) for s in ("val", "test", "train_subset", "train_full")},
        "step3_zero_mean_equation_correction": center,
        "step3_summary_final_checkpoint_computed": {s: summary3(final[s]) for s in ("val", "test", "train_subset", "train_full")},
        "parameter_error_computed": {
            "f_estimate": f_final,
            "abs_error_vs_nominal_f1": abs(f_final - args.f_true),
            "pct_error_vs_nominal_f1": 100 * abs(f_final - args.f_true) / args.f_true,
            "f_reference_discrete_true_fields_val": ref_f["val"],
            "note": "f_reference_discrete_true_fields_val is the dict saved by dp.reference_f (see run.json)"},
        "final_checkpoint_diagnostics_computed": final,
        "final_gradient_diagnostics_computed": final_grad,
        "final_checkpoint_equals_memory_weights": bool(same_weights),
        "logged_val_at_last_eval_epoch": {k: final_val_logged[k] for k in
                                          ("epoch", "pressure_rel_l2", "pressure_unobserved_rel_l2")},
        "network_relative_weight_shift_vs_pretrained_computed": shift,
        "modules_verification": {
            "modules_at_start": modules, "correction_param_norms_at_init": norms_init,
            "correction_param_norms_final": norms_final,
            "attention_effect_at_init": att_init, "attention_effect_final": att_final,
            "attention_params_changed": (None if "attention_target_layer" not in norms_final else
                                         norms_final["attention_target_layer"] > norms_init["attention_target_layer"]),
            "equation_params_changed": (None if "equation_last_layer" not in norms_final else
                                        norms_final["equation_last_layer"] > norms_init["equation_last_layer"]),
            "final_state_dict_has_attention_keys": any(k.startswith(p2.ATT) for k in saved["model"]),
            "final_state_dict_has_equation_keys": any(k.startswith(p2.EQ) for k in saved["model"]),
            "init_equivalence_with_plain_pet": equiv,
        },
        "evaluation_epochs": eval_epochs,
        "train_seconds_including_evals": train_seconds, "eval_seconds": eval_seconds[0],
        "peak_memory_gb": (torch.cuda.max_memory_allocated(args.gpu) / 1e9 if device.type == "cuda" else None),
        "f_reference_discrete_true_fields": ref_f,
        "labels": {"final_checkpoint_diagnostics_computed": "computed post-hoc on the reloaded final.pt, fixed samples",
                   "step2_summary_final_checkpoint_computed": "same frozen checkpoint and samples",
                   "history.csv / f_history.csv": "training-window averages (moving), not frozen-checkpoint values"},
    }
    pc.finite_or_raise(result, "result")
    write_json(out / "result.json", result)
    write_json(out / "status.json", {"state": "complete", "at": time.strftime("%F %T"), "updates": update})
    print("RESULT " + json.dumps({"status": "complete", "updates": update, "variant": variant_name(args),
                                  "val_rel_l2": final["val"]["pressure_rel_l2"], "f": f_final}), flush=True)


def argparse_copy(args, **over):
    import argparse
    d = dict(vars(args))
    d.update(over)
    return argparse.Namespace(**d)


if __name__ == "__main__":
    main()

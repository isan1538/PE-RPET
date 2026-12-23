#!/usr/bin/env python3
"""Darcy parameter estimation with PET and R-PET: recover the unknown source term f.

Problem (data/darcy_clean.npz, 141 x 141 grid on [0,1]^2, 819/102/103 fields):

    -div(a(x) grad u(x)) = f   in the unit square,   u = 0 on the boundary.

The data were generated with f = 1. Here f is treated as ONE unknown scalar shared by all
fields. The model sees, per field, n_obs sparse sensors of (u, a) exactly as in the R-PET
Darcy benchmark; the full permeability a enters only the PDE residual (as in the benchmark's
physics stage). f is trainable: f = exp(log_f), own AdamW group (no weight decay), same
warm-up + cosine schedule as the network. f gets its gradient only from the PDE residual

    r = L_h(u_hat; a) - f_hat,      L_h = conservative 5-point finite-volume -div(a grad .)

(`data_utils.conservative_residual` returns L_h u - 1, so r = conservative_residual + 1 - f_hat).

Methods (same backbone, data, sensors, losses and schedule; only the method switch differs):
  pet   PET: Green-function attention prior + exact residual  -> loss w_pde * mean(r^2)
  rpet  R-PET: PET + learned attention-logit correction (beta) + learned equation correction
        delta(x, y, u, a):  loss w_pde * [mean((r + delta)^2) + w_delta_reg * mean(delta^2)]

delta can output a constant, i.e. it can do part of f's job. Whether that biases f_hat is
what this experiment measures (the NS/Re analogue: PE-RPET MEMORY.md section 4, last bullet).

Default start: the data-stage checkpoints of the R-PET Darcy benchmark (PET from pet_data,
R-PET from rpet_data; trained without any PDE term, so they carry no information about f).
Without --init_checkpoint the backbone trains from scratch.

Outputs in --output_dir: run.json (all arguments + reference values), f_history.csv (every
optimizer update), history.csv (per epoch), result.json (final estimate and metrics),
final.pt (model + log_f).

Example (from code/darcy_pe, see run_darcy_pe_remote.sh for the GPU matrix):
  python darcy_pe.py --method pet --data_path <RPET>/code/darcy/data/darcy_clean.npz \
      --init_checkpoint <RPET>/code/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt \
      --f_init 2.0 --seed 0 --output_dir ../../runs_new/darcy_pe/pet_f2.0_s0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "rpet_darcy"))  # byte-identical copies from R-PET, see SOURCE.md

from data_utils import (  # noqa: E402
    SparseDarcyDataset,
    boundary_indices,
    compute_train_u_scale,
    conservative_residual,
    per_sample_metrics,
    write_json,
)
from models import MethodPETDarcy, PETConfig, count_parameters  # noqa: E402

ARCH_KEYS = ("d_model", "heads", "pet_layers", "dropout", "alpha", "green_modes", "green_type",
             "length_scale", "query_dim", "inr_width", "inr_depth", "omega0", "hyper_hidden",
             "hyper_init_scale")


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def operator(u_phys: torch.Tensor, a_phys: torch.Tensor) -> torch.Tensor:
    """L_h u = -div(a grad u) at interior cells, [B, H-2, W-2]."""
    return conservative_residual(u_phys, a_phys) + 1.0


def jump_mask(a: torch.Tensor) -> torch.Tensor:
    """Interior cells [B,H-2,W-2] whose permeability differs from a 4-neighbour."""
    c = a[:, 1:-1, 1:-1]
    return ((a[:, 2:, 1:-1] != c) | (a[:, :-2, 1:-1] != c)
            | (a[:, 1:-1, 2:] != c) | (a[:, 1:-1, :-2] != c))


def build_model(args: argparse.Namespace) -> MethodPETDarcy:
    cfg = PETConfig(
        d_model=args.d_model, heads=args.heads, layers=args.pet_layers, dropout=args.dropout,
        alpha=args.alpha, green_modes=args.green_modes, green_type=args.green_type,
        length_scale=args.length_scale, query_dim=args.query_dim, inr_width=args.inr_width,
        inr_depth=args.inr_depth, omega0=args.omega0, hyper_hidden=args.hyper_hidden,
        hyper_init_scale=args.hyper_init_scale,
        residual_attention=(args.beta_residual_attn
                            if args.method == "rpet" and not args.no_attention_correction else 0.0),
        equation_weight=(args.w_delta_reg
                         if args.method == "rpet" and not args.no_equation_correction else None),
    )
    return MethodPETDarcy(cfg)


def adopt_checkpoint_architecture(args: argparse.Namespace) -> dict | None:
    """Read architecture arguments from the data-stage checkpoint so the weights fit."""
    if not args.init_checkpoint:
        return None
    ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    saved = ckpt.get("args", {}) or {}
    for key in ARCH_KEYS:
        if key in saved:
            setattr(args, key, saved[key])
    if saved.get("model") not in (None, args.method):
        print(f"[warn] checkpoint was trained as --model {saved.get('model')}, "
              f"used here for --method {args.method}", flush=True)
    return ckpt


def load_weights(model: nn.Module, ckpt: dict) -> dict:
    state = ckpt["model"]
    res = model.load_state_dict(state, strict=False)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    # Only R-PET branches may differ (equation branch is new in the physics stage;
    # a PET checkpoint has no attention-correction weights).
    allowed = ("equation_correction.", "attention_correction.")
    bad = [k for k in missing + unexpected if not k.startswith(allowed)]
    if bad:
        raise RuntimeError(f"checkpoint layout mismatch: {bad}")
    att_missing = [k for k in missing if k.startswith("attention_correction.")]
    if att_missing:
        print("[warn] attention-correction weights not in checkpoint; they start from "
              "their own init (zero target layer, i.e. no correction).", flush=True)
    return {"missing": missing, "unexpected": unexpected,
            "epoch": ckpt.get("epoch"), "best_metric": ckpt.get("best_metric"),
            "u_scale": ckpt.get("u_scale")}


def amp_context(args: argparse.Namespace, device: torch.device):
    if not (args.amp and device.type == "cuda"):
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16)


def predict_points(model: MethodPETDarcy, batch: dict, query: torch.Tensor, chunk: int) -> torch.Tensor:
    context, global_context = model.encode_context(batch["ctx_feat"], batch["ctx_pos"])
    response = model.cross_response(batch["ctx_feat"], batch["ctx_pos"])
    b = batch["ctx_feat"].shape[0]
    out = []
    for s in range(0, query.shape[0], chunk):
        q = query[s:s + chunk].unsqueeze(0).expand(b, -1, -1)
        out.append(model.predict_from_context(context, global_context, q, response).squeeze(-1))
    return torch.cat(out, dim=1)


class FParam(nn.Module):
    """Unknown source term, f = exp(log_f) > 0."""

    def __init__(self, f_init: float) -> None:
        super().__init__()
        if f_init <= 0:
            raise ValueError("--f_init must be positive")
        self.log_f = nn.Parameter(torch.tensor(math.log(f_init), dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return self.log_f.exp()


# --------------------------------------------------------------------------------------
# losses and evaluation
# --------------------------------------------------------------------------------------
def losses(args, model, fparam, batch, coords, sparse_idx, u_scale, with_pde):
    pred = predict_points(model, batch, coords[sparse_idx], max(args.query_chunk_size, len(sparse_idx)))
    data_loss = F.mse_loss(pred[:, :args.n_obs].float(), batch["ctx_feat"][..., 0].float())
    bc_loss = (pred[:, args.n_obs:].float() * u_scale).square().mean()
    zero = torch.zeros((), device=pred.device)
    stats = {"mean_r": float("nan"), "mean_delta": float("nan"), "f_ls_batch": float("nan")}
    if not with_pde:
        return data_loss, zero, bc_loss, stats
    b = batch["u"].shape[0]
    pick = torch.randperm(b, device=pred.device)[:min(args.pde_batch_size, b)]
    pb = {k: v[pick] for k, v in batch.items()}
    n = args.resolution
    full = predict_points(model, pb, coords, args.query_chunk_size).reshape(len(pick), n, n)
    u_phys = full.float() * u_scale
    a = pb["a"].float()
    Lu = operator(u_phys, a)
    r = Lu - fparam()
    weight = torch.ones_like(r)
    if args.exclude_jump_cells:
        weight = (~jump_mask(a)).float()
    denom = weight.sum().clamp_min(1.0)
    eq = getattr(model, "equation_correction", None)
    if eq is not None:
        interior = coords.reshape(n, n, 2)[1:-1, 1:-1].unsqueeze(0).expand(len(pick), -1, -1, -1)
        values = torch.stack((full[:, 1:-1, 1:-1].float(), (a[:, 1:-1, 1:-1] - 7.5) / 4.5), dim=-1)
        delta = eq.net(torch.cat((interior, values), dim=-1)).float().squeeze(-1)
        pde_loss = ((r + delta).square() * weight).sum() / denom \
            + eq.weight * (delta.square() * weight).sum() / denom
        stats["mean_delta"] = float(((delta * weight).sum() / denom).detach())
    else:
        pde_loss = (r.square() * weight).sum() / denom
    stats["mean_r"] = float(((r * weight).sum() / denom).detach())
    stats["f_ls_batch"] = float(((Lu * weight).sum() / denom).detach())
    return data_loss, pde_loss, bc_loss, stats


@torch.no_grad()
def evaluate(args, model, fparam, loader, coords, obs_idx, u_scale, device) -> dict:
    model.eval()
    n = args.resolution
    preds, trues, pde_f, pde_1, lu_sum, lu_smooth_sum = [], [], [], [], 0.0, 0.0
    cells, smooth_cells = 0, 0
    f_hat = float(fparam())
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with amp_context(args, device):
            full = predict_points(model, batch, coords, args.query_chunk_size)
        u_phys = full.float().reshape(-1, n, n) * u_scale
        a = batch["a"].float()
        Lu = operator(u_phys, a)
        smooth = ~jump_mask(a)
        pde_f.append((Lu - f_hat).square().mean(dim=(1, 2)).cpu().numpy())
        pde_1.append((Lu - 1.0).square().mean(dim=(1, 2)).cpu().numpy())
        lu_sum += float(Lu.sum()); cells += Lu.numel()
        lu_smooth_sum += float((Lu * smooth).sum()); smooth_cells += int(smooth.sum())
        preds.append(u_phys.cpu().numpy())
        trues.append((batch["u"].float() * u_scale).cpu().numpy())
    pred, true = np.concatenate(preds), np.concatenate(trues)
    m = per_sample_metrics(pred, true)
    unobs = np.ones(n * n, dtype=bool)
    unobs[obs_idx.cpu().numpy()] = False
    model.train()
    return {
        "relative_l2": float(m["relative_l2"].mean()),
        "relative_l2_std": float(m["relative_l2"].std()),
        "mse": float(m["mse"].mean()),
        "unobserved_relative_l2": float(np.mean(
            np.linalg.norm((pred - true).reshape(len(pred), -1)[:, unobs], axis=1)
            / (np.linalg.norm(true.reshape(len(true), -1)[:, unobs], axis=1) + 1e-12))),
        "pde_residual_mse_at_f_hat": float(np.concatenate(pde_f).mean()),
        "pde_residual_mse_at_f_1": float(np.concatenate(pde_1).mean()),
        # Post-hoc least-squares f from the predicted fields (no training of f needed):
        "f_ls_from_prediction": lu_sum / max(cells, 1),
        "f_ls_from_prediction_smooth_cells": lu_smooth_sum / max(smooth_cells, 1),
        "n": int(len(pred)),
    }


@torch.no_grad()
def reference_f(dataset: SparseDarcyDataset, device: torch.device) -> dict:
    """Least-squares f implied by the TRUE fields under the same discrete operator.

    min_f mean((L_h u - f)^2) gives f* = mean(L_h u). This is the value a perfect
    reconstruction would lead to; it differs slightly from the nominal f = 1 because the
    data were generated on a finer grid and downsampled.
    """
    a = torch.from_numpy(dataset.a).to(device)
    u = torch.from_numpy(dataset.u_phys).to(device)
    tot = smooth_tot = 0.0
    cnt = smooth_cnt = 0
    for s in range(0, len(a), 64):
        Lu = operator(u[s:s + 64].double(), a[s:s + 64].double())
        sm = ~jump_mask(a[s:s + 64])
        tot += float(Lu.sum()); cnt += Lu.numel()
        smooth_tot += float((Lu * sm).sum()); smooth_cnt += int(sm.sum())
    return {"f_star_all_cells": tot / cnt, "f_star_smooth_cells": smooth_tot / smooth_cnt}


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------
def train(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(args.gpu)
        # Second differences amplify rounding by 1/h^2 ~ 2e4: keep full fp32 matmuls.
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = args.allow_tf32
    seed_everything(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists() and not args.overwrite:
        print(f"result.json exists in {out}; skipping (use --overwrite to rerun)")
        return json.loads((out / "result.json").read_text())

    ckpt = adopt_checkpoint_architecture(args)
    u_scale = compute_train_u_scale(args.data_path, args.resolution)
    if ckpt is not None and ckpt.get("u_scale") is not None:
        if abs(float(ckpt["u_scale"]) - u_scale) > 1e-6 * u_scale:
            raise RuntimeError(f"u_scale mismatch: checkpoint {ckpt['u_scale']} vs data {u_scale}")
    ds = {s: SparseDarcyDataset(args.data_path, s, args.resolution, args.n_obs, args.sensor_seed, u_scale)
          for s in ("train", "val", "test")}
    train_ds = ds["train"] if args.train_limit <= 0 else Subset(ds["train"], range(args.train_limit))
    val_ds = ds["val"] if args.val_limit <= 0 else Subset(ds["val"], range(args.val_limit))
    g = torch.Generator().manual_seed(args.seed)
    kw = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda",
          "persistent_workers": args.num_workers > 0}
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, **kw)

    coords = torch.from_numpy(ds["train"].coords).to(device)
    obs_idx = torch.from_numpy(ds["train"].obs_idx).to(device)
    sparse_idx = torch.cat([obs_idx, boundary_indices(args.resolution, device)])

    model = build_model(args).to(device)
    init_info = load_weights(model, ckpt) if ckpt is not None else None
    fparam = FParam(args.f_init).to(device)
    if args.freeze_network:
        # f-only mode: the network (and R-PET's correction nets) stay exactly as loaded, in eval
        # mode (no dropout). No graph is built through them, so f is the only thing that learns.
        model.requires_grad_(False)

    ref = {split: reference_f(ds[split], device) for split in ("train", "val")}
    record = {
        "problem": "-div(a grad u) = f on [0,1]^2, u=0 on boundary; unknown scalar f",
        "f_true_nominal": args.f_true,
        "f_reference_discrete": ref,
        "method": args.method,
        "attention_correction": args.method == "rpet" and not args.no_attention_correction,
        "equation_correction": args.method == "rpet" and not args.no_equation_correction,
        "parameters": count_parameters(model),
        "u_scale": u_scale,
        "init_checkpoint": args.init_checkpoint or None,
        "init_info": init_info,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(args.gpu) if device.type == "cuda" else "cpu",
        "args": vars(args),
    }
    write_json(out / "run.json", record)
    print("RUN " + json.dumps({k: record[k] for k in ("method", "f_reference_discrete", "parameters",
                                                       "init_checkpoint")}), flush=True)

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
        p = (step - warm) / max(total - warm, 1)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p))

    # --alternate: f keeps a constant lr (its phases are short and late ones must still be able to move it)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [factor, (lambda step: 1.0) if args.alternate else factor])
    use_scaler = args.amp and args.amp_dtype == "fp16" and device.type == "cuda"
    scaler = (torch.amp.GradScaler("cuda", enabled=use_scaler) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_scaler))

    fh = (out / "f_history.csv").open("w", newline="", encoding="utf-8")
    fw = csv.writer(fh)
    fw.writerow(["update", "epoch", "f_hat", "lr_net", "lr_f", "data_loss", "pde_loss", "bc_loss",
                 "mean_residual", "mean_delta", "f_ls_batch"])
    fw.writerow([0, 0, float(fparam()), 0, 0, "", "", "", "", "", ""])
    eh_fields = ["epoch", "f_hat", "f_err_pct", "data_loss", "pde_loss", "bc_loss", "val_relative_l2",
                 "val_pde_mse_f_hat", "val_f_ls_pred", "seconds", "phase"]
    eh = (out / "history.csv").open("w", newline="", encoding="utf-8")
    ew = csv.DictWriter(eh, fieldnames=eh_fields)
    ew.writeheader()

    params = list(model.parameters()) + list(fparam.parameters())
    update = 0
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    acc = {"data": 0.0, "pde": 0.0, "bc": 0.0, "mean_r": 0.0, "mean_delta": 0.0, "f_ls": 0.0, "k": 0}
    for epoch in range(1, args.epochs + 1):
        te = time.perf_counter()
        sums = np.zeros(3)
        nb = 0
        phase = "joint"
        if args.alternate:
            # f phase: network frozen (eval), only f learns.  net phase: f frozen, network learns.
            f_phase = (epoch - 1) % (args.f_epochs + args.net_epochs) < args.f_epochs
            phase = "f" if f_phase else "net"
            model.requires_grad_(not f_phase)
            fparam.requires_grad_(f_phase)
            model.eval() if f_phase else model.train()
        else:
            model.eval() if args.freeze_network else model.train()
        for bi, batch in enumerate(train_loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            boundary = (bi + 1) % args.grad_accum == 0 or bi + 1 == len(train_loader)
            with_pde = update % args.pde_every == 0
            with amp_context(args, device):
                d, p, b, st = losses(args, model, fparam, batch, coords, sparse_idx, u_scale, with_pde)
            loss = args.w_data * d + args.w_bc * b + args.w_pde * p
            scaler.scale(loss / args.grad_accum).backward()
            sums += [float(d), float(p), float(b)]
            nb += 1
            acc["data"] += float(d); acc["pde"] += float(p); acc["bc"] += float(b); acc["k"] += 1
            if with_pde:
                acc["mean_r"] += st["mean_r"]; acc["f_ls"] += st["f_ls_batch"]
                acc["mean_delta"] += 0.0 if math.isnan(st["mean_delta"]) else st["mean_delta"]
            if boundary:
                scaler.unscale_(optimizer)
                # Clip the network only: f must not be throttled by the network's gradient norm.
                torch.nn.utils.clip_grad_norm_(list(model.parameters()), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                sched.step()
                update += 1
                if update % args.log_every == 0 or update == total:
                    k = max(acc["k"], 1)
                    fw.writerow([update, epoch, float(fparam()), sched.get_last_lr()[0], sched.get_last_lr()[1],
                                 acc["data"] / k, acc["pde"] / k, acc["bc"] / k, acc["mean_r"] / k,
                                 acc["mean_delta"] / k if args.method == "rpet" else "", acc["f_ls"] / k])
                    fh.flush()
                    acc = dict.fromkeys(acc, 0.0); acc["k"] = 0
                if args.max_updates and update >= args.max_updates:
                    break
        f_now = float(fparam())
        row = {"epoch": epoch, "f_hat": f_now, "f_err_pct": 100 * abs(f_now - args.f_true) / args.f_true,
               "data_loss": sums[0] / nb, "pde_loss": sums[1] / nb, "bc_loss": sums[2] / nb,
               "val_relative_l2": "", "val_pde_mse_f_hat": "", "val_f_ls_pred": "",
               "seconds": time.perf_counter() - te, "phase": phase}
        if epoch % args.eval_every == 0 or epoch == args.epochs or (args.max_updates and update >= args.max_updates):
            v = evaluate(args, model, fparam, val_loader, coords, obs_idx, u_scale, device)
            row.update(val_relative_l2=v["relative_l2"], val_pde_mse_f_hat=v["pde_residual_mse_at_f_hat"],
                       val_f_ls_pred=v["f_ls_from_prediction"])
        ew.writerow(row); eh.flush()
        print(f"epoch {epoch:4d} [{phase}]  f_hat {f_now:.5f}  err {row['f_err_pct']:.2f}%  data {row['data_loss']:.3e}  "
              f"pde {row['pde_loss']:.3e}  val_relL2 {row['val_relative_l2']}  ({row['seconds']:.0f}s)", flush=True)
        if args.max_updates and update >= args.max_updates:
            break
    fh.close(); eh.close()

    f_hat = float(fparam())
    torch.save({"model": model.state_dict(), "log_f": fparam.log_f.detach().cpu(), "f_hat": f_hat,
                "u_scale": u_scale, "args": vars(args)}, out / "final.pt")
    val = evaluate(args, model, fparam, val_loader, coords, obs_idx, u_scale, device)
    result = {
        "method": args.method, "seed": args.seed, "f_init": args.f_init,
        "f_hat": f_hat,
        "f_true_nominal": args.f_true,
        "f_err_pct_vs_nominal": 100 * abs(f_hat - args.f_true) / args.f_true,
        "f_star_train_all_cells": ref["train"]["f_star_all_cells"],
        "f_err_pct_vs_f_star": 100 * abs(f_hat - ref["train"]["f_star_all_cells"])
        / abs(ref["train"]["f_star_all_cells"]),
        "updates": update, "train_seconds": time.perf_counter() - t0,
        "val": val,
    }
    if args.eval_test:
        test_loader = DataLoader(ds["test"], batch_size=args.eval_batch_size, shuffle=False, **kw)
        result["test"] = evaluate(args, model, fparam, test_loader, coords, obs_idx, u_scale, device)
    if device.type == "cuda":
        result["peak_memory_gb"] = torch.cuda.max_memory_allocated(args.gpu) / 1e9
    write_json(out / "result.json", result)
    print("RESULT " + json.dumps(result), flush=True)
    return result


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["pet", "rpet"], required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--init_checkpoint", default="", help="data-stage best.pt (pet_data for PET, rpet_data for R-PET)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    # unknown parameter
    p.add_argument("--f_init", type=float, default=2.0, help="starting guess for f (truth 1.0)")
    p.add_argument("--f_true", type=float, default=1.0, help="used for reporting only")
    p.add_argument("--lr_f", type=float, default=5e-3)
    p.add_argument("--freeze_network", action="store_true",
                   help="learn ONLY f: network and corrections frozen (eval mode); use with --init_checkpoint")
    p.add_argument("--alternate", action="store_true",
                   help="alternate phases: --f_epochs of f-only (network frozen), then --net_epochs of "
                        "network-only training (f frozen), repeated; use an epoch count ending in an f phase")
    p.add_argument("--f_epochs", type=int, default=3)
    p.add_argument("--net_epochs", type=int, default=3)
    # data
    p.add_argument("--resolution", type=int, default=141)
    p.add_argument("--n_obs", type=int, default=1000)
    p.add_argument("--sensor_seed", type=int, default=123)
    p.add_argument("--train_limit", type=int, default=0, help="smoke tests only")
    p.add_argument("--val_limit", type=int, default=0)
    p.add_argument("--eval_test", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    # optimisation (defaults = R-PET Darcy physics stage, fixed weights)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--max_updates", type=int, default=0, help="stop early (smoke tests)")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--pde_batch_size", type=int, default=2)
    p.add_argument("--pde_every", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--query_chunk_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--warmup_frac", type=float, default=0.02)
    p.add_argument("--min_lr_ratio", type=float, default=0.02)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--w_data", type=float, default=1.0)
    p.add_argument("--w_bc", type=float, default=1.0)
    p.add_argument("--w_pde", type=float, default=0.01,
                   help="0.01 = effective PDE weight of the benchmark's uncertainty weighting at start")
    p.add_argument("--exclude_jump_cells", action="store_true",
                   help="drop cells next to permeability jumps from the PDE loss (96%% of the reference residual)")
    p.add_argument("--amp", action="store_true", help="off by default: 1/h^2 amplifies fp16 rounding")
    p.add_argument("--amp_dtype", choices=["fp16", "bf16"], default="fp16")
    p.add_argument("--allow_tf32", action="store_true")
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--log_every", type=int, default=10)
    # R-PET
    p.add_argument("--beta_residual_attn", type=float, default=0.1)
    p.add_argument("--w_delta_reg", type=float, default=1e-4)
    p.add_argument("--no_attention_correction", action="store_true")
    p.add_argument("--no_equation_correction", action="store_true")
    # architecture (overridden by the checkpoint's saved args when --init_checkpoint is given)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--pet_layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--green_modes", type=int, default=12)
    p.add_argument("--green_type", default="square")
    p.add_argument("--length_scale", type=float, default=0.15)
    p.add_argument("--query_dim", type=int, default=128)
    p.add_argument("--inr_width", type=int, default=128)
    p.add_argument("--inr_depth", type=int, default=4)
    p.add_argument("--omega0", type=float, default=5.0)
    p.add_argument("--hyper_hidden", type=int, default=256)
    p.add_argument("--hyper_init_scale", type=float, default=1e-3)
    return p


if __name__ == "__main__":
    train(make_parser().parse_args())

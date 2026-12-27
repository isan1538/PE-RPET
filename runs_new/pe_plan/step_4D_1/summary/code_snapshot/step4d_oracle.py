#!/usr/bin/env python3
"""Step 4D-2: train ONLY the correction network with the pressure and the source (f = 1) frozen.

  D2-A true pressure,        unrestricted correction, projected physics
  D2-B true pressure,        zero-mean correction,    projected physics
  D2-C pretrained PET pred., zero-mean correction,    projected physics
  D2-D fine-tuned PET pred. (Step 4C-C PET, f_init 0.936), zero-mean, projected physics
  D2-E ORACLE capacity test: true pressure, zero-mean correction, supervised on delta_true = -eps q (eps 0.5)
Correction initialisation, batch order, optimizer, schedule and weight are those of the joint training; the two fields
per microbatch used for the physics term come from one fixed generator, identical in all configurations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
import step4b1_calibrate as cal  # noqa: E402
import step4b2_train as tr  # noqa: E402
import step4b_physics as ph  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4c_diagnostics as d4  # noqa: E402
import step4d_common as d  # noqa: E402
import step4d_projection as pj  # noqa: E402
import step4d_train as st  # noqa: E402
import weak_form as wf  # noqa: E402

CONFIGS = {"A": ("true", False, "physics"), "B": ("true", True, "physics"), "C": ("pretrained", True, "physics"),
           "D": ("finetuned", True, "physics"), "E": ("true", True, "supervised")}


def matrix() -> list[dict]:
    specs = [{"config": k, "epsilon": e, "tag": f"D2-{k}_eps{e:.2f}_seed0"} for k in "ABCD" for e in c4.EPSILONS_C]
    return specs + [{"config": "E", "epsilon": 0.5, "tag": "D2-E_eps0.50_seed0"}]


def finetuned_dir(runs_root, eps) -> Path:
    return Path(runs_root) / "step_4C_C" / "runs" / f"B_eps{eps:.2f}_f0.936_seed0"


def correction(net, p_norm, a, xy):
    """Interior nodes only, same inputs as pe_plan_step3.delta_of3. p_norm, a: [B,n,n]; xy: [n-2,n-2,2]."""
    values = torch.stack((p_norm[:, 1:-1, 1:-1], (a[:, 1:-1, 1:-1] - 7.5) / 4.5), dim=-1)
    return net(torch.cat((xy.expand(len(a), -1, -1, -1), values), dim=-1)).squeeze(-1)


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=sorted(CONFIGS), required=True)
    p.add_argument("--epsilon", type=float, required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--gen_c", default=str(c4.exp_dir("C") / "generated_data"))
    p.add_argument("--pretrained", required=True)
    p.add_argument("--pretrained_sha", default=cal.PRETRAINED_SHA)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--runs_root", default=str(d.ROOT))
    p.add_argument("--verify_status", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--val_only", action="store_true")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--smoke_epochs", type=int, default=0)
    p.add_argument("--smoke_train", type=int, default=0)
    p.add_argument("--smoke_eval", type=int, default=0)
    p.add_argument("--stop_after_epoch", type=int, default=0)
    return p


@torch.no_grad()
def pressures(model, args, ds, coords, idx, device):
    """Frozen network pressure (normalised, float32) for the listed fields."""
    out = []
    for s in range(0, len(idx), args.eval_batch_size):
        batch = c4.train_batch(ds, idx[s:s + args.eval_batch_size], device)
        out.append(dp.predict_points(model, batch, coords, args.query_chunk_size).float().reshape(-1, args.resolution, args.resolution))
    return torch.cat(out)


def run(cli) -> int:
    out = Path(cli.output_dir)
    source, constrained, objective = CONFIGS[cli.config]
    args, step_run = st.model_args(cli.runs_root, "neural", cli.tiny, 0)
    args.seed, args.w_pde, args.w_delta_reg = 0, d.W_PDE, d.W_REG
    if not cli.tiny and (cli.smoke_epochs or cli.smoke_train or cli.smoke_eval or cli.stop_after_epoch or not cli.verify_status):
        raise SystemExit("smoke options are not allowed and a verify status is required")
    epochs = cli.smoke_epochs or args.epochs
    device = torch.device(cli.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    forks = [device] if device.type == "cuda" else []
    data_path = c4.data_file(Path(cli.gen_c), cli.epsilon)
    fine = finetuned_dir(cli.runs_root, cli.epsilon) / "final.pt"
    identity = {"config": cli.config, "epsilon": cli.epsilon, "epochs": epochs, "tiny": cli.tiny, "val_only": cli.val_only,
                "smoke": [cli.smoke_train, cli.smoke_eval], "script_sha256": d.code_hashes(), "torch": torch.__version__,
                "data_sha256": pc.sha256_file(data_path), "pretrained_sha256": pc.sha256_file(cli.pretrained),
                "finetuned_sha256": pc.sha256_file(fine) if source == "finetuned" else None}
    config_hash = tr.digest(identity)
    if (out / "result.json").exists():
        res = c4.read_json(out / "result.json")
        if res.get("config_hash") == config_hash and (out / "final.pt").exists():
            print(f"verified complete, skipping: {out}", flush=True)
            return 0
        raise SystemExit(f"{out} holds a different result; not touched (use RESTART=1)")
    if identity["pretrained_sha256"] != cli.pretrained_sha:
        raise SystemExit("pretrained checkpoint sha256 differs")
    verify = None
    if not cli.tiny:
        verify = c4.read_json(cli.verify_status)
        if verify.get("state") != "passed" or verify.get("script_sha256") != d.code_hashes():
            raise SystemExit("verification is missing, failed, or was run with different code; run 'verify' again")
        if torch.__version__ != step_run["environment"]["torch"] or device.type != "cuda":
            raise SystemExit("environment mismatch")
    out.mkdir(parents=True, exist_ok=True)
    resume = out / "resume.pt"

    ds, u_scale = d.datasets(data_path, cli.data_path, args.resolution, 1000)
    target = d.load_target(Path(cli.gen_c) / "evaluation_only_forcing.npz", "C1", cli.epsilon)
    n = args.resolution
    n_train = cli.smoke_train or len(ds["train"])
    idx = {"train": list(range(n_train)), "val": list(range(len(ds["val"]))), "test": list(range(len(ds["test"])))}
    if cli.smoke_eval:
        idx["val"], idx["test"] = idx["val"][:cli.smoke_eval], idx["test"][:cli.smoke_eval]
    if cli.val_only:
        idx.pop("test")
    orders = tr.epoch_orders(n_train, args, epochs)
    dp.seed_everything(0)
    ck = torch.load(cli.pretrained, map_location="cpu", weights_only=False)
    model = cal.build(args, ck, device)  # same correction initialisation as the joint constrained R-PET
    coords = torch.from_numpy(ds["val"].coords).to(device)

    # ---- frozen pressure fields -----------------------------------------------------------------
    if source == "pretrained":
        frozen = model.eval()
    elif source == "finetuned":
        frozen, _ = st.load_frozen(fine.parent, device)
    else:
        frozen = None
    frozen_hash = None if frozen is None else p2.backbone_hash(frozen)
    P, A = {}, {}
    for split, ids in idx.items():
        if frozen is None:
            P[split] = torch.stack([ds[split][i]["u"].reshape(n, n) for i in ids]).to(device)
        else:
            with torch.random.fork_rng(devices=forks):
                P[split] = pressures(frozen, args, ds[split], coords, ids, device)
    perm = {split: torch.stack([ds[split][i]["a"] for i in ids]).to(device) for split, ids in idx.items()}
    grid32, grid64 = ph.Grid4B(n, torch.float32, device), ph.Grid4B(n, torch.float64, device)
    for split in idx:
        A[split] = torch.cat([wf.coverage_matched_A(wf.strong_Lu(P[split][s:s + 32] * u_scale, perm[split][s:s + 32]), grid32.V)
                              for s in range(0, len(P[split]), 32)])
    xy = coords.reshape(n, n, 2)[1:-1, 1:-1]
    goal = {split: torch.from_numpy(np.asarray(target[split][0])).to(device).float() for split in idx}
    net = model.equation_correction.net
    observer = pj.Observer(device, n)
    W64 = grid64.W[1:-1, 1:-1]
    state0 = torch.cat([p.detach().flatten() for p in net.parameters()]).clone()

    def apply(raw, grid):
        return c4.applied_delta("E" if constrained else "U", raw, grid)

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(args.beta1, args.beta2))
    total = max(1, epochs * math.ceil(len(orders[0]) / args.grad_accum))
    warm = max(1, int(args.warmup_frac * total))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        pr = (step - warm) / max(total - warm, 1)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * pr))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    gen = torch.Generator().manual_seed(1234)
    tables = {"history": [], "updates": [], "diagnostics": []}
    start, update, seconds = 1, 0, 0.0
    if resume.exists():
        saved = torch.load(resume, map_location=device, weights_only=False)
        if saved["config_hash"] != config_hash:
            raise SystemExit("resume state belongs to different code or arguments")
        net.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        gen.set_state(saved["generator"].cpu())
        tables, start, update, seconds = saved["tables"], saved["epoch"] + 1, saved["update"], saved["seconds"]
    tr.atomic_json(out / "run.json", {"step": "4D-2", **identity, "config_hash": config_hash, "pressure_source": source, "constrained": constrained,
                                      "objective": objective, "oracle": objective == "supervised", "f_fixed": 1.0, "u_scale": u_scale,
                                      "trainable_parameters": sum(p.numel() for p in net.parameters()), "frozen_network_sha256": frozen_hash,
                                      "correction_init_fingerprints_sha256": p2.correction_fingerprint(model), "batch_order_sha256": tr.digest(orders),
                                      "environment": pc.env_info(device), "git": pc.git_info(HERE), "command": " ".join(sys.argv)})

    @torch.no_grad()
    def evaluate(split, maps_for=()):
        rows, maps = [], {}
        den = (grid64.B * grid64.B).sum()
        t = goal[split].double()
        for i in range(len(P[split])):
            raw = correction(net, P[split][i:i + 1], perm[split][i:i + 1], xy).double()
            app = apply(raw, grid64)[0]
            u, a = P[split][i:i + 1].double() * u_scale, perm[split][i:i + 1].double()
            r = dp.operator(u, a)[0] - 1.0
            res = r + app
            proj = lambda x: float(wf.coverage_matched_A(x[None], grid64.V)[0].square().sum() / den)  # noqa: E731
            truth = ds[split].u_phys[idx[split][i]].astype(np.float64)
            operator_gap = dp.operator(torch.from_numpy(truth)[None].to(device), a)[0] - 1.0 + t
            row = {"index": idx[split][i], "pointwise_residual_mse": float(res.square().mean()), "projected_residual": proj(res),
                   "known_residual_projected": proj(r), "simulated_field_operator_discrepancy_rms": float(operator_gap.square().mean().sqrt()),
                   "pressure_rel_l2": float(np.linalg.norm(u[0].cpu().numpy() - truth) / np.linalg.norm(truth)),
                   **d4.field_stats("raw", raw[0], W64), **d4.field_stats("applied", app, W64),
                   **d4.recovery("corr_vs_true", app, t, grid64), **observer.norms(app - t)}
            rows.append(row)
            if i in maps_for:
                maps[f"{split}{i}_learned_raw"] = raw[0].float().cpu().numpy()
                maps[f"{split}{i}_learned_applied"] = app.float().cpu().numpy()
                maps[f"{split}{i}_target"] = t.float().cpu().numpy()
        summary = {}
        for k in rows[0]:
            vals = [r[k] for r in rows if r[k] is not None]
            if k != "index":
                summary[k] = float(np.mean(vals)) if vals else None
        return summary, rows, maps

    eval_epochs = tr.diag_epochs(epochs)
    if start == 1:
        tables["diagnostics"].append({"epoch": 0, "update": 0, "split": "val", **evaluate("val")[0]})
    B32 = grid32.B
    den32 = (B32 * B32).sum()
    for epoch in range(start, epochs + 1):
        te = time.perf_counter()
        batches = orders[epoch - 1]
        theta = torch.cat([p.detach().flatten() for p in net.parameters()]).clone()
        acc, first = [], len(tables["updates"])
        optimizer.zero_grad(set_to_none=True)
        for bi, ids in enumerate(batches):
            pick = torch.randperm(len(ids), generator=gen)[:min(args.pde_batch_size, len(ids))]
            sel = torch.tensor([ids[int(k)] for k in pick], device=device)
            a = perm["train"][sel]
            app = apply(correction(net, P["train"][sel], a, xy), grid32)
            if objective == "supervised":
                loss = (app - goal["train"]).square().mean()
            else:
                R = A["train"][sel] - B32 + wf.coverage_matched_A(app, grid32.V)
                loss = args.w_pde * (((R * R).sum(1) / den32).mean() + args.w_delta_reg * app.square().mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            (loss / args.grad_accum).backward()
            acc.append(float(loss.detach()))
            if (bi + 1) % args.grad_accum and bi + 1 != len(batches):
                continue
            pre = float(torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sched.step()
            update += 1
            tables["updates"].append({"update": update, "epoch": epoch, "loss": sum(acc) / len(acc), "grad_norm": pre, "clipped": int(pre + 1e-6 > args.grad_clip)})
            acc = []
        rows = tables["updates"][first:]
        step = torch.cat([p.detach().flatten() for p in net.parameters()]) - theta
        seconds += time.perf_counter() - te
        tables["history"].append({"epoch": epoch, "update": update, "loss": sum(r["loss"] for r in rows) / len(rows),
                                  "grad_norm": sum(r["grad_norm"] for r in rows) / len(rows), "parameter_update_norm": float(step.norm()),
                                  "parameter_norm": float(torch.cat([p.detach().flatten() for p in net.parameters()]).norm()), "seconds": time.perf_counter() - te})
        if epoch in eval_epochs:
            summ = evaluate("val")[0]
            tables["diagnostics"].append({"epoch": epoch, "update": update, "split": "val", **summ})
            print(f"epoch {epoch:3d}/{epochs}  loss {tables['history'][-1]['loss']:.3e}  val rel L2 {summ['corr_vs_true_rel_l2']}  "
                  f"pearson {summ['corr_vs_true_pearson']}", flush=True)
        for k, v in tables.items():
            c4.write_csv(out / f"{k}.csv", v)
        torch.save({"config_hash": config_hash, "epoch": epoch, "update": update, "seconds": seconds, "net": net.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": sched.state_dict(), "generator": gen.get_state(), "tables": tables}, out / "resume.tmp")
        os.replace(out / "resume.tmp", resume)
        tr.atomic_json(out / "status.json", {"state": "running", "epoch": epoch, "of": epochs, "at": time.strftime("%F %T")})
        if cli.stop_after_epoch and epoch >= cli.stop_after_epoch:
            raise KeyboardInterrupt("stopped on request (resume test)")

    final, per_field, maps = {}, [], {}
    for split in idx:
        summ, rows, got = evaluate(split, d.MAP_SAMPLES.get(split, ()))
        final[split] = summ
        per_field += [{"split": split, **r} for r in rows]
        maps.update(got)
    c4.write_csv(out / "final_per_field.csv", per_field)
    np.savez_compressed(out / "correction_maps.npz", **maps)
    after = None if frozen is None else p2.backbone_hash(frozen)
    if after != frozen_hash:
        raise RuntimeError("the frozen pressure network changed")
    torch.save({"net": net.state_dict(), "config_hash": config_hash}, out / "final.pt")
    result = {"step": "4D-2", "status": "complete", "config": cli.config, "epsilon": cli.epsilon, "config_hash": config_hash,
              "epochs_run": epochs, "correction_updates": update, "source_updates": 0, "network_updates": 0, "f_fixed": 1.0,
              "frozen_network_sha256_before": frozen_hash, "frozen_network_sha256_after": after,
              "parameter_change_norm": float((torch.cat([p.detach().flatten() for p in net.parameters()]) - state0).norm()),
              "post_training_diagnostics": final, "train_seconds": seconds,
              "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None}
    pc.finite_or_raise(result, "result")
    tr.atomic_json(out / "result.json", result)
    tr.atomic_json(out / "status.json", {"state": "complete", "epoch": epochs, "of": epochs, "at": time.strftime("%F %T")})
    resume.unlink(missing_ok=True)
    print("RESULT " + json.dumps({"tag": out.name, "val_rel_l2": final["val"]["corr_vs_true_rel_l2"], "val_pearson": final["val"]["corr_vs_true_pearson"]}), flush=True)
    return 0


def main(argv=None) -> int:
    return run(make_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

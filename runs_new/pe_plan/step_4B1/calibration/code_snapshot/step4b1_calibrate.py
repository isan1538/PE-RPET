#!/usr/bin/env python3
"""Step 4B-1: verification and gradient calibration at the pretrained PET checkpoint. NO TRAINING: no optimizer is
created, no parameter or source value is changed, no gradient is clipped. Training split only for calibration.

Calibration batch = one optimizer-update group exactly as in training: grad_accum (2) microbatches of batch_size (4) in
the training DataLoader order of epoch 1 (seed 0); data and boundary losses use all 4 samples of a microbatch, physics
uses the first pde_batch_size (2) of them; the group gradient is the mean of the microbatch gradients.
Primary mode: eval (no dropout; same convention as the earlier gradient diagnostics). Secondary: train (dropout on,
same seed for every configuration). Existing outputs are never overwritten."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, default_collate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import pe_plan_step2 as p2  # noqa: E402
import pe_plan_step3 as p3  # noqa: E402
import step4b1_verify as v1b  # noqa: E402
import step4b_physics as ph  # noqa: E402
import step4a_verify as ver  # noqa: E402
import weak_form as wf  # noqa: E402
from data_utils import SparseDarcyDataset, boundary_indices, compute_train_u_scale  # noqa: E402

PRETRAINED_SHA = "e1ff15d83fb4387d66ff34d04bc50b1101ea2f199f893b0979679b1a884518ae"
ARCHS = ("pet", "rpet")
F_INITS = (0.936, 2.0)
TARGETS = (0.01, 0.05, 0.1, 0.5, 1.0)
FIXED = (1e-5, 1e-4, 1e-3, 1e-2)
REF_LAMBDA = 1e-5  # Step 1B PET strong form
TINY = 1e-30
RUN_JSON = {"pet": "step_2/pet/pet_f0.936/seed_0/run.json", "rpet": "step_3/rpet/rpetAEzm_f0.936/seed_0/run.json"}
FILES_HASHED = ("step4b1_calibrate.py", "step4b1_verify.py", "step4b_physics.py", "weak_form.py", "step4a_verify.py",
                "darcy_pe.py", "pe_plan_step2.py", "pe_plan_step3.py", "pe_plan_common.py")


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def state_hash(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------ models
def load_args(runs_root: Path, arch: str, a) -> tuple[argparse.Namespace, dict]:
    rj = json.loads((runs_root / RUN_JSON[arch]).read_text(encoding="utf-8"))
    args = argparse.Namespace(**rj["args"])
    args.exclude_jump_cells = False  # Step 4B formulations use the full domain
    if a.tiny:
        for k, v in dict(d_model=16, heads=2, pet_layers=1, green_modes=4, query_dim=16, inr_width=16, inr_depth=2,
                         hyper_hidden=16).items():
            setattr(args, k, v)
    args.num_workers = a.num_workers
    return args, rj


def build(args, ck, device):
    """Exactly the Step 2/3 initialisation: built in a forked RNG, corrections re-initialised in seeded forks."""
    forks = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=forks):
        model = dp.build_model(args)
    p2.reinit_correction(model, args.seed, forks)
    model = model.to(device)
    info = dp.load_weights(model, ck)
    expected = sorted(k for k in model.state_dict() if k.startswith((p2.ATT, p2.EQ)))
    if sorted(info["missing"]) != expected or info["unexpected"]:
        raise RuntimeError(f"checkpoint load: missing {info['missing']} unexpected {info['unexpected']}")
    return model


def param_groups(model):
    named = list(model.named_parameters())
    params = [p for _, p in named]
    group = ["attention" if n.startswith(p2.ATT) else "equation" if n.startswith(p2.EQ) else "backbone" for n, _ in named]
    return params, group


def flat_group(grads, params, group, name):
    part = [(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p, gr in zip(grads, params, group) if gr == name]
    return torch.cat(part).double() if part else torch.zeros(0, dtype=torch.float64, device=params[0].device)


# ------------------------------------------------------------------------------------ one microbatch
def microbatch_terms(args, model, batch, coords, sparse_idx, u_scale, grids, mode_train: bool, seed: int, f64: bool):
    """Forward once; return {term name: (grads per parameter, dlogf, loss value)} plus correction diagnostics."""
    model.train(mode_train)
    torch.manual_seed(seed)
    params, _ = param_groups(model)
    pred = dp.predict_points(model, batch, coords[sparse_idx], max(args.query_chunk_size, len(sparse_idx)))
    data = F.mse_loss(pred[:, :args.n_obs].float(), batch["ctx_feat"][..., 0].float())
    bc = (pred[:, args.n_obs:].float() * u_scale).square().mean()
    k = min(args.pde_batch_size, batch["u"].shape[0])
    pb = {key: v[:k] for key, v in batch.items()}
    n = args.resolution
    full = dp.predict_points(model, pb, coords, args.query_chunk_size).reshape(k, n, n)
    a32 = pb["a"].float()
    eq = model.equation_correction
    delta = None if eq is None else p3.delta_of3(model, full, a32, coords, n)
    out, diag = {}, []

    def grads(value, extra=()):
        return torch.autograd.grad(value, list(params) + list(extra), retain_graph=True, allow_unused=True)

    out["data"] = (grads(data), 0.0, float(data))
    out["bc"] = (grads(bc), 0.0, float(bc))
    dtypes = (("", torch.float32),) + ((("f64_", torch.float64),) if f64 else ())
    for prefix, dtype in dtypes:
        u = full.to(dtype) * u_scale
        a = pb["a"].to(dtype)
        d = None if delta is None else delta.to(dtype)
        for form in ph.FORMS:
            for f_init in F_INITS:
                fp = dp.FParam(f_init).to(full.device)
                t = ph.physics_terms(form, u, a, fp().to(dtype), d, grids[dtype], args.w_delta_reg)
                parts = (("total", t["res"] + t["pen"]),) if prefix else \
                    (("res", t["res"]), ("pen", t["pen"]), ("total", t["res"] + t["pen"]))
                for part, value in parts:
                    if value.requires_grad:
                        g = grads(value, (fp.log_f,))
                        gp, gf = g[:-1], (0.0 if g[-1] is None else float(g[-1]))
                    else:
                        gp, gf = [None] * len(params), 0.0
                    out[f"{prefix}{form}|{f_init}|{part}"] = (gp, gf, float(value))
                if not prefix and d is not None:
                    raw, dc = d.detach().double(), t["delta_c"].detach().double()
                    ident = 0.0
                    if t["C"] is not None:
                        c, B = t["C"].detach().double(), grids[dtype].B.double()
                        den = float((c * B).abs().sum())
                        ident = 0.0 if den == 0 else float((c * B).sum(1).abs().max()) / den
                    diag.append({"form": form, "f_init": f_init, "raw_mean": float(raw.mean()), "raw_rms": float(raw.square().mean().sqrt()),
                                 "raw_std": float(raw.std()), "centered_mean": float(dc.mean()), "centered_rms": float(dc.square().mean().sqrt()),
                                 "centered_std": float(dc.std()), "sum_B_C_relative": ident})
    return out, diag, full.detach(), pb


def add_terms(acc, out, params, weight):
    for key, (g, gf, val) in out.items():
        g = [torch.zeros_like(p) if x is None else x.detach() for x, p in zip(g, params)]
        if key not in acc:
            acc[key] = [[x * weight for x in g], gf * weight, val * weight]
        else:
            acc[key][0] = [s + x * weight for s, x in zip(acc[key][0], g)]
            acc[key][1] += gf * weight
            acc[key][2] += val * weight


# ------------------------------------------------------------------------------------ rows of one batch
def batch_rows(args, acc, params, group, meta):
    vec = lambda key, gr: flat_group(acc[key][0], params, group, gr)  # noqa: E731
    wd, wb = args.w_data, args.w_bc
    obs = {gr: wd * vec("data", gr) + wb * vec("bc", gr) for gr in ("backbone", "attention", "equation")}
    n_par = {gr: int(obs[gr].numel()) for gr in obs}
    g_obs = obs["backbone"]
    obs_norm = float(g_obs.norm())
    per, src = [], []
    for form in ph.FORMS:
        for f_init in F_INITS:
            key = lambda part: f"{form}|{f_init}|{part}"  # noqa: E731
            g = vec(key("total"), "backbone")
            nrm = float(g.norm())
            full_total = torch.cat([vec(key("total"), gr) for gr in ("backbone", "attention", "equation")])
            full_obs = torch.cat([obs[gr] for gr in ("backbone", "attention", "equation")])
            valid = math.isfinite(nrm) and math.isfinite(obs_norm) and nrm > TINY and obs_norm > TINY
            cos = float(torch.dot(g_obs, g) / (obs_norm * nrm)) if valid else None
            rec = {**meta, "config": ph.CONFIGS[(meta["arch"], form)], "formulation": form, "f_init": f_init,
                   "loss_data_normalized": acc["data"][2], "loss_bc_physical": acc["bc"][2], "loss_obs_weighted": wd * acc["data"][2] + wb * acc["bc"][2],
                   "loss_physics_total": acc[key("total")][2], "loss_physics_residual": acc[key("res")][2], "loss_correction_penalty": acc[key("pen")][2],
                   "gnorm_data": float(vec("data", "backbone").norm()), "gnorm_bc": float(vec("bc", "backbone").norm()), "gnorm_obs": obs_norm,
                   "gnorm_physics_residual": float(vec(key("res"), "backbone").norm()), "gnorm_penalty": float(vec(key("pen"), "backbone").norm()),
                   "gnorm_physics": nrm, "cosine_obs_physics": cos, "dL_dlogf": acc[key("total")][1],
                   "gnorm_attention_obs": float(obs["attention"].norm()), "gnorm_attention_physics": float(vec(key("total"), "attention").norm()),
                   "gnorm_equation_obs": float(obs["equation"].norm()), "gnorm_equation_physics": float(vec(key("total"), "equation").norm()),
                   "gnorm_equation_penalty": float(vec(key("pen"), "equation").norm()),
                   "gnorm_full_network_obs": float(full_obs.norm()), "gnorm_full_network_physics": float(full_total.norm()),
                   "n_params_backbone": n_par["backbone"], "n_params_attention": n_par["attention"], "n_params_equation": n_par["equation"],
                   "R_raw": nrm / obs_norm if valid else None, "valid": valid,
                   "all_finite": bool(torch.isfinite(full_total).all() and torch.isfinite(full_obs).all())}
            per.append(rec)
            src.append({**meta, "config": rec["config"], "formulation": form, "f_init": f_init,
                        "dL_dlogf_physics": acc[key("total")][1], "dL_dlogf_observation": 0.0,
                        "loss_physics_total": rec["loss_physics_total"]})
    return per, src


def stats_row(values):
    x = np.array([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if len(x) == 0:
        return {"n_valid": 0}
    q25, med, q75 = np.percentile(x, [25, 50, 75])
    return {"n_valid": len(x), "mean": float(x.mean()), "median": float(med), "std": float(x.std()), "min": float(x.min()),
            "max": float(x.max()), "q25": float(q25), "q75": float(q75), "iqr": float(q75 - q25)}


def grouped(rows, keys, value_names):
    """Summaries per group; f_init reported separately and pooled ('both')."""
    out = []
    for pooled in (False, True):
        groups: dict = {}
        for r in rows:
            g = tuple("both" if (pooled and k == "f_init") else r[k] for k in keys)
            groups.setdefault(g, []).append(r)
        for g, rs in groups.items():
            for name in value_names:
                out.append({**dict(zip(keys, g)), "quantity": name, **stats_row([r.get(name) for r in rs])})
    return out


def candidates(per):
    ratios, cand, ref = [], [], []
    by = {(r["mode"], r["batch"], r["arch"], r["formulation"], r["f_init"]): r for r in per}
    for r in per:
        base = {k: r[k] for k in ("mode", "batch", "arch", "config", "formulation", "f_init", "valid")}
        ratios.append({**base, "R_raw": r["R_raw"], **{f"R_at_lambda_{lam:g}": (lam * r["R_raw"] if r["valid"] else None) for lam in FIXED}})
        cand.append({**base, **{f"lambda_for_R_{t:g}": (t / r["R_raw"] if r["valid"] else None) for t in TARGETS}})
        pet_a = by[(r["mode"], r["batch"], "pet", "strong", r["f_init"])]
        pet_same = by[(r["mode"], r["batch"], "pet", r["formulation"], r["f_init"])]
        ok = r["valid"] and pet_a["valid"] and pet_same["valid"]
        r_ref = REF_LAMBDA * pet_a["R_raw"] if pet_a["valid"] else None
        ref.append({**base, "valid": ok, "R_reference_step1B_1e-5": r_ref,
                    "lambda_equivalent_own_gradient": r_ref / r["R_raw"] if ok else None,
                    "lambda_equivalent_pet_reference": r_ref / pet_same["R_raw"] if ok else None,
                    "R_of_this_config_at_pet_reference_lambda": (r_ref / pet_same["R_raw"]) * r["R_raw"] if ok else None})
    return ratios, cand, ref


def shared_candidates(per):
    """One lambda per formulation from the PET rows (median over batches and BOTH f_init), and the ratio it gives R-PET."""
    out = []
    for mode in sorted({r["mode"] for r in per}):
        for form in ph.FORMS:
            pet = [r for r in per if r["mode"] == mode and r["arch"] == "pet" and r["formulation"] == form and r["valid"]]
            rpet = [r for r in per if r["mode"] == mode and r["arch"] == "rpet" and r["formulation"] == form and r["valid"]]
            for t in TARGETS:
                if not pet or not rpet:
                    continue
                lam = float(np.median([t / r["R_raw"] for r in pet]))
                out.append({"mode": mode, "formulation": form, "R_target": t, "lambda_shared_from_pet_median": lam,
                            "median_R_pet": float(np.median([lam * r["R_raw"] for r in pet])),
                            "median_R_rpet": float(np.median([lam * r["R_raw"] for r in rpet]))})
    return out


# ------------------------------------------------------------------------------------ program
def fail_if(rows, where):
    bad = [r for r in rows if r["status"] == "FAIL"]
    if bad:
        for r in bad:
            print("FAIL " + json.dumps(r), flush=True)
        raise SystemExit(f"STOP: {len(bad)} failed check(s) in {where}")


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--pretrained", required=True)
    p.add_argument("--runs_root", default=str(HERE.parent.parent / "runs_new" / "pe_plan"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--n_batches", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4, help="4 reproduces the training batch order")
    p.add_argument("--verify_only", action="store_true")
    p.add_argument("--skip_modes", default="", help="SMOKE TEST ONLY: 'train' to skip the dropout mode")
    p.add_argument("--tiny", action="store_true", help="SMOKE TEST ONLY: tiny stand-in architecture")
    p.add_argument("--pretrained_sha", default=PRETRAINED_SHA)
    return p


def run(a) -> int:
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to write into non-empty directory {out}")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    t0 = time.time()
    status = lambda state, **kw: (out / "status.json").write_text(json.dumps({"state": state, "at": time.strftime("%F %T"), **kw}), encoding="utf-8")
    status("verifying")
    (out / "commands.txt").write_text(f"cwd: {Path.cwd()}\n{sys.executable} {' '.join(sys.argv)}\n", encoding="utf-8")
    runs_root = Path(a.runs_root)
    ck_path = Path(a.pretrained)
    sha = pc.sha256_file(ck_path)
    if sha != a.pretrained_sha:
        raise SystemExit(f"pretrained checkpoint sha256 {sha} != {a.pretrained_sha}; refusing to substitute")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    args, rjson, models = {}, {}, {}
    for arch in ARCHS:
        args[arch], rjson[arch] = load_args(runs_root, arch, a)
        models[arch] = build(args[arch], ck, device)
    n = args["pet"].resolution
    u_scale = compute_train_u_scale(a.data_path, n)
    ds = {s: SparseDarcyDataset(a.data_path, s, n, args["pet"].n_obs, args["pet"].sensor_seed, u_scale) for s in ("train", "val")}
    coords = torch.from_numpy(ds["train"].coords).to(device)
    obs_idx = torch.from_numpy(ds["train"].obs_idx).to(device)
    sparse_idx = torch.cat([obs_idx, boundary_indices(n, device)])
    grids = {dt: ph.Grid4B(n, dt, device) for dt in (torch.float32, torch.float64)}
    hashes_before = {arch: state_hash(models[arch]) for arch in ARCHS}

    # ---- verification: operators (A-L, O manufactured, P) ---------------------------------------
    checks = v1b.run_all(device)
    write_csv(out / "verification.csv", checks)
    print(f"operator checks: {sum(r['status'] == 'PASS' for r in checks)} PASS, {sum(r['status'] == 'FAIL' for r in checks)} FAIL ({time.time() - t0:.0f}s)", flush=True)

    # ---- verification: checkpoints (M, A, B/C, K, N) --------------------------------------------
    equivalence = []
    idx = list(range(8))
    u_true = torch.from_numpy(ds["train"].u_phys[idx]).double().to(device)
    a_true = torch.from_numpy(ds["train"].a[idx]).double().to(device)
    per_field = runs_root / "step_4A" / "diagnostic" / "per_field.csv"
    equivalence += v1b.check_4a_reproduction(per_field, "train", u_true, a_true, device)
    matching = {"pretrained_sha256": sha, "tiny_stand_in": a.tiny, "architectures": {}}
    preds = {}
    for arch in ARCHS:
        m, ar = models[arch].eval(), args[arch]
        val_batch = pc.to_device(default_collate([ds["val"][0], ds["val"][1]]), device)
        with torch.no_grad():
            p = dp.predict_points(m, val_batch, coords, ar.query_chunk_size).float().cpu()
        preds[arch] = p
        info = {"backbone_sha256": p2.backbone_hash(m), "correction_fingerprints": p2.correction_fingerprint(m),
                "prediction_sha256_val01": hashlib.sha256(p.numpy().tobytes()).hexdigest(),
                "parameters": sum(x.numel() for x in m.parameters()), "state_sha256": hashes_before[arch]}
        rj = rjson[arch]
        info["matches_saved_run"] = None if a.tiny else {
            "run_json": RUN_JSON[arch], "backbone": info["backbone_sha256"] == rj.get("backbone_sha256_at_init"),
            "correction_init": info["correction_fingerprints"] == rj.get("correction_init_fingerprints_sha256"),
            "prediction": info["prediction_sha256_val01"] == rj["init_equivalence_with_plain_pet"]["prediction_sha256"],
            "data": pc.sha256_file(a.data_path) == rj.get("data_sha256"),
            "sensors": hashlib.sha256(ds["train"].obs_idx.tobytes()).hexdigest() == rj.get("obs_idx_sha256")}
        matching["architectures"][arch] = info
        for name, ok in (info["matches_saved_run"] or {}).items():
            if name != "run_json":
                equivalence.append(ver.row("M", f"{arch}: {name} equals the saved Step {'3' if arch == 'rpet' else '2'} run", float(ok), "== 1", bool(ok)))
    equivalence.append(ver.row("M", "PET and R-PET initial predictions bitwise equal", float(torch.equal(preds["pet"], preds["rpet"])), "== 1", bool(torch.equal(preds["pet"], preds["rpet"]))))
    bb = [matching["architectures"][x]["backbone_sha256"] for x in ARCHS]
    equivalence.append(ver.row("M", "PET and R-PET backbone weights identical", float(bb[0] == bb[1]), "== 1", bb[0] == bb[1]))
    # A: the training loss code on one sample, full domain
    one = pc.to_device(default_collate([ds["train"][0]]), device)
    for arch in ARCHS:
        m, ar = models[arch].eval(), args[arch]
        fp = dp.FParam(0.936).to(device)
        if arch == "pet":
            _, old, _, _ = dp.losses(ar, m, fp, one, coords, sparse_idx, u_scale, True)
        else:
            _, old, _, _ = p3.losses3(ar, m, fp, one, coords, sparse_idx, u_scale, True, True)
        full = dp.predict_points(m, one, coords, ar.query_chunk_size).reshape(1, n, n)
        d = None if m.equation_correction is None else p3.delta_of3(m, full, one["a"].float(), coords, n)
        t = ph.physics_terms("strong", full.float() * u_scale, one["a"].float(), fp(), d, grids[torch.float32], ar.w_delta_reg)
        new = t["res"] + t["pen"]
        equivalence.append(ver.le("A", f"{arch}: strong full-domain loss equals the existing training loss code, relative", abs(float(new - old)) / abs(float(old)), 1e-6))
        params, _ = param_groups(m)
        g_old = torch.cat([x.reshape(-1) for x in torch.autograd.grad(old, params, allow_unused=True, materialize_grads=True)]).double()
        g_new = torch.cat([x.reshape(-1) for x in torch.autograd.grad(new, params, allow_unused=True, materialize_grads=True)]).double()
        equivalence.append(ver.le("A", f"{arch}: strong gradient equals the existing code, ||diff||/||old||", float((g_new - g_old).norm() / g_old.norm()), 1e-5))
    # B/C on frozen predictions of the pretrained model; K: chunked network evaluation
    with torch.no_grad():
        eight = pc.to_device(default_collate([ds["train"][i] for i in idx]), device)
        u_pred = (dp.predict_points(models["pet"].eval(), eight, coords, args["pet"].query_chunk_size).float() * u_scale).reshape(8, n, n).double()
        if not a.tiny:
            equivalence += v1b.check_4a_reproduction(per_field, "train", u_pred, a_true, device, model="pretrained_pet", tol=1e-6)
        whole = dp.predict_points(models["rpet"].eval(), one, coords, args["rpet"].query_chunk_size)
        parts = dp.predict_points(models["rpet"], one, coords, 333)
        equivalence.append(ver.le("K", "query-chunked prediction (333) vs default, max abs diff", float((whole - parts).abs().max()), 1e-5))
        net = copy.deepcopy(models["rpet"])
        for layer in net.equation_correction.net:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.add_(0.05)  # non-zero correction, on a copy, only for this check
        fld = whole.reshape(1, n, n)
        d0 = p3.delta_of3(net, fld, one["a"].float(), coords, n)
        d1 = p3.delta_of3(net, fld, one["a"].float(), coords, n, cell_chunk=1234)
        equivalence.append(ver.le("K", "cell-chunked correction (1234) vs unchunked, max abs diff / max", float((d0 - d1).abs().max() / d0.abs().max()), 1e-5))
    # N: observation loss does not reach the source
    fp = dp.FParam(2.0).to(device)
    m = models["pet"].eval()
    pred = dp.predict_points(m, one, coords[sparse_idx], len(sparse_idx))
    obs_loss = F.mse_loss(pred[:, :args["pet"].n_obs].float(), one["ctx_feat"][..., 0].float())
    (gf,) = torch.autograd.grad(obs_loss, fp.log_f, allow_unused=True)
    equivalence.append(ver.row("N", "observation loss has no gradient on log_f", float(gf is None), "== 1", gf is None))
    write_csv(out / "formulation_equivalence.csv", equivalence)
    print(f"checkpoint checks: {sum(r['status'] == 'PASS' for r in equivalence)} PASS, {sum(r['status'] == 'FAIL' for r in equivalence)} FAIL ({time.time() - t0:.0f}s)", flush=True)
    (out / "checkpoint_matching.json").write_text(json.dumps(matching, indent=2), encoding="utf-8")
    fail_if(checks, "operator verification")
    fail_if(equivalence, "checkpoint verification")

    # ---- batches: the training DataLoader order of epoch 1 ---------------------------------------
    tr = args["pet"]
    loader = DataLoader(list(range(len(ds["train"]))), batch_size=tr.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(tr.seed), num_workers=tr.num_workers,
                        persistent_workers=tr.num_workers > 0)
    micro = []
    for ids in loader:
        micro.append([int(i) for i in ids])
        if len(micro) == a.n_batches * tr.grad_accum:
            break
    batches = [micro[i:i + tr.grad_accum] for i in range(0, len(micro), tr.grad_accum)]
    modes = ["eval"] + ([] if a.skip_modes == "train" else ["train"])
    config = {"stage": "4B-1 calibration", "training": False, "optimizer_updates": 0, "seed": tr.seed, "n_batches": len(batches),
              "batch_definition": "one update group = grad_accum microbatches; physics on the first pde_batch_size of each",
              "batch_ids": batches, "modes": modes, "f_init": list(F_INITS), "R_targets": list(TARGETS), "fixed_lambdas": list(FIXED),
              "reference_lambda_step1B": REF_LAMBDA, "w_data": tr.w_data, "w_bc": tr.w_bc, "w_delta_reg": tr.w_delta_reg,
              "batch_size": tr.batch_size, "grad_accum": tr.grad_accum, "pde_batch_size": tr.pde_batch_size, "dropout": tr.dropout,
              "network_precision": "float32", "physics_precision_primary": "float32", "physics_precision_reference": "float64",
              "spatial_masks": {"strong": "all 139x139 interior nodes, uniform", "projected_and_weak": "46 Step 4A test functions, full domain",
                                "penalty": "uniform mean over interior nodes of delta_c^2, inside the physics objective"},
              "test_function_table_sha256": hashlib.sha256(json.dumps(wf.test_function_table(), sort_keys=True).encode()).hexdigest(),
              "u_scale": u_scale, "n_obs": tr.n_obs, "sensor_seed": tr.sensor_seed,
              "data_sha256": pc.sha256_file(a.data_path), "pretrained_sha256": sha,
              "obs_idx_sha256": hashlib.sha256(ds["train"].obs_idx.tobytes()).hexdigest(),
              "trainable_parameters": {arch: {"network": sum(p.numel() for p in models[arch].parameters()),
                                              **{g: sum(p.numel() for p, gr in zip(*param_groups(models[arch])) if gr == g)
                                                 for g in ("backbone", "attention", "equation")}, "source": 1} for arch in ARCHS},
              "splits_used": {"calibration": "train", "matching_hash_only": "val[0:2]", "test": "not read"},
              "script_sha256": pc.script_hashes([HERE / f for f in FILES_HASHED]), "git": pc.git_info(HERE),
              "environment": pc.env_info(device), "tiny_stand_in": a.tiny, "verify_only": bool(a.verify_only),
              "step1B_reusability": {"same": "PET, full-domain strong form, seed 0, same checkpoint, 60 epochs",
                                     "differs": "f_init 0.936 only; trainer darcy_pe_v2 builds the model on the global random stream, "
                                                "so dropout masks and physics subsampling differ from a fork_rng trainer"}}
    (out / "calibration_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if a.verify_only:
        status("complete", verify_only=True)
        print(f"VERIFY ONLY complete ({time.time() - t0:.0f}s) -> {out}", flush=True)
        return 0

    # ---- calibration ------------------------------------------------------------------------------
    per, src, corr, prec = [], [], [], []
    for mode in modes:
        for bi, group_ids in enumerate(batches):
            for arch in ARCHS:
                model, ar = models[arch], args[arch]
                params, group = param_groups(model)
                acc: dict = {}
                for mi, ids in enumerate(group_ids):
                    batch = pc.to_device(default_collate([ds["train"][i] for i in ids]), device)
                    terms, diag, _, _ = microbatch_terms(ar, model, batch, coords, sparse_idx, u_scale, grids,
                                                         mode == "train", 1000 + bi * len(group_ids) + mi, mode == "eval")
                    add_terms(acc, terms, params, 1.0 / len(group_ids))
                    corr += [{"mode": mode, "batch": bi, "microbatch": mi, "arch": arch,
                              "config": ph.CONFIGS[(arch, r["form"])], **r} for r in diag]
                meta = {"mode": mode, "batch": bi, "arch": arch}
                p_rows, s_rows = batch_rows(ar, acc, params, group, meta)
                per += p_rows
                src += s_rows
                if mode == "eval":
                    for form in ph.FORMS:
                        for f_init in F_INITS:
                            k32, k64 = f"{form}|{f_init}|total", f"f64_{form}|{f_init}|total"
                            g32, g64 = flat_group(acc[k32][0], params, group, "backbone"), flat_group(acc[k64][0], params, group, "backbone")
                            v32, v64 = acc[k32][2], acc[k64][2]
                            prec.append({**meta, "formulation": form, "f_init": f_init, "loss_float32": v32, "loss_float64": v64,
                                         "loss_rel_diff": abs(v32 - v64) / abs(v64), "gnorm_float32": float(g32.norm()), "gnorm_float64": float(g64.norm()),
                                         "grad_rel_diff": float((g32 - g64).norm() / g64.norm()),
                                         "grad_cosine": float(torch.dot(g32, g64) / (g32.norm() * g64.norm())),
                                         "dlogf_float32": acc[k32][1], "dlogf_float64": acc[k64][1]})
                del acc
            write_csv(out / "calibration_per_batch.csv", per)
            status("running", mode=mode, batch=bi)
            print(f"{mode} batch {bi + 1}/{len(batches)} ({time.time() - t0:.0f}s)", flush=True)

    ratios, cand, ref = candidates(per)
    names = ["loss_data_normalized", "loss_bc_physical", "loss_physics_total", "loss_physics_residual", "loss_correction_penalty",
             "gnorm_data", "gnorm_bc", "gnorm_obs", "gnorm_physics_residual", "gnorm_penalty", "gnorm_physics", "cosine_obs_physics",
             "dL_dlogf", "gnorm_attention_obs", "gnorm_attention_physics", "gnorm_equation_obs", "gnorm_equation_physics",
             "gnorm_full_network_obs", "gnorm_full_network_physics", "R_raw"]
    keys = ["mode", "arch", "config", "formulation", "f_init"]
    write_csv(out / "calibration_summary.csv", grouped(per, keys, names))
    write_csv(out / "gradient_ratios.csv", ratios)
    write_csv(out / "candidate_weights.csv", cand)
    write_csv(out / "candidate_weights_summary.csv", grouped(cand, keys, [f"lambda_for_R_{t:g}" for t in TARGETS]))
    write_csv(out / "candidate_weights_shared.csv", shared_candidates(per))
    write_csv(out / "matched_reference_weights.csv", ref)
    ref_sum = grouped(ref, keys, ["lambda_equivalent_own_gradient", "lambda_equivalent_pet_reference", "R_of_this_config_at_pet_reference_lambda"])
    write_csv(out / "matched_reference_summary.csv", ref_sum)
    write_csv(out / "gradient_cosines.csv", [{k: r[k] for k in ("mode", "batch", "arch", "config", "formulation", "f_init", "cosine_obs_physics")} for r in per])
    write_csv(out / "source_gradients.csv", src)
    write_csv(out / "correction_diagnostics.csv", corr)
    write_csv(out / "precision_comparison.csv", prec)

    # ---- Q: nothing changed -----------------------------------------------------------------------
    after = {arch: state_hash(models[arch]) for arch in ARCHS}
    q = [ver.row("Q", f"{arch}: network weights bitwise unchanged", float(after[arch] == hashes_before[arch]), "== 1", after[arch] == hashes_before[arch]) for arch in ARCHS]
    q.append(ver.row("Q", "pretrained checkpoint file unchanged", float(pc.sha256_file(ck_path) == sha), "== 1", pc.sha256_file(ck_path) == sha))
    finite = all(r["all_finite"] for r in per)
    q.append(ver.row("P", "all calibration gradients finite", float(finite), "== 1", finite))
    q.append(ver.row("P", "rows with an invalid (zero or non-finite) gradient ratio", sum(not r["valid"] for r in per)))
    write_csv(out / "formulation_equivalence.csv", equivalence + q)
    fail_if(q, "post-calibration checks")

    lines = ["# Step 4B-1 raw calibration values (medians over batches; no selection, no interpretation)", "",
             "Mode eval, shared backbone gradients. R_raw = ||g_phys|| / ||g_obs||.", "",
             "| config | arch | formulation | f_init | R_raw | cos | " + " | ".join(f"lambda R={t:g}" for t in TARGETS) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(TARGETS)]
    for (arch, form), cfg in sorted(ph.CONFIGS.items(), key=lambda kv: kv[1]):
        for f_init in F_INITS:
            rs = [r for r in per if r["mode"] == "eval" and r["arch"] == arch and r["formulation"] == form and r["f_init"] == f_init and r["valid"]]
            if not rs:
                continue
            med = float(np.median([r["R_raw"] for r in rs]))
            cos = float(np.median([r["cosine_obs_physics"] for r in rs]))
            lams = [float(np.median([t / r["R_raw"] for r in rs])) for t in TARGETS]
            lines.append(f"| {cfg} | {arch} | {form} | {f_init} | {med:.4e} | {cos:.4f} | " + " | ".join(f"{x:.4e}" for x in lams) + " |")
    (out / "raw_results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    snap = out / "code_snapshot"
    snap.mkdir()
    for f in FILES_HASHED + ("collect_pe_plan_step4b1.py", "run_pe_plan_step4b1.sh"):
        if (HERE / f).is_file():
            shutil.copy2(HERE / f, snap / f)
    status("complete", verify_only=False)
    print(f"CALIBRATION COMPLETE in {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(make_parser().parse_args()))

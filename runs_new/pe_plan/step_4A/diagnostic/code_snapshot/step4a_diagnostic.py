#!/usr/bin/env python3
"""Step 4A: weak-form Darcy source diagnostic on FROZEN models. No training, no parameter is fitted by a network.

Order: V0-V3 (manufactured) and V4 (true fields) must all pass; only then are checkpoints loaded. Train and val only:
the test arrays are never read. Existing files are never overwritten (the output directory must be empty).

Approved choices: D1 Q1 bilinear weak form, D2 directional harmonic/arithmetic coefficients, D3 46 test functions,
D4 2x2 Gauss, D5 float64 and B_k >= 1e-3, D6 f_LS = sum A_k B_k / sum B_k^2 with max-normalised v_k, D7 centering
weight W = sum_k B_k v_k with the weak-form quadrature, D9 boundary pressure as stored / predicted. D8 not decided."""
from __future__ import annotations

import argparse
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
from torch.utils.data import default_collate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import pe_plan_step2 as p2  # noqa: E402
import step4a_verify as ver  # noqa: E402
import weak_form as wf  # noqa: E402
from data_utils import SparseDarcyDataset, compute_train_u_scale  # noqa: E402

SPLITS = ("train", "val")
PRETRAINED_SHA = "e1ff15d83fb4387d66ff34d04bc50b1101ea2f199f893b0979679b1a884518ae"
MODELS = [  # (name, run directory below runs_new/pe_plan); None = the pretrained PET best.pt
    ("pretrained_pet", None),
    ("step1A_pet", "step_1A/pet/restart_control_wpde0/seed_0"),
    ("step1B_pet_w1e-5", "step_1B/pet/wpde_0.00001/seed_0"),
    ("step1B_pet_w1e-4", "step_1B/pet/wpde_0.0001/seed_0"),
    ("step1B_pet_w1e-3", "step_1B/pet/wpde_0.001/seed_0"),
    ("step1B_pet_w1e-2", "step_1B/pet/wpde_0.01/seed_0"),
    ("step2_pet_f0.936", "step_2/pet/pet_f0.936/seed_0"),
    ("step2_pet_f2.0", "step_2/pet/pet_f2.0/seed_0"),
    ("step2_rpetAE_f0.936", "step_2/rpet/rpetAE_f0.936/seed_0"),
    ("step2_rpetAE_f2.0", "step_2/rpet/rpetAE_f2.0/seed_0"),
    ("step3_rpetAEzm_f0.936", "step_3/rpet/rpetAEzm_f0.936/seed_0"),
    ("step3_rpetAEzm_f2.0", "step_3/rpet/rpetAEzm_f2.0/seed_0"),
]
REPRO_TOL = 1e-4             # relative; frozen predictions must reproduce the values saved by the run
FAM_SETS = ("G", "L35", "L20", "all", "interface_free")


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def stats(x: np.ndarray):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), 0
    return float(x.mean()), float(x.std()), int(len(x))


def family_masks(device):
    fam = [r["family"] for r in wf.test_function_table()]
    out = {name: torch.tensor([f == name for f in fam], device=device) for name in wf.FAMILIES}
    out["all"] = torch.ones(len(fam), dtype=torch.bool, device=device)
    return out


class Grid:
    """Fixed test functions on the data grid."""

    def __init__(self, n: int, device):
        self.n, self.device = n, device
        self.table = wf.test_function_table()
        self.V = wf.test_functions(n, device=device)
        self.B = wf.basis_integrals(self.V)
        self.Vx, self.Vy = wf.gauss_grads(self.V)
        self.W = wf.weak_weight(self.V, self.B)
        self.support = wf.support_cells(self.V)
        self.fam = family_masks(device)
        ring = torch.zeros((n - 1, n - 1), dtype=torch.bool, device=device)
        ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
        self.ring = ring


def evaluate_pressure(grid: Grid, u: torch.Tensor, a: torch.Tensor) -> dict:
    """All source estimates for a batch of pressure fields u [B,n,n] with permeability a (float64)."""
    cells, absq = wf.weak_terms(u, a, grid.Vx, grid.Vy)
    A = cells.sum(dim=(-1, -2))
    Lu = wf.strong_Lu(u, a)
    AS = wf.coverage_matched_A(Lu, grid.V)
    cab = cells.abs()
    ring_share = (cab * grid.ring).sum(dim=(-1, -2)) / cab.sum(dim=(-1, -2))
    inter = wf.interface_cells(a)
    n_int = torch.einsum("bij,kij->bk", inter.double(), grid.support.double())
    free = n_int == 0
    u0 = u.clone()
    u0[:, 0, :] = u0[:, -1, :] = 0.0
    u0[:, :, 0] = u0[:, :, -1] = 0.0
    A0 = wf.weak_terms(u0, a, grid.Vx, grid.Vy)[0].sum(dim=(-1, -2))
    est = {"strong_all": Lu.mean(dim=(1, 2))}
    keep = (~wf.jump_nodes(a)).double()
    est["strong_nojump"] = (Lu * keep).sum(dim=(1, 2)) / keep.sum(dim=(1, 2))
    for name in FAM_SETS:
        m = free if name == "interface_free" else grid.fam[name]
        est[f"weak_{name}"] = wf.ls_source(A, grid.B, m)
        est[f"s3_{name}"] = wf.ls_source(AS, grid.B, m)
    est["weak_equal_mean"] = (A / grid.B).mean(1)
    est["weak_all_boundary_zero"] = wf.ls_source(A0, grid.B)
    return {"A": A, "AS": AS, "ring_share": ring_share, "cancel": A.abs() / absq,
            "interface_fraction": n_int / grid.support.double().sum(dim=(1, 2)), "free": free, "est": est,
            "nojump_sum": (float((Lu * keep).sum()), float(keep.sum())), "all_sum": (float(Lu.sum()), Lu.numel())}


class Source:
    """One source of pressure fields: 'true_pressure' or a frozen model."""

    def __init__(self, name, model=None, args=None, info=None):
        self.name, self.model, self.args, self.info = name, model, args, info or {}
        self.has_eq = model is not None and getattr(model, "equation_correction", None) is not None


def run_source(src: Source, grid: Grid, ds, u_scale, coords, batch: int) -> dict:
    n, device = grid.n, grid.device
    acc: dict[str, list] = {}
    sums = np.zeros(4)
    rel, unobs_rel = [], []
    unobs = np.ones(n * n, dtype=bool)
    unobs[ds.obs_idx] = False
    for s in range(0, len(ds), batch):
        items = default_collate([ds[i] for i in range(s, min(s + batch, len(ds)))])
        items = {k: v.to(device) for k, v in items.items()}
        a = items["a"].double()
        true = items["u"].float() * u_scale
        if src.model is None:
            pred = torch.from_numpy(ds.u_phys[s:s + batch]).to(device)
            full = None
        else:
            with torch.no_grad():
                full = dp.predict_points(src.model, items, coords, src.args.query_chunk_size).reshape(-1, n, n)
            pred = full.float() * u_scale
            p_np, t_np = pred.cpu().numpy(), true.cpu().numpy()
            rel.append(dp.per_sample_metrics(p_np, t_np)["relative_l2"])
            e = (p_np - t_np).reshape(len(p_np), -1)[:, unobs]
            t = t_np.reshape(len(t_np), -1)[:, unobs]
            unobs_rel.append(np.linalg.norm(e, axis=1) / (np.linalg.norm(t, axis=1) + 1e-12))
        r = evaluate_pressure(grid, pred.double(), a)
        sums += [*r["all_sum"], *r["nojump_sum"]]
        for key in ("A", "AS", "ring_share", "cancel", "interface_fraction", "free"):
            acc.setdefault(key, []).append(r[key].cpu().numpy())
        for key, val in r["est"].items():
            acc.setdefault("est_" + key, []).append(val.cpu().numpy())
        if src.has_eq:
            with torch.no_grad():
                d_int = p2.delta_of(src.model, full.float(), items["a"].float(), coords, n).double()
            delta = torch.zeros((len(d_int), n, n), dtype=torch.float64, device=device)
            delta[:, 1:-1, 1:-1] = d_int
            dc, m = wf.center_weak(delta, grid.W)
            acc.setdefault("corr_raw", []).append((wf.integrate_product(delta, grid.V) / grid.B).cpu().numpy())
            acc.setdefault("corr_centered", []).append((wf.integrate_product(dc, grid.V) / grid.B).cpu().numpy())
            acc.setdefault("corr_identity", []).append(wf.centering_identity(dc, delta, grid.V, grid.B).cpu().numpy())
            acc.setdefault("corr_mean_W", []).append(m.cpu().numpy())
    out = {k: np.concatenate(v) for k, v in acc.items()}
    out["pooled_strong_all"] = sums[0] / sums[1]
    out["pooled_strong_nojump"] = sums[2] / sums[3]
    if rel:
        out["rel_l2"], out["unobserved_rel_l2"] = np.concatenate(rel), np.concatenate(unobs_rel)
    return out


def pretrained_reference(runs_root, sha) -> dict:
    """Val values of the pretrained checkpoint as recorded by THIS evaluation code path: the epoch-0 row (before any
    update) of the Step 1A run, whose run.json names the same checkpoint sha256."""
    d = Path(runs_root) / "step_1A/pet/restart_control_wpde0/seed_0"
    if json.loads((d / "run.json").read_text(encoding="utf-8"))["init_checkpoint_sha256"] != sha:
        raise RuntimeError("Step 1A did not start from this pretrained checkpoint; no reference for it")
    with (d / "diagnostics.csv").open(newline="", encoding="utf-8") as fh:
        row = [r for r in csv.DictReader(fh) if r["epoch"] == "0" and r["split"] == "val"][0]
    return {k: float(row[k]) for k in ("pressure_rel_l2", "mean_Lu_all", "mean_Lu_active")}


def load_model(name, run_dir, a, device) -> Source:
    """Rebuild the architecture from the saved run.json arguments and load the saved weights strictly."""
    ref_dir = run_dir or "step_1A/pet/restart_control_wpde0/seed_0"  # pretrained: PET architecture of Step 1A
    rj = json.loads((Path(a.runs_root) / ref_dir / "run.json").read_text(encoding="utf-8"))
    args = argparse.Namespace(**rj["args"])
    ck_path = Path(a.pretrained) if run_dir is None else Path(a.runs_root) / run_dir / "final.pt"
    sha = pc.sha256_file(ck_path)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    with torch.random.fork_rng(devices=[]):
        model = dp.build_model(args)
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    info = {"model": name, "checkpoint": str(ck_path), "checkpoint_sha256": sha, "run_dir": run_dir or "",
            "method": args.method, "variant": rj.get("variant", args.method), "params": sum(p.numel() for p in model.parameters()),
            "fitted_f": float(math.exp(float(ck["log_f"]))) if "log_f" in ck else None,
            "exclude_jump_cells_in_training": None if run_dir is None else bool(args.exclude_jump_cells),
            "data_sha256_saved": rj.get("data_sha256"), "obs_idx_sha256_saved": rj.get("obs_idx_sha256"),
            "u_scale_saved": rj.get("u_scale")}
    if run_dir is None:
        if sha != a.pretrained_sha:
            raise RuntimeError(f"pretrained checkpoint sha256 {sha} != {a.pretrained_sha}; refusing to substitute")
        info["saved"] = {"val": pretrained_reference(a.runs_root, sha)}
        res_path = Path(a.pretrained_result_json or ck_path.with_name("result.json"))
        if res_path.is_file():  # recorded only: written by the R-PET training code, a different evaluation path
            info["rpet_training_code_val_rel_l2"] = json.loads(res_path.read_text(encoding="utf-8"))["validation"]["relative_l2"]
    else:
        saved = json.loads((Path(a.runs_root) / run_dir / "result.json").read_text(encoding="utf-8"))
        info["saved"] = saved["final_checkpoint_diagnostics_computed"]
    return Source(name, model, args, info)


def reproduction_rows(src: Source, split: str, out: dict) -> list[dict]:
    saved = src.info["saved"].get("val" if split == "val" else "train_full")
    if not saved:
        return []
    tol = REPRO_TOL
    rows = []
    for key, value in (("pressure_rel_l2", float(out["rel_l2"].mean())), ("mean_Lu_all", out["pooled_strong_all"]),
                       ("mean_Lu_active", None)):
        if key == "mean_Lu_active":
            value = out["pooled_strong_nojump"] if src.info["exclude_jump_cells_in_training"] else out["pooled_strong_all"]
        if saved.get(key) is None:
            continue
        diff = abs(value - saved[key]) / abs(saved[key])
        rows.append({"model": src.name, "split": split, "quantity": key, "saved": saved[key], "recomputed": value,
                     "relative_difference": diff, "tolerance": tol, "status": "PASS" if diff <= tol else "FAIL"})
    return rows


def summarise(src: Source, split: str, out: dict, truth: dict, grid: Grid, f_nom: float):
    n_fields = len(out["est_strong_all"])
    summary, per_k, per_field, coverage, corr = [], [], [], [], []
    perr = (stats(out["rel_l2"])[:2] if "rel_l2" in out else (None, None))
    uerr = stats(out["unobserved_rel_l2"])[0] if "unobserved_rel_l2" in out else None
    for key in [k[4:] for k in out if k.startswith("est_")]:
        x = out["est_" + key]
        mean, std, cnt = stats(x)
        fx = x[np.isfinite(x)]
        ae = np.abs(fx - f_nom)
        t_mean = stats(truth["est_" + key])[0]
        summary.append({"model": src.name, "split": split, "estimator": key, "n_fields": cnt, "n_fields_total": n_fields,
                        "f_mean": mean, "f_std": std, "true_nominal_source": f_nom, "signed_error_of_mean": mean - f_nom,
                        "abs_error_of_mean": abs(mean - f_nom), "rel_error_of_mean": abs(mean - f_nom) / f_nom,
                        "mean_field_abs_error": float(ae.mean()) if cnt else float("nan"),
                        "std_field_abs_error": float(ae.std()) if cnt else float("nan"),
                        "true_pressure_f_mean_same_estimator": t_mean, "difference_from_true_pressure": mean - t_mean,
                        "pressure_rel_l2_mean": perr[0], "pressure_rel_l2_std": perr[1],
                        "pressure_unobserved_rel_l2_mean": uerr, "n_valid_test_functions": len(grid.table),
                        "fitted_f_in_checkpoint": src.info.get("fitted_f")})
    B = grid.B.cpu().numpy()
    for k, r in enumerate(grid.table):
        fk, fs = out["A"][:, k] / B[k], out["AS"][:, k] / B[k]
        tk = truth["A"][:, k] / B[k]
        per_k.append({"model": src.name, "split": split, "k": k, "family": r["family"], "R": r["R"], "xc": r["xc"],
                      "yc": r["yc"], "B": B[k], "A_mean": out["A"][:, k].mean(), "A_std": out["A"][:, k].std(),
                      "f_mean": fk.mean(), "f_std": fk.std(), "s3_f_mean": fs.mean(), "true_pressure_f_mean": tk.mean(),
                      "boundary_cell_share_mean": out["ring_share"][:, k].mean(),
                      "cancellation_ratio_mean": out["cancel"][:, k].mean(),
                      "interface_fraction_mean": out["interface_fraction"][:, k].mean(),
                      "n_fields_interface_free": int(out["free"][:, k].sum()),
                      "valid": bool(np.isfinite(out["A"][:, k]).all() and B[k] >= ver.B_MIN)})
    for i in range(n_fields):
        rec = {"model": src.name, "split": split, "index": i,
               "pressure_rel_l2": float(out["rel_l2"][i]) if "rel_l2" in out else None,
               "n_interface_free_functions": int(out["free"][i].sum())}
        rec.update({k[4:]: float(out[k][i]) for k in out if k.startswith("est_")})
        per_field.append(rec)
    for fam in FAM_SETS:
        w, s3 = out[f"est_weak_{fam}"], out[f"est_s3_{fam}"]
        coverage.append({"model": src.name, "split": split, "set": fam, "weak_f_mean": stats(w)[0],
                         "s3_coverage_matched_strong_f_mean": stats(s3)[0],
                         "strong_all_f_mean": stats(out["est_strong_all"])[0],
                         "weak_minus_s3_mean": stats(w - s3)[0],
                         "s3_minus_strong_all_mean": stats(s3 - out["est_strong_all"])[0]})
    if "corr_raw" in out:
        for k, r in enumerate(grid.table):
            corr.append({"model": src.name, "split": split, "k": k, "family": r["family"],
                         "raw_delta_weighted_mean": out["corr_raw"][:, k].mean(),
                         "d7_centered_delta_weighted_mean": out["corr_centered"][:, k].mean(),
                         "d7_identity_max_rel": out["corr_identity"].max(),
                         "removed_constant_mean": out["corr_mean_W"].mean()})
    return summary, per_k, per_field, coverage, corr


def fail_if(rows: list[dict], where: str) -> None:
    bad = [r for r in rows if r["status"] == "FAIL"]
    if bad:
        for r in bad:
            print("FAIL " + json.dumps(r), flush=True)
        raise SystemExit(f"STOP: {len(bad)} failed check(s) in {where}")


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--runs_root", default=str(HERE.parent.parent / "runs_new" / "pe_plan"))
    p.add_argument("--pretrained", default="")
    p.add_argument("--pretrained_result_json", default="")
    p.add_argument("--pretrained_sha", default=PRETRAINED_SHA)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--verify_only", action="store_true", help="V0-V4 only; no checkpoint is loaded")
    p.add_argument("--limit", type=int, default=0, help="SMOKE TEST ONLY: first N fields per split")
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

    u_scale = None
    with np.load(a.data_path, allow_pickle=False) as d:
        n = int(d["val_input"].shape[-1])
    u_scale = compute_train_u_scale(a.data_path, n)
    data = {s: SparseDarcyDataset(a.data_path, s, n, 1000, 123, u_scale) for s in SPLITS}
    if a.limit:
        for s in SPLITS:
            data[s].a, data[s].u_phys = data[s].a[:a.limit], data[s].u_phys[:a.limit]
    grid = Grid(n, device)
    coords = torch.from_numpy(data["val"].coords).to(device)
    obs_sha = hashlib.sha256(data["val"].obs_idx.tobytes()).hexdigest()
    data_sha = pc.sha256_file(a.data_path)

    families = family_masks(device)
    den = float((grid.B ** 2).sum())
    share = [{"family": f, "n_functions": int(families[f].sum()), "sum_B_squared": float((grid.B[families[f]] ** 2).sum()),
              "share_of_combined_denominator": float((grid.B[families[f]] ** 2).sum()) / den} for f in (*wf.FAMILIES, "all")]
    write_csv(out / "family_denominator_share.csv", share)
    write_csv(out / "test_functions.csv", [{**r, "B_discrete": float(grid.B[r["k"]]), "B_analytic": wf.analytic_integral(r),
                                           "support_cells": int(grid.support[r["k"]].sum())} for r in grid.table])

    # ---- V0-V3 ---------------------------------------------------------------------------------
    checks = []
    for name, stage in (("V0", ver.v0), ("V1", ver.v1), ("V2", ver.v2), ("V3", ver.v3)):
        rows = stage(device)
        checks += rows
        write_csv(out / "verification.csv", checks)
        print(f"{name}: {sum(r['status'] == 'PASS' for r in rows)} PASS, {sum(r['status'] == 'FAIL' for r in rows)} FAIL "
              f"({time.time() - t0:.0f}s)", flush=True)
    fail_if(checks, "V0-V3")

    # ---- V4 ------------------------------------------------------------------------------------
    saved_ref = json.loads((Path(a.runs_root) / "step_3/rpet/rpetAEzm_f0.936/seed_0/run.json").read_text(encoding="utf-8"))
    v4_rows = []
    for split in SPLITS:
        ds = data[split]
        f_star = None if a.limit else saved_ref["f_reference_discrete_true_fields"][split]["f_star_all_cells"]
        v4_rows += ver.v4(split, torch.from_numpy(ds.u_phys).double(), torch.from_numpy(ds.a).double(), f_star, device)
        write_csv(out / "ground_truth_checks.csv", v4_rows)
        print(f"V4 {split} done ({time.time() - t0:.0f}s)", flush=True)
    v4_rows.append(ver.row("V4", "data sha256 equals the runs' data_sha256", data_sha, saved_ref["data_sha256"],
                           data_sha == saved_ref["data_sha256"]))
    v4_rows.append(ver.row("V4", "sensor index sha256 equals the runs'", obs_sha, saved_ref["obs_idx_sha256"],
                           obs_sha == saved_ref["obs_idx_sha256"]))
    write_csv(out / "ground_truth_checks.csv", v4_rows)
    fail_if(v4_rows, "V4")
    print("V0-V4 PASSED", flush=True)

    config = {"spec": "code/darcy_pe/STEP4A_weak_form_spec.md", "approved": "D1,D2,D3,D4,D5,D6,D7,D9", "deferred": "D8",
              "resolution": n, "h": 1.0 / (n - 1), "u_scale": u_scale, "data_path": a.data_path, "data_sha256": data_sha,
              "obs_idx_sha256": obs_sha, "splits": list(SPLITS), "test_split_read": False, "limit": a.limit,
              "verify_only": bool(a.verify_only), "device": str(device), "batch": a.batch,
              "test_function_table_sha256": hashlib.sha256(json.dumps(grid.table, sort_keys=True).encode()).hexdigest(),
              "script_sha256": pc.script_hashes([HERE / f for f in ("step4a_diagnostic.py", "step4a_verify.py", "weak_form.py", "darcy_pe.py", "pe_plan_step2.py")]),
              "git": pc.git_info(HERE), "environment": pc.env_info(device), "command": " ".join(sys.argv)}
    (out / "spec_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if a.verify_only:
        status("complete", verify_only=True)
        print(f"VERIFY ONLY: done in {time.time() - t0:.0f}s -> {out}", flush=True)
        return 0

    # ---- frozen models: all checkpoints must exist and load before any evaluation --------------
    if not a.pretrained:
        raise SystemExit("--pretrained is required")
    missing = [str(p) for name, rd in MODELS for p in [Path(a.pretrained) if rd is None else Path(a.runs_root) / rd / "final.pt"] if not p.is_file()]
    if missing:
        raise SystemExit("STOP: missing checkpoint(s):\n  " + "\n  ".join(missing))
    sources = [load_model(name, rd, a, device) for name, rd in MODELS]
    for s in sources:
        bad = [k for k, v in (("data_sha256", data_sha), ("obs_idx_sha256", obs_sha)) if s.info.get(k + "_saved") != v]
        if bad or abs(float(s.info["u_scale_saved"]) - u_scale) > 1e-12:
            raise SystemExit(f"STOP: {s.name} was trained with different data/sensors/u_scale: {bad}")
    write_csv(out / "models.csv", [{k: v for k, v in s.info.items() if k != "saved"} for s in sources])

    (out / "A_values").mkdir()
    truth = {split: run_source(Source("true_pressure"), grid, data[split], u_scale, coords, a.batch) for split in SPLITS}
    summary, per_k, per_field, coverage, corr, repro = [], [], [], [], [], []
    for src in [Source("true_pressure")] + sources:
        for split in SPLITS:
            res = truth[split] if src.model is None else run_source(src, grid, data[split], u_scale, coords, a.batch)
            if src.model is not None and not a.limit:
                rows = reproduction_rows(src, split, res)
                repro += rows
                write_csv(out / "reproduction.csv", repro)
                fail_if(rows, f"reproduction of the saved values ({src.name}, {split}): wrong checkpoint or environment")
            np.savez_compressed(out / "A_values" / f"{src.name}_{split}.npz", A=res["A"], A_coverage_matched=res["AS"],
                                B=grid.B.cpu().numpy())
            s, k, f, c, q = summarise(src, split, res, truth[split], grid, 1.0)
            summary += s; per_k += k; per_field += f; coverage += c; corr += q
            for name, rows in (("model_summary", summary), ("per_testfunction", per_k), ("per_field", per_field),
                               ("coverage_matched", coverage), ("correction_weak", corr)):
                if rows:
                    write_csv(out / f"{name}.csv", rows)
            print(f"done {src.name} {split} ({time.time() - t0:.0f}s)", flush=True)
            status("running", model=src.name, split=split)

    bad_corr = [r for r in corr if r["d7_identity_max_rel"] > 1e-10]
    if bad_corr:
        raise SystemExit("STOP: D7 identity violated on a frozen correction")
    snap = out / "code_snapshot"
    snap.mkdir()
    for f in ("step4a_diagnostic.py", "step4a_verify.py", "weak_form.py", "run_pe_plan_step4a.sh",
              "collect_pe_plan_step4a.py", "STEP4A_weak_form_spec.md"):
        if (HERE / f).is_file():
            shutil.copy2(HERE / f, snap / f)
    status("complete", verify_only=False)
    print(f"DIAGNOSTIC COMPLETE in {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(make_parser().parse_args()))

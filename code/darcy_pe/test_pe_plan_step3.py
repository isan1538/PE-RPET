#!/usr/bin/env python3
"""Checks for Step 3 code (CPU, tiny model). Writes only under --work_dir.

  1  center_delta: constants -> 0, shift invariance, weighted mean ~ 0, nonuniform masks, per-sample independence,
     gradients through the mean (analytic Jacobian, not detached), empty-mask rejection
  2  losses3: center=False is bit-identical to dp.losses (values and gradients); center=True with a constant delta
     equals the loss of a zero correction; centering is per sample; penalty uses the centered correction
  3  chunked vs unchunked evaluation (network cells and prediction query chunks) agree
  4  correction_stats3 / evaluate_set3 / gradient_diagnostics3 against closed-form cases; center=False reproduces
     the Step 2 evaluate_set2 / gradient_diagnostics2 numbers
  5  v4 runs (tiny): matched to Step 2 control (same hashes, same epoch-0 numbers); centering off reproduces the
     Step 2 (v3) run exactly; centering on gives per-sample weighted means ~ 0; guard rails; overwrite refusal
  6  collector on the synthetic layout (see collect_pe_plan_step3.py)
Usage: python test_pe_plan_step3.py --data_path darcy_clean.npz --work_dir <scratch dir>
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darcy_pe as dp  # noqa: E402
import pe_plan_common as pc  # noqa: E402
import pe_plan_step2 as p2  # noqa: E402
import pe_plan_step3 as p3  # noqa: E402
from data_utils import SparseDarcyDataset, boundary_indices, compute_train_u_scale  # noqa: E402
from test_pe_plan_step1a import TINY, make_ckpt, ok, rows, run  # noqa: E402
from test_pe_plan_step2 import build_args, strip  # noqa: E402


def test_center():
    g = torch.Generator().manual_seed(0)
    B, H = 4, 9
    d = torch.randn(B, H, H, generator=g, dtype=torch.double)
    w = (torch.rand(B, H, H, generator=g, dtype=torch.double) > 0.35).double()      # nonuniform masks
    w[1] = 1.0                                                                       # one all-active sample
    dc, m = p3.center_delta(d, w)
    wm = (w * dc).sum(dim=(1, 2)) / w.sum(dim=(1, 2))
    ok("weighted mean of the centered correction ~ 0 (every sample, nonuniform masks)", float(wm.abs().max()) < 1e-12,
       f"{float(wm.abs().max()):.2e}")
    ref = np.stack([d[i].numpy() - (w[i].numpy() * d[i].numpy()).sum() / w[i].numpy().sum() for i in range(B)])
    ok("matches an independent numpy computation", float(np.abs(dc.numpy() - ref).max()) < 1e-12)
    ok("returned raw means are the per-sample weighted means",
       float((m - (w * d).sum(dim=(1, 2)) / w.sum(dim=(1, 2))).abs().max()) < 1e-14)
    c = torch.full_like(d, 3.7)
    ok("a constant correction becomes exactly zero", float(p3.center_delta(c, w)[0].abs().max()) < 1e-12)
    shift = torch.tensor([1.5, -2.0, 0.3, 40.0], dtype=torch.double)[:, None, None]
    ok("adding a constant (different per sample) does not change the centered correction",
       float((p3.center_delta(d + shift, w)[0] - dc).abs().max()) < 1e-12)
    ok("a spatially varying correction keeps its variation (not zeroed)", float(dc.abs().max()) > 0.1)
    # per-sample independence
    d2 = d.clone(); d2[2] += torch.randn(H, H, generator=g, dtype=torch.double) * 5
    dc2, _ = p3.center_delta(d2, w)
    ok("changing sample 2 changes only sample 2", float((dc2[[0, 1, 3]] - dc[[0, 1, 3]]).abs().max()) == 0.0
       and float((dc2[2] - dc[2]).abs().max()) > 0)
    ok("batched == one sample at a time", all(float((p3.center_delta(d[i:i + 1], w[i:i + 1])[0][0] - dc[i]).abs().max()) < 1e-14
                                             for i in range(B)))
    # gradients through the mean
    x = d.clone().requires_grad_(True)
    out, _ = p3.center_delta(x, w)
    jac = torch.autograd.functional.jacobian(lambda t: p3.center_delta(t.reshape(1, H, H), w[:1])[0].reshape(-1), d[0].reshape(-1))
    expect = torch.eye(H * H, dtype=torch.double) - (w[0].reshape(-1)[None, :] / w[0].sum())
    ok("Jacobian of delta_c is I - 1 w^T / sum(w) (mean is differentiated, not detached)",
       float((jac - expect).abs().max()) < 1e-12)
    ok("the Jacobian is NOT the identity of a detached mean", float((jac - torch.eye(H * H, dtype=torch.double)).abs().max()) > 1e-3)
    loss = (out * torch.arange(1, H * H + 1, dtype=torch.double).reshape(1, H, H)).sum()
    loss.backward()
    ok("gradient of any loss through delta_c has weighted-sum zero over each sample (nothing leaks to the constant mode)",
       float(x.grad.sum(dim=(1, 2)).abs().max()) < 1e-9 * H * H)
    # empty mask
    w0 = w.clone(); w0[3] = 0.0
    try:
        p3.center_delta(d, w0)
        ok("empty active mask is rejected", False)
    except ValueError as e:
        ok("empty active mask is rejected (ValueError names the sample)", "empty active mask" in str(e) and "[3]" in str(e), str(e))
    try:
        p3.center_delta(d[0], w[0])
        ok("wrong rank is rejected", False)
    except ValueError:
        ok("wrong rank is rejected", True)


def setup(data_path):
    n = 41
    u_scale = compute_train_u_scale(data_path, n)
    ds = SparseDarcyDataset(data_path, "val", n, 16, 123, u_scale)
    train = SparseDarcyDataset(data_path, "train", n, 16, 123, u_scale)
    coords = torch.from_numpy(ds.coords)
    obs = torch.from_numpy(ds.obs_idx)
    sparse = torch.cat([obs, boundary_indices(n, torch.device("cpu"))])
    return n, u_scale, ds, train, coords, obs, sparse


def batch_of(ds, idx):
    from torch.utils.data import default_collate
    return default_collate([ds[i] for i in idx])


def test_losses(data_path):
    n, u_scale, ds, train, coords, obs, sparse = setup(data_path)
    args = build_args(data_path, "rpet", [])
    args.pde_batch_size = 3
    torch.manual_seed(0)
    model = dp.build_model(args)
    # a non-trivial equation correction (random last layer) so that the comparison is not trivially zero
    torch.nn.init.normal_(model.equation_correction.net[-1].weight, std=0.2)
    torch.nn.init.constant_(model.equation_correction.net[-1].bias, 0.3)
    fp = dp.FParam(0.9)
    batch = batch_of(train, [0, 1, 2, 3])

    def go(fn, **kw):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(7)
        d, p, b, st = fn(args, model, fp, batch, coords, sparse, u_scale, True, **kw)
        (d + 0.01 * p + b).backward()
        gr = torch.cat([q.grad.reshape(-1) for q in model.parameters() if q.grad is not None])
        return float(d), float(p), float(b), st, gr

    ref = go(dp.losses)
    off = go(p3.losses3, center=False)
    ok("center=False: data / pde / bc losses identical to dp.losses (bit for bit)", ref[:3] == off[:3], f"{ref[:3]} {off[:3]}")
    ok("center=False: gradients identical to dp.losses (bit for bit)", torch.equal(ref[4], off[4]))
    ok("center=False: mean_r, mean_delta, f_ls_batch identical",
       all(ref[3][k] == off[3][k] for k in ("mean_r", "mean_delta", "f_ls_batch")))
    on = go(p3.losses3, center=True)
    ok("center=True changes the physics loss and the gradients", on[1] != off[1] and not torch.equal(on[4], off[4]))
    ok("center=True: data and boundary losses unchanged", on[0] == off[0] and on[2] == off[2])
    ok("center=True: applied correction has per-sample weighted mean ~ 0, raw one does not",
       on[3]["max_abs_sample_mean_applied"] < 1e-6 and on[3]["max_abs_sample_mean_raw"] > 1e-3,
       f"{on[3]['max_abs_sample_mean_applied']:.2e} {on[3]['max_abs_sample_mean_raw']:.2e}")
    ok("center=True: pooled applied mean ~ 0 and raw pooled mean recorded", abs(on[3]["mean_delta"]) < 1e-6 and abs(on[3]["mean_delta_raw"]) > 1e-3)
    # constant correction: centered loss == loss with a zero correction (residual and penalty both)
    for lay in (model.equation_correction.net[-1],):
        torch.nn.init.zeros_(lay.weight)
        torch.nn.init.constant_(lay.bias, 0.8)
    const_on = go(p3.losses3, center=True)
    const_off = go(p3.losses3, center=False)
    torch.nn.init.constant_(model.equation_correction.net[-1].bias, 0.0)
    zero_off = go(p3.losses3, center=False)
    ok("constant delta == c: centered pde loss equals the zero-correction pde loss", abs(const_on[1] - zero_off[1]) < 1e-5 * max(1.0, abs(zero_off[1])),
       f"{const_on[1]} vs {zero_off[1]}")
    ok("constant delta == c: uncentered pde loss differs", abs(const_off[1] - zero_off[1]) > 1e-4)
    model.equation_correction.weight = 1000.0
    torch.nn.init.constant_(model.equation_correction.net[-1].bias, 0.8)
    big = go(p3.losses3, center=True)
    ok("constant delta == c: penalty vanishes after centering (loss independent of the penalty weight)",
       abs(big[1] - zero_off[1]) < 1e-5 * max(1.0, abs(zero_off[1])), f"{big[1]} vs {zero_off[1]}")
    # evaluation-side chunking
    model.equation_correction.weight = 1e-4
    torch.nn.init.normal_(model.equation_correction.net[-1].weight, std=0.2)
    full = torch.rand(2, n, n)
    a = batch_of(ds, [0, 1])["a"].float()
    d0 = p3.delta_of3(model, full, a, coords, n, 0)
    d1 = p3.delta_of3(model, full, a, coords, n, 97)
    ok("network evaluated on cell chunks == unchunked (before centering)", float((d0 - d1).abs().max()) < 1e-6)
    w = p3.active_weight(args, a, d0)
    ok("centering after concatenation: chunked == unchunked", float((p3.center_delta(d0, w)[0] - p3.center_delta(d1, w)[0]).abs().max()) < 1e-6)
    # centering per chunk would be different (documents why it is forbidden)
    per_chunk = torch.cat([p3.center_delta(d0[:, :20], w[:, :20])[0], p3.center_delta(d0[:, 20:], w[:, 20:])[0]], dim=1)
    ok("per-chunk centering would give a different (wrong) answer", float((per_chunk - p3.center_delta(d0, w)[0]).abs().max()) > 1e-4)
    a1 = build_args(data_path, "rpet", [])
    a2 = build_args(data_path, "rpet", [])
    a1.query_chunk_size, a2.query_chunk_size = 64, 4096
    torch.manual_seed(1)
    m = dp.build_model(a1)
    torch.nn.init.normal_(m.equation_correction.net[-1].weight, std=0.2)
    s1 = p3.correction_stats3(a1, m, 0.9, ds, [0, 1, 2], coords, u_scale, torch.device("cpu"), 2, True)
    s2 = p3.correction_stats3(a2, m, 0.9, ds, [0, 1, 2], coords, u_scale, torch.device("cpu"), 3, True)
    keys = [k for k in s1 if isinstance(s1[k], float)]
    ok("prediction query-chunk size and eval batch size do not change the centered statistics",
       all(abs(s1[k] - s2[k]) < 1e-5 * max(1.0, abs(s1[k])) for k in keys), str([k for k in keys if abs(s1[k] - s2[k]) >= 1e-5 * max(1.0, abs(s1[k]))][:3]))


def test_stats(data_path):
    n, u_scale, ds, train, coords, obs, sparse = setup(data_path)
    dev = torch.device("cpu")
    args = build_args(data_path, "rpet", [])
    torch.manual_seed(0)
    model = dp.build_model(args)
    eq = model.equation_correction
    torch.nn.init.zeros_(eq.net[-1].weight)
    c, f, idx = 0.37, 0.9, [0, 1, 2]
    torch.nn.init.constant_(eq.net[-1].bias, c)
    st = p3.correction_stats3(args, model, f, ds, idx, coords, u_scale, dev, 2, True)
    ok("constant delta: raw mean = c, raw RMS = c, raw std = 0",
       abs(st["raw_correction_mean_active"] - c) < 1e-6 and abs(st["raw_correction_rms_active"] - c) < 1e-6
       and st["raw_correction_std_active"] < 1e-6)
    ok("constant delta: centered mean, RMS, std = 0", abs(st["centered_correction_mean_active"]) < 1e-6
       and st["centered_correction_rms_active"] < 1e-6 and st["centered_correction_std_active"] < 1e-6)
    ok("max |per-sample weighted mean|: raw = c, centered ~ 0 (predicted and true pressure)",
       abs(st["raw_max_abs_sample_mean_active"] - c) < 1e-6 and st["centered_max_abs_sample_mean_active"] < 1e-6
       and abs(st["true_raw_max_abs_sample_mean_active"] - c) < 1e-6 and st["true_centered_max_abs_sample_mean_active"] < 1e-6)
    ok("legacy names describe the applied (centered) correction", abs(st["correction_mean_active"]) < 1e-6
       and st["correction_rms"] < 1e-6 and st["zero_mean_applied"] is True)
    st_off = p3.correction_stats3(args, model, f, ds, idx, coords, u_scale, dev, 2, False)
    ok("legacy names describe the raw correction when centering is off", abs(st_off["correction_mean_active"] - c) < 1e-6
       and st_off["zero_mean_applied"] is False)
    ok("residual mean after centered correction == residual mean before (zero-mean correction)",
       abs(st["centered_resid_mean_after_active"] - st["centered_resid_mean_before_active"]) < 1e-6)
    ok("residual mean after raw correction == before + c",
       abs(st["raw_resid_mean_after_active"] - (st["raw_resid_mean_before_active"] + c)) < 1e-6)
    base = pc.evaluate_set(args, model, f, ds, idx, coords, obs, u_scale, dev, 2)
    r_mean = base["mean_Lu_active"] - f
    ok("centered residual MSE after == MSE before (constant removed)",
       abs(st["centered_resid_mse_after_active"] - base["resid_mse_at_f_active"]) < 1e-5 * max(1.0, base["resid_mse_at_f_active"]),
       f"{st['centered_resid_mse_after_active']} vs {base['resid_mse_at_f_active']}")
    ok("raw residual MSE after == MSE before + 2 c mean(r) + c^2 (independent route)",
       abs(st["raw_resid_mse_after_active"] - (base["resid_mse_at_f_active"] + 2 * c * r_mean + c * c)) < 1e-4)
    # non-uniform active mask is really in use
    full = p3.evaluate_set3(args, model, f, ds, idx, coords, obs, u_scale, dev, 2, True)
    ok("exclude_jump_cells: active cells < interior cells (centering mask is nonuniform)",
       full["mask_active_cells_per_sample"] < full["mask_interior_cells_per_sample"])
    ok("source implied by true pressure recorded", full["true_mean_Lu_active"] is not None and full["field_implied_f_active"] is not None)
    # varying delta: centered mean still ~0 on active cells, and non-zero on 'all' cells (mask matters)
    torch.nn.init.normal_(eq.net[-1].weight, std=0.3)
    sv = p3.correction_stats3(args, model, f, ds, idx, coords, u_scale, dev, 2, True)
    ok("varying delta: centered mean over ACTIVE cells ~ 0 (pooled and per sample)", abs(sv["centered_correction_mean_active"]) < 1e-6
       and sv["centered_max_abs_sample_mean_active"] < 1e-6)
    ok("varying delta: centered mean over ALL interior cells is not zero (the loss mask, not the full grid, is used)",
       abs(sv["centered_correction_mean_all"]) > 1e-9)
    # disabled centering reproduces Step 2
    e3 = p3.evaluate_set3(args, model, f, ds, idx, coords, obs, u_scale, dev, 2, False)
    e2 = p2.evaluate_set2(args, model, f, ds, idx, coords, obs, u_scale, dev, 2)
    bad = [k for k in e2 if k in e3 and e2[k] != e3[k] and not (e2[k] is None and e3[k] is None)
           and not (isinstance(e2[k], float) and abs(e2[k] - e3[k]) < 1e-12 * max(1.0, abs(e2[k])))]
    ok("center=False: every Step 2 evaluation number reproduced", not bad, str(bad[:4]))
    # no equation module
    pet = build_args(data_path, "pet", [])
    torch.manual_seed(0)
    mp = dp.build_model(pet)
    sp = p3.evaluate_set3(pet, mp, f, ds, idx, coords, obs, u_scale, dev, 2, False)
    ok("PET / no equation module: raw and centered statistics are None, never 0",
       sp["raw_correction_mean_active"] is None and sp["centered_correction_rms_active"] is None)
    # gradients
    fparam = dp.FParam(f)
    g3 = p3.gradient_diagnostics3(args, model, fparam, ds, [0, 1], coords, sparse, u_scale, dev, False)
    g2 = p2.gradient_diagnostics2(args, model, fparam, ds, [0, 1], coords, sparse, u_scale, dev)
    diff = [k for k, v in g2.items() if isinstance(v, (int, float)) and v is not None and abs(g3[k] - v) > 1e-12 * max(1.0, abs(v))]
    ok("center=False: gradient diagnostics identical to Step 2's", not diff, str(diff[:4]))
    gc = p3.gradient_diagnostics3(args, model, fparam, ds, [0, 1], coords, sparse, u_scale, dev, True)
    ok("center=True gradients: linearity holds, cosines in [-1, 1], equation module receives gradient",
       gc["max_abs_diff_total_vs_linear_combination"] < 1e-5 * max(1.0, gc["grad_norm_total_backbone"])
       and all(-1 - 1e-9 <= gc[k] <= 1 + 1e-9 for k in gc if k.startswith("cosine_") and gc[k] is not None)
       and (gc["equation_grad_norm_total"] or 0) > 0)
    ok("center=True: applied batch mean ~ 0, raw batch mean recorded",
       abs(gc["mean_correction_batch"]) < 1e-6 and gc["max_abs_sample_mean_applied_batch"] < 1e-6
       and gc["max_abs_sample_mean_raw_batch"] > 1e-6)
    ok("center=True: physics term differs from the uncentered one", gc["loss_pde_as_trained_physical"] != g3["loss_pde_as_trained_physical"])


def main(data_path: str, work: Path) -> None:
    py = sys.executable
    test_center()
    test_losses(data_path)
    test_stats(data_path)
    work.mkdir(parents=True, exist_ok=True)
    ck = work / "tiny_pretrained.pt"
    make_ckpt(ck, data_path)
    base = ["--data_path", data_path, "--init_checkpoint", str(ck), "--epochs", "3", "--eval_every", "100", "--lr_f", "0.005",
            "--exclude_jump_cells", "--w_pde", "0.01"] + strip(TINY, "--f_init")
    nj, root = work / "nojump", work / "pe_plan"
    for d in (nj, root):
        shutil.rmtree(d, ignore_errors=True)
    for s in ("0.936", "2.0"):
        ok(f"reference darcy_pe.py rpet run f_init {s}",
           run([py, str(HERE / "darcy_pe.py"), "--method", "rpet", "--output_dir", str(nj / f"rpet_f{s}_s0"), "--f_init", s] + base,
               work / f"ref_{s}.log") == 0)
    ctrl_dir, s3_dir, off_dir = {}, {}, {}
    for s in ("0.936", "2.0"):
        refj = nj / f"rpet_f{s}_s0" / "run.json"
        d = root / f"step_2/rpet/rpetAE_f{s}/seed_0"
        ctrl_dir[s] = d
        rc = run([py, str(HERE / "darcy_pe_v3.py"), "--method", "rpet", "--output_dir", str(d), "--f_init", s,
                  "--config_name", f"rpetAE_f{s}", "--reference_run_json", str(refj)] + base, work / f"ctrl_{s}.log")
        ok(f"Step 2 (v3) full R-PET control run f_init {s}", rc == 0)
        j = json.loads((d / "run.json").read_text(encoding="utf-8")); j["args"]["plan_step"] = "2"; j["plan_step"] = "2"
        (d / "run.json").write_text(json.dumps(j), encoding="utf-8")
        d3 = root / f"step_3/rpet/rpetAEzm_f{s}/seed_0"
        s3_dir[s] = d3
        rc = run([py, str(HERE / "darcy_pe_v4.py"), "--method", "rpet", "--zero_mean_equation_correction", "--output_dir", str(d3),
                  "--f_init", s, "--config_name", f"rpetAEzm_f{s}", "--reference_run_json", str(refj),
                  "--control_run_json", str(d / "run.json")] + base, work / f"zm_{s}.log")
        ok(f"Step 3 (v4) zero-mean run f_init {s}", rc == 0, (work / f"zm_{s}.log").read_text(encoding="utf-8", errors="replace")[-400:] if rc else "")
    s = "0.936"
    refj = nj / f"rpet_f{s}_s0" / "run.json"
    d_off = root / "off_check/rpet_AE_off"
    rc = run([py, str(HERE / "darcy_pe_v4.py"), "--method", "rpet", "--output_dir", str(d_off), "--f_init", s,
              "--config_name", "off", "--reference_run_json", str(refj), "--control_run_json", str(ctrl_dir[s] / "run.json")] + base,
             work / "off.log")
    ok("v4 with centering OFF runs (matched to the control)", rc == 0, (work / "off.log").read_text(encoding="utf-8", errors="replace")[-400:] if rc else "")

    def J(d, f):
        return json.loads((d / f).read_text(encoding="utf-8"))

    # ---- disabled centering reproduces the unconstrained implementation ---------------------------------
    h_c, h_o = rows(ctrl_dir[s] / "history.csv"), rows(d_off / "history.csv")
    ok("centering OFF: history.csv identical to the Step 2 (v3) run", [{k: v for k, v in r.items() if k != "seconds"} for r in h_c]
       == [{k: v for k, v in r.items() if k != "seconds"} for r in h_o])
    fh_c, fh_o = rows(ctrl_dir[s] / "f_history.csv"), rows(d_off / "f_history.csv")
    ok("centering OFF: f trajectory and training-window losses identical to the Step 2 run",
       all(all(a[k] == b[k] for k in a if k != "mean_delta_train_window") for a, b in zip(fh_c, fh_o)) and len(fh_c) == len(fh_o))
    rc_, ro_ = J(ctrl_dir[s], "result.json"), J(d_off, "result.json")
    ok("centering OFF: final f and frozen-checkpoint diagnostics identical to the Step 2 run",
       rc_["parameter_estimation"]["f_value"] == ro_["parameter_estimation"]["f_value"]
       and all(rc_["final_checkpoint_diagnostics_computed"]["val"][k] == ro_["final_checkpoint_diagnostics_computed"]["val"][k]
               for k in rc_["final_checkpoint_diagnostics_computed"]["val"]))
    # ---- matching with the control; centering on ------------------------------------------------------
    for s in ("0.936", "2.0"):
        rz, rj = J(s3_dir[s], "run.json"), J(ctrl_dir[s], "run.json")
        ok(f"[{s}] matched_to_step2_control: all hashes equal", all(v is True for v in rz["matched_to_step2_control"].values()),
           str(rz["matched_to_step2_control"]))
        ok(f"[{s}] only the allowed arguments differ from the control",
           set(rz["comparison_with_step2_control"]["differences"]) <= {"output_dir", "config_name", "plan_step", "control_run_json",
                                                                       "zero_mean_equation_correction"},
           str(sorted(rz["comparison_with_step2_control"]["differences"])))
        ok(f"[{s}] initial weights, predictions and correction initialisation equal the control's",
           rz["backbone_sha256_at_init"] == rj["backbone_sha256_at_init"]
           and rz["init_equivalence_with_plain_pet"]["prediction_sha256"] == rj["init_equivalence_with_plain_pet"]["prediction_sha256"]
           and rz["init_equivalence_with_plain_pet"]["bitwise_equal"] is True
           and rz["correction_init_fingerprints_sha256"] == rj["correction_init_fingerprints_sha256"])
        dz, dc = rows(s3_dir[s] / "diagnostics.csv"), rows(ctrl_dir[s] / "diagnostics.csv")
        ok(f"[{s}] epoch-0 pressure and source numbers identical to the control (centering of a zero correction is a no-op)",
           all(dz[0][k] == dc[0][k] for k in ("pressure_rel_l2", "pressure_unobserved_rel_l2", "field_implied_f_active", "resid_mean_before_active")))
        res = J(s3_dir[s], "result.json")
        ok(f"[{s}] result: status complete, centering recorded, summary present",
           res["status"] == "complete" and res["step3_zero_mean_equation_correction"] is True and res["variant"] == "rpet_AE_zeromean"
           and res["step3_summary_final_checkpoint_computed"]["val"]["true_pressure_implied_f_active"] is not None)
        fin = res["final_checkpoint_diagnostics_computed"]
        ok(f"[{s}] frozen final checkpoint: max |per-sample weighted mean| of the centered correction ~ 0, raw one not",
           all(fin[sp]["centered_max_abs_sample_mean_active"] < 1e-5 for sp in fin) and fin["val"]["raw_max_abs_sample_mean_active"] > 1e-6,
           f"{fin['val']['centered_max_abs_sample_mean_active']:.2e} / {fin['val']['raw_max_abs_sample_mean_active']:.2e}")
        ok(f"[{s}] training log: applied mean ~ 0, raw mean recorded",
           all(abs(float(r["mean_delta_applied_train_window"])) < 1e-5 and float(r["max_abs_sample_mean_applied_train_window"]) < 1e-5
               for r in rows(s3_dir[s] / "f_history.csv")[1:]))
        ok(f"[{s}] training differs from the control after the first updates (the constraint acts)",
           rows(s3_dir[s] / "history.csv")[-1]["pde_loss_physical_raw"] != rows(ctrl_dir[s] / "history.csv")[-1]["pde_loss_physical_raw"])
        gr = rows(s3_dir[s] / "grad_diag.csv")
        ok(f"[{s}] gradient diagnostics logged with the applied correction", all(r["zero_mean_applied"] == "True" for r in gr)
           and all(float(r["equation_grad_norm_total"]) > 0 and float(r["attention_grad_norm_total"]) > 0 for r in gr))
    # ---- guard rails ------------------------------------------------------------------------------------
    refj = nj / "rpet_f0.936_s0" / "run.json"
    cj = ctrl_dir["0.936"] / "run.json"
    nb = strip(base, "--epochs", "--w_pde", "--exclude_jump_cells")
    good = ["--epochs", "60", "--w_pde", "0.01", "--exclude_jump_cells", "--f_init", "0.936", "--zero_mean_equation_correction"]
    common = ["--output_dir", str(work / "bad_x"), "--plan_step", "3", "--config_name", "x", "--method", "rpet",
              "--reference_run_json", str(refj), "--step1a_run_json", str(refj), "--control_run_json", str(cj)]
    cases = [("missing --zero_mean_equation_correction", strip(good, "--zero_mean_equation_correction"), "zero_mean_equation_correction"),
             ("f_init 1.5", strip(good, "--f_init") + ["--f_init", "1.5"], "must be one of"),
             ("w_pde 0.1", strip(good, "--w_pde") + ["--w_pde", "0.1"], "requires --w_pde 0.01"),
             ("no exclude_jump_cells", strip(good, "--exclude_jump_cells"), "requires --exclude_jump_cells True"),
             ("attention disabled", good + ["--no_attention_correction"], "no_attention_correction"),
             ("equation disabled", good + ["--no_equation_correction"], "no_equation_correction"),
             ("freeze_f", good + ["--freeze_f"], "freeze_f")]
    for label, toks, msg in cases:
        rc = run([py, str(HERE / "darcy_pe_v4.py")] + common + nb + toks, work / "bad.log")
        text = (work / "bad.log").read_text(encoding="utf-8", errors="replace")
        ok(f"plan_step 3 rejects {label} (right reason)", rc != 0 and msg in text, text.strip().splitlines()[-1][:140])
        shutil.rmtree(work / "bad_x", ignore_errors=True)
    rc = run([py, str(HERE / "darcy_pe_v4.py")] + [c for c in common if c not in ("--control_run_json", str(cj))] + nb + good, work / "bad.log")
    ok("plan_step 3 requires --control_run_json", rc != 0 and "control_run_json" in (work / "bad.log").read_text(encoding="utf-8", errors="replace"))
    shutil.rmtree(work / "bad_x", ignore_errors=True)
    # a control that is not matched (different correction weight) is refused
    j = json.loads(cj.read_text(encoding="utf-8")); j["args"]["w_delta_reg"] = 5e-4
    badc = work / "bad_control.json"; badc.write_text(json.dumps(j), encoding="utf-8")
    rc = run([py, str(HERE / "darcy_pe_v4.py"), "--method", "rpet", "--zero_mean_equation_correction", "--output_dir", str(work / "bad_y"),
              "--f_init", "0.936", "--config_name", "y", "--reference_run_json", str(refj), "--control_run_json", str(badc)] + base, work / "bad2.log")
    t2 = (work / "bad2.log").read_text(encoding="utf-8", errors="replace")
    ok("unmatched control is refused (names w_delta_reg)", rc != 0 and "not matched" in t2 and "w_delta_reg" in t2)
    rc = run([py, str(HERE / "darcy_pe_v4.py"), "--method", "rpet", "--zero_mean_equation_correction", "--output_dir", str(s3_dir["0.936"]),
              "--f_init", "0.936", "--config_name", "again", "--reference_run_json", str(refj), "--control_run_json", str(cj)] + base, work / "again.log")
    ok("refuses to overwrite a non-empty output directory", rc != 0 and "not empty" in (work / "again.log").read_text(encoding="utf-8", errors="replace"))
    # relabel the tiny runs as plan step 3 for the collector test
    for s in ("0.936", "2.0"):
        j = J(s3_dir[s], "run.json"); j["args"]["plan_step"] = "3"; j["plan_step"] = "3"
        (s3_dir[s] / "run.json").write_text(json.dumps(j), encoding="utf-8")
    cmd = [py, str(HERE / "collect_pe_plan_step3.py"), "--root", str(root), "--nojump_dir", str(nj), "--expect_epochs", "3", "--expect_updates", "3"]
    if (HERE / "collect_pe_plan_step3.py").exists():
        rc = subprocess.run(cmd, capture_output=True, text=True)
        (work / "collector_3.out").write_text(rc.stdout + rc.stderr, encoding="utf-8")
        fails = [ln for ln in rc.stdout.splitlines() if ln.startswith("FAIL")]
        ok("collector: no failed checks", rc.returncode == 0 and not fails, "; ".join(fails[:6]) + rc.stderr[-400:])
        ok("collector prints the comparison table and ARCHIVE line", "Step 3 raw comparison" in rc.stdout and "ARCHIVE:" in rc.stdout)
        victim = root / "step_3/rpet/rpetAEzm_f2.0/seed_0/grad_diag.csv"
        victim.rename(victim.with_suffix(".bak"))
        rc2 = subprocess.run(cmd, capture_output=True, text=True)
        ok("collector detects a missing file", rc2.returncode != 0 and any("FAIL" in ln and "grad_diag.csv" in ln for ln in rc2.stdout.splitlines()))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--work_dir", required=True)
    ns = ap.parse_args()
    main(ns.data_path, Path(ns.work_dir))

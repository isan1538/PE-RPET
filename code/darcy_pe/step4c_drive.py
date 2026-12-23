#!/usr/bin/env python3
"""Step 4C driver shared by the three experiments: list (dry run), refs (A: seed-0 reuse), baseline (B, C: frozen
pretrained PET), run (sequential, locked, resumable, one subprocess per run), status."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step4c_common as c4  # noqa: E402

REF_4B2 = {"A": ("pet", "A_pet_strong"), "B": ("pet", "B_pet_projected"), "D": ("rpet", "D_rpet_strong"), "E": ("rpet", "E_rpet_projected")}


def ref_dir(root: Path, kind: str, f_init: float) -> Path:
    method, name = REF_4B2[kind]
    return root / "step_4B2" / method / f"{name}_f{f_init}" / "seed_0"


def reuse_manifest(a) -> dict:
    """Which Step 4B-2 seed-0 runs can stand in for Experiment A seed 0. All checks must hold, including the GPU
    replay of the first training epoch done by 'verify'."""
    import torch
    import pe_plan_common as pc
    import step4b2_train as tr
    import step4c_train as st
    root, out = Path(a.runs_root), Path(a.dir)
    verify = c4.read_json(out / "verify" / "status.json") if (out / "verify" / "status.json").exists() else {}
    entries = []
    for kind in c4.KINDS_A:
        for f_init in c4.F_INITS["A"]:
            d = ref_dir(root, kind, f_init)
            tag = c4.spec("A", kind, f_init, 0)["tag"]
            checks = {}
            if (d / "result.json").exists():
                res, run = c4.read_json(d / "result.json"), c4.read_json(d / "run.json")
                cli = st.make_parser().parse_args(["--exp", "A", "--kind", kind, "--f_init", str(f_init), "--data_path", a.data_path,
                                                    "--pretrained", a.pretrained, "--output_dir", "unused"])
                args, step_run = st.cal.load_args(root, c4.KINDS[kind][0], argparse.Namespace(tiny=False, num_workers=cli.num_workers))
                args.seed = 0
                checks = {"complete_60_epochs": res["status"] == "complete" and res["epochs_run"] == 60 and res["updates"] == 6180,
                          "same_configuration": res["config"] == kind and res["f_init"] == f_init and res["seed"] == 0,
                          "same_weights": res["w_pde"] == c4.KINDS[kind][3] and run["w_delta_reg"] == c4.W_DELTA_REG,
                          "same_data": run["identity"]["data_sha256"] == pc.sha256_file(a.data_path),
                          "same_pretrained": run["identity"]["pretrained_sha256"] == pc.sha256_file(a.pretrained),
                          "same_torch": run["identity"]["torch"] == torch.__version__,
                          "same_batch_order": run["matched"]["batch_order_sha256"] == tr.digest(tr.epoch_orders(819, args, 60)),
                          "checkpoint_unchanged": (d / "final.pt").exists() and pc.sha256_file(d / "final.pt") == res["final_pt_sha256"],
                          "first_epoch_replay_matches": bool(verify.get("replay", {}).get(tag, {}).get("ok")) and verify.get("script_sha256") == c4.code_hashes()}
            entries.append({"tag": tag, "kind": kind, "f_init": f_init, "path": str(d), "compatible": bool(checks) and all(checks.values()),
                            "checks": checks, "result_sha256": pc.sha256_file(d / "result.json") if (d / "result.json").exists() else None})
    man = {"created": time.strftime("%F %T"), "compatible": sum(e["compatible"] for e in entries), "of": len(entries), "entries": entries}
    out.mkdir(parents=True, exist_ok=True)
    tr.atomic_json(out / "reuse_manifest.json", man)
    for e in entries:
        print(f"  {e['tag']:18s} {'REUSE' if e['compatible'] else 'RUN AGAIN'}  {'' if e['compatible'] else [k for k, v in e['checks'].items() if not v] or 'no Step 4B-2 result'}")
    print(f"{man['compatible']}/{man['of']} seed-0 runs reused from Step 4B-2")
    return man


def reused_tags(out: Path) -> set:
    p = out / "reuse_manifest.json"
    return {e["tag"] for e in c4.read_json(p)["entries"] if e["compatible"]} if p.exists() else set()


def lock(path: Path):
    """Exclusive per-run lock, released by the OS when the process ends. Returns None if another process holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def baseline(exp: str, a) -> int:
    """Frozen pretrained PET (no optimizer, no update) on every source value (B) or data file (C)."""
    import torch
    import darcy_pe as dp
    import pe_plan_common as pc
    import step4b1_calibrate as cal
    import step4b2_diag as diag
    import step4b_physics as ph
    import step4c_diagnostics as d4
    import numpy as np
    out = Path(a.dir) / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    args, _ = cal.load_args(Path(a.runs_root), "pet", argparse.Namespace(tiny=a.tiny, num_workers=0))
    args.method, args.seed = "pet", 0
    dp.seed_everything(0)
    model = cal.build(args, torch.load(a.pretrained, map_location="cpu", weights_only=False), device).eval()
    before = pc.sha256_file(a.pretrained)
    grid = ph.Grid4B(args.resolution, torch.float64, device)
    keep = diag.family_keep(grid, device)
    cases = [(c, 0.0, Path(a.data_path)) for c in c4.F_TRUE_B] if exp == "B" else \
            [(1.0, e, c4.data_file(a.data_dir, e)) for e in c4.EPSILONS_C]
    summary, per_field, sources = [], [], []
    for f_true, eps, path in cases:
        ds, u_scale = c4.datasets(path, a.data_path, args, f_true if exp == "B" else 1.0, splits=("val", "test"))
        coords = torch.from_numpy(ds["val"].coords).to(device)
        obs = torch.from_numpy(ds["val"].obs_idx).to(device)
        forcing = None
        if exp == "C":
            with np.load(Path(a.data_dir) / "evaluation_only_forcing.npz") as z:
                forcing = torch.from_numpy(z["q"]).double()
        for split in ("val", "test"):
            ids = list(range(len(ds[split])))[: a.smoke_eval or None]
            s, rows, _ = d4.evaluate(args, model, "B", f_true, ds[split], ids, coords, obs, u_scale, grid, keep, f_true=f_true,
                                     forcing=forcing, epsilon=eps, batch_size=args.eval_batch_size)
            s.pop("learned_f")
            key = {"f_true": f_true, "epsilon": eps, "split": split}
            summary.append({**key, **s, **{f"{m}_estimate_error": s[f"{m}_all" if m != "strong" else "strong_full"] - f_true
                                           for m in ("strong", "projected", "weak")}})
            per_field += [{**key, **r} for r in rows]
            sources += [{**key, **r} for r in d4.source_table(rows, f_true)]
            print(f"  frozen f_true {f_true} eps {eps} {split}: rel L2 {s['pressure_rel_l2']:.5f}  projected estimate {s['projected_all']:.5f}", flush=True)
    assert pc.sha256_file(a.pretrained) == before
    c4.write_csv(out / "frozen_summary.csv", summary)
    c4.write_csv(out / "frozen_per_field.csv", per_field)
    c4.write_csv(out / "frozen_source_estimates.csv", sources)
    return 0


def command(spec: dict, a, out: Path) -> list[str]:
    cmd = [sys.executable, str(HERE / "step4c_train.py"), "--exp", spec["exp"], "--kind", spec["kind"], "--f_init", str(spec["f_init"]),
           "--seed", str(spec["seed"]), "--f_true", str(spec["f_true"]), "--epsilon", str(spec["epsilon"]), "--data_path", a.data_path,
           "--pretrained", a.pretrained, "--output_dir", str(out), "--runs_root", a.runs_root, "--device", a.device,
           "--verify_status", str(Path(a.dir) / "verify" / "status.json")]
    if spec["exp"] == "C":
        cmd += ["--data_dir", a.data_dir]
    if a.independent_pretrain:
        cmd += ["--independent_pretrain", "--pretrained_sha", a.pretrained_sha]
    return cmd + a.extra


def run_matrix(exp: str, a, specs: list[dict]) -> int:
    base = Path(a.dir)
    skip = reused_tags(base) if exp == "A" else set()
    log_dir = base / "_launch"
    log_dir.mkdir(parents=True, exist_ok=True)
    part, of = (int(x) for x in a.partition.split("/"))
    todo = [s for i, s in enumerate(specs) if i % of == part - 1 and s["tag"] not in skip and (not a.only or s["tag"] == a.only)]
    if a.only and not todo:
        raise SystemExit(f"'{a.only}' is not a run to be trained (see list)")
    print(f"{len(todo)} runs in this partition ({len(skip)} reused from Step 4B-2)", flush=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for k, s in enumerate(todo, 1):
        out = base / "runs" / s["tag"]
        held = lock(base / "_locks" / f"{s['tag']}.lock")
        if held is None:
            raise SystemExit(f"{s['tag']} is being run by another process; stopping")
        if out.exists() and any(out.iterdir()) and not (out / "result.json").exists() and not (out / "resume.pt").exists():
            if os.environ.get("RESTART") != "1":
                raise SystemExit(f"{out} is incomplete without a resume state. Nothing changed. Use RESTART=1.")
            shutil.move(str(out), f"{out}.moved_{stamp}")
            print(f"moved {out} aside (kept)")
        cmd = command(s, a, out)
        log = log_dir / f"run_{s['tag']}_{stamp}.log"
        with (log_dir / "commands.txt").open("a", encoding="utf-8") as fh:
            fh.write(f"# {time.strftime('%F %T')} GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}\n{' '.join(cmd)}\n")
        print(f"{time.strftime('%F %T')} [{k}/{len(todo)}] {s['tag']}   log: {log}", flush=True)
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                fh.write(line)
                fh.flush()
            rc = proc.wait()
        held.close()
        if rc:
            failed = base / "failed_runs.csv"
            rows = c4.read_csv(failed) if failed.exists() else []
            c4.write_csv(failed, rows + [{"at": time.strftime("%F %T"), "tag": s["tag"], "exit_code": rc, "log": str(log)}])
            print(f"FAILED {s['tag']} (exit {rc}). Stopping; see {log}", flush=True)
            return rc
    print(f"{time.strftime('%F %T')} all runs of this partition are complete")
    return 0


def show(exp: str, a, specs, status_only: bool) -> int:
    base = Path(a.dir)
    skip = reused_tags(base) if exp == "A" else set()
    done = 0
    for i, s in enumerate(specs, 1):
        out = base / "runs" / s["tag"]
        if s["tag"] in skip:
            state = "reused from Step 4B-2"
        elif (out / "result.json").exists():
            state = "complete"
        elif (out / "status.json").exists():
            j = c4.read_json(out / "status.json")
            state = f"{j['state']} epoch {j.get('epoch', '-')}/{j.get('of', '-')}"
        else:
            state = "possibly reused from Step 4B-2 (decided by refs)" if exp == "A" and s["seed"] == 0 and not status_only else "not started"
        done += state.startswith(("complete", "reused"))
        print(f"{i:3d}  {s['tag']:40s} {c4.KINDS[s['kind']][4]:32s} weight {c4.KINDS[s['kind']][3]:g}  {state}")
    print(f"{len(specs)} runs in the matrix, {done} available")
    return 0


def main(exp: str, argv=None) -> int:
    p = argparse.ArgumentParser(description=f"Step 4C-{exp}")
    p.add_argument("command", choices=["list", "status", "refs", "baseline", "run"])
    p.add_argument("--dir", default=str(c4.exp_dir(exp)))
    p.add_argument("--runs_root", default=str(c4.ROOT))
    p.add_argument("--data_path", default="")
    p.add_argument("--data_dir", default=str(c4.exp_dir("C") / "generated_data"))
    p.add_argument("--pretrained", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", default="", help="comma list; default A: 0-4, B and C: 0 (seeds 1,2 need authorisation)")
    p.add_argument("--only", default="", help="run one tag")
    p.add_argument("--partition", default="1/1", help="i/n: this process takes every n-th run, starting at i")
    p.add_argument("--independent_pretrain", action="store_true", help="OPTIONAL study")
    p.add_argument("--pretrained_sha", default="")
    p.add_argument("--tiny", action="store_true", help="smoke test only")
    p.add_argument("--smoke_eval", type=int, default=0)
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)  # smoke test only: what follows -- goes to step4c_train.py
    a = p.parse_args(argv[:cut])
    a.extra = argv[cut + 1:]
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
    specs = c4.matrix(exp, seeds)
    if a.command in ("list", "status"):
        return show(exp, a, specs, a.command == "status")
    if a.command == "refs":
        reuse_manifest(a)
        return 0
    if a.command == "baseline":
        return baseline(exp, a)
    return run_matrix(exp, a, specs)

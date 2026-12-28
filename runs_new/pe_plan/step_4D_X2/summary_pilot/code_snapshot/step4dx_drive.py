#!/usr/bin/env python3
"""Step 4D-X driver.  python step4dx_drive.py <list|status|frozen|gradients|run|evaluate> --stage 1|2|3 [--subset pilot|all]
Training is sequential, locked, resumable, one subprocess per run; finished identical runs are reused, never overwritten."""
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
import pe_plan_common as pc  # noqa: E402
import step4c_common as c4  # noqa: E402
import step4c_drive as drive  # noqa: E402  (lock)
import step4d_drive as drive4d  # noqa: E402  (partition)
import step4dx_common as dx  # noqa: E402


def specs_for(stage: int, subset: str = "all") -> list[dict]:
    if stage == 1:  # frozen: one evaluation per architecture and strength
        return [dx.spec(a, 1.0, e) for e in dx.EPSILONS for a in dx.ARCHS]
    if stage == 2:
        return dx.pilot_matrix() if subset == "pilot" else dx.full_matrix()
    return dx.sparse_matrix()


def frozen_specs(stage: int) -> list[dict]:
    if stage == 1:
        return specs_for(1)
    import step4d_common as d
    return [dx.spec(a, 1.0, 0.5, n_obs=n) for n in d.N_OBS for a in dx.X3_ARCHS]


def command(s: dict, a, out: Path, extra_args=()) -> list[str]:
    cmd = [sys.executable, str(HERE / "step4dx_train.py"), "--stage", str(a.stage), "--arch", s["arch"], "--f_init", str(s["f_init"]),
           "--epsilon", str(s["epsilon"]), "--n_obs", str(s["n_obs"]), "--seed", str(s["seed"]), "--data_path", a.data_path,
           "--gen_c", a.gen_c, "--pretrained", a.pretrained, "--output_dir", str(out), "--runs_root", a.runs_root,
           "--device", a.device, "--verify_status", str(Path(a.dir) / "verify" / "status.json")]
    if a.val_only:
        cmd.append("--val_only")
    if a.tiny:
        cmd += ["--pretrained_sha", a.pretrained_sha]
    return cmd + list(extra_args) + a.extra


def verify_record(a) -> dict:
    status = Path(a.dir) / "verify" / "status.json"
    v = c4.read_json(status) if status.exists() else {}
    return v if v.get("script_sha256") == dx.code_hashes() and v.get("state") == "passed" else {}


def reuse_of(s, a) -> Path | None:
    if a.tiny or (s["cross_bias"] == "none" and os.environ.get("FRESH_CONTROLS") == "1"):
        return None
    data = c4.data_file(Path(a.gen_c), s["epsilon"])
    if not data.exists():
        return None
    found = dx.reusable(s, pc.sha256_file(data), verify_record(a), a.val_only)
    return None if found is None or found == Path(a.dir) / "runs" / s["tag"] else found


def select(a, specs):
    i, n = drive4d.partition(a.partition)
    todo = [s for k, s in enumerate(specs) if k % n == i and (not a.only or a.only in (s["tag"], s["arch"]))]
    if a.only and not todo:
        raise SystemExit(f"'{a.only}' is not a run of this stage/partition (see list)")
    return i, n, todo


def launch(a, cmd: list[str], tag: str, log_dir: Path) -> int:
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"run_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    with (log_dir / "commands.txt").open("a", encoding="utf-8") as fh:
        fh.write(f"# {time.strftime('%F %T')} GPU={os.environ.get('CUDA_VISIBLE_DEVICES')} PART={a.partition}\n{' '.join(cmd)}\n")
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            fh.write(line)
            fh.flush()
        rc = proc.wait()
    if rc:
        failed = Path(a.dir) / "failed_runs.csv"
        rows = c4.read_csv(failed) if failed.exists() else []
        c4.write_csv(failed, rows + [{"at": time.strftime("%F %T"), "tag": tag, "exit_code": rc, "log": str(log)}])
        print(f"FAILED {tag} (exit {rc}). Stopping; see {log}", flush=True)
    return rc


def run_matrix(a, specs, gradients_only: bool = False) -> int:
    base = Path(a.dir)
    i, n, todo = select(a, specs)
    record = base / f"reused_runs_part{i}of{n}.csv"
    manifest = {r["tag"]: r for r in (c4.read_csv(record) if record.exists() else [])}
    durations = []
    for k, s in enumerate(todo, 1):
        out = base / ("initial_gradients" if gradients_only else "runs") / s["tag"]
        if gradients_only:
            if (out / "grad_diag.csv").exists():
                continue
        else:
            found = reuse_of(s, a)
            if found is not None:
                manifest[s["tag"]] = {"tag": s["tag"], "source": str(found), "result_sha256": pc.sha256_file(found / "result.json"),
                                      "final_pt_sha256": c4.read_json(found / "result.json")["final_pt_sha256"]}
                c4.write_csv(record, list(manifest.values()))
                print(f"[{k}/{len(todo)}] {s['tag']}: verified identical run reused from {found}", flush=True)
                continue
        held = drive.lock(base / "_locks" / f"{out.parent.name}_{s['tag']}.lock")
        if held is None:
            raise SystemExit(f"{s['tag']} is being run by another process; stopping")
        if not gradients_only and out.exists() and any(out.iterdir()) and not (out / "result.json").exists() and not (out / "resume.pt").exists():
            if os.environ.get("RESTART") != "1":
                raise SystemExit(f"{out} is incomplete without a resume state. Nothing changed. Use RESTART=1.")
            shutil.move(str(out), f"{out}.moved_{time.strftime('%Y%m%d_%H%M%S')}")
            print(f"moved {out} aside (kept)")
        if gradients_only:
            shutil.rmtree(out, ignore_errors=True)  # only this command's own unfinished measurement folder
        eta = f"  (about {sum(durations) / len(durations) * (len(todo) - k + 1) / 3600:.1f} h left)" if durations else ""
        print(f"{time.strftime('%F %T')} [{k}/{len(todo)}] {s['tag']}{eta}", flush=True)
        t0 = time.time()
        extra = ["--initial_gradients_only"] if gradients_only else []
        rc = launch(a, command(s, a, out, extra), ("grad_" if gradients_only else "") + s["tag"], base / "_launch")
        held.close()
        if rc:
            return rc
        if time.time() - t0 > 30:
            durations.append(time.time() - t0)
    print(f"{time.strftime('%F %T')} all {'initial-gradient measurements' if gradients_only else 'runs'} of this partition are complete")
    return 0


def run_frozen(a) -> int:
    import step4dx_frozen as fz
    base = Path(a.dir)
    _, _, todo = select(a, frozen_specs(a.stage))
    for k, s in enumerate(todo, 1):
        tag = fz.frozen_tag(s)
        print(f"{time.strftime('%F %T')} [{k}/{len(todo)}] frozen {tag}", flush=True)
        held = drive.lock(base / "_locks" / f"frozen_{tag}.lock")
        if held is None:
            raise SystemExit(f"{tag} is being evaluated by another process; stopping")
        print("   ", fz.frozen(a, s, base / "frozen" / tag), flush=True)
        held.close()
    return 0


def run_evaluate(a, specs) -> int:
    import step4dx_frozen as fz
    base = Path(a.dir)
    _, _, todo = select(a, specs)
    missing = 0
    for k, s in enumerate(todo, 1):
        run, source = base / "runs" / s["tag"], f"step_4D_X{a.stage}"
        if not (run / "result.json").exists():
            found = reuse_of(s, a)
            if found is None:
                missing += 1
                print(f"[{k}/{len(todo)}] {s['tag']}: not finished, skipped", flush=True)
                continue
            run, source = found, f"reused from {found.parent.parent.name}"
        held = drive.lock(base / "_locks" / f"eval_{s['tag']}.lock")
        if held is None:
            raise SystemExit(f"{s['tag']} is being evaluated by another process; stopping")
        print(f"{time.strftime('%F %T')} [{k}/{len(todo)}] evaluate {s['tag']}", flush=True)
        print("   ", fz.finished(a, s, run, source, base / "evaluations" / s["tag"]), flush=True)
        held.close()
    print(f"evaluation finished; {missing} runs not available yet")
    return 0


def show(a, specs) -> int:
    base, done = Path(a.dir), 0
    for k, s in enumerate(specs, 1):
        if a.stage == 1:
            tag = f"{s['arch']}_eps{s['epsilon']:.2f}_n{s['n_obs']}"
            state = "complete" if (base / "frozen" / tag / "summary.json").exists() else "not started"
        else:
            tag, out = s["tag"], base / "runs" / s["tag"]
            if (out / "result.json").exists():
                state = "complete"
            elif (out / "status.json").exists():
                j = c4.read_json(out / "status.json")
                state = f"{j['state']} epoch {j.get('epoch', '-')}/{j.get('of', '-')}"
            else:
                found = reuse_of(s, a) if a.data_path else None
                state = f"reusable: {found.parent.parent.name}" if found else "not started"
            if (base / "evaluations" / tag / "summary.json").exists():
                state += " + evaluated"
        done += state.startswith(("complete", "reusable"))
        print(f"{k:3d}  {tag:40s} {state}")
    print(f"{len(specs)} entries, {done} available")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["list", "status", "frozen", "gradients", "run", "evaluate"])
    p.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--subset", choices=["pilot", "all"], default="all")
    p.add_argument("--dir", default="")
    p.add_argument("--runs_root", default=str(c4.ROOT))
    p.add_argument("--data_path", default="")
    p.add_argument("--gen_c", default=str(c4.exp_dir("C") / "generated_data"))
    p.add_argument("--pretrained", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--only", default="")
    p.add_argument("--partition", default="0/1")
    p.add_argument("--val_only", action="store_true")
    p.add_argument("--tiny", action="store_true", help="smoke test only")
    p.add_argument("--smoke_eval", type=int, default=0)
    p.add_argument("--pretrained_sha", default="")
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)  # smoke test only: what follows -- goes to the trainer
    a = p.parse_args(argv[:cut])
    a.extra = argv[cut + 1:]
    a.dir = a.dir or str(dx.stage_dir(a.stage))
    if a.smoke_eval and not a.tiny:
        raise SystemExit("--smoke_eval is for smoke tests only")
    specs = specs_for(a.stage, a.subset)
    if a.command in ("list", "status"):
        return show(a, specs)
    if a.command == "frozen":
        if a.stage == 2:
            raise SystemExit("frozen diagnostics belong to 4D-X1 (and the 4D-X3 baselines)")
        return run_frozen(a)
    if a.stage == 1:
        raise SystemExit("4D-X1 trains nothing: use 'frozen'")
    if a.command == "gradients":
        return run_matrix(a, [s for s in specs if s["epsilon"] == 0.5 and s["n_obs"] == 1000], gradients_only=True)
    if a.command == "evaluate":
        return run_evaluate(a, specs)
    return run_matrix(a, specs)


if __name__ == "__main__":
    raise SystemExit(main())

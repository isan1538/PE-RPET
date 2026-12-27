#!/usr/bin/env python3
"""Step 4D driver for stages 2-6: list, status, run (sequential, locked, resumable, one subprocess per run),
calibrate (stage 4), baseline (stage 5).  python step4d_drive.py <command> --stage N ..."""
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
import step4c_drive as drive  # noqa: E402  (lock)
import step4d_common as d  # noqa: E402


def specs_for(stage: int) -> list[dict]:
    if stage == 2:
        import step4d_oracle as orc
        return orc.matrix()
    return d.matrix(stage)


def partition(text: str) -> tuple[int, int]:
    """PART=i/n with 0 <= i < n: this process takes runs i, i+n, i+2n, ..."""
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise SystemExit(f"PART must be i/n, got {text!r}")
    if not (n >= 1 and 0 <= i < n):
        raise SystemExit(f"PART={text}: need 0 <= i < n (for two GPUs use 0/2 and 1/2)")
    return i, n


def command(s: dict, a, out: Path) -> list[str]:
    status = str(Path(a.dir) / "verify" / "status.json")
    common = ["--data_path", a.data_path, "--gen_c", a.gen_c, "--pretrained", a.pretrained, "--output_dir", str(out),
              "--runs_root", a.runs_root, "--device", a.device, "--verify_status", status]
    if a.val_only:
        common.append("--val_only")
    if a.tiny:
        common += ["--pretrained_sha", a.pretrained_sha]
    if a.stage == 2:
        return [sys.executable, str(HERE / "step4d_oracle.py"), "--config", s["config"], "--epsilon", str(s["epsilon"]), *common, *a.extra]
    cmd = [sys.executable, str(HERE / "step4d_train.py"), "--stage", str(a.stage), "--model", s["model"], "--f_init", str(s["f_init"]),
           "--epsilon", str(s["epsilon"]), "--mech", s["mech"], "--n_obs", str(s["n_obs"]), "--w_pde", repr(s["w_pde"]),
           "--w_reg", repr(s["w_reg"]), "--seed", str(s["seed"]), "--gen_6", a.gen_6]
    cmd += (["--cond"] if s["cond"] else []) + (["--no_att"] if s["no_att"] else [])
    if os.environ.get("LR_COEF"):
        cmd += ["--lr_coef", os.environ["LR_COEF"]]
    return cmd + common + a.extra


def reuse_of(s, a) -> Path | None:
    if a.stage == 2 or a.tiny:
        return None
    import pe_plan_common as pc
    data_path = d.data_paths(s, a.data_path, Path(a.gen_c), Path(a.gen_6))[0]
    if not data_path.exists():
        return None
    status = Path(a.dir) / "verify" / "status.json"
    verify = c4.read_json(status) if status.exists() else {}
    if verify.get("script_sha256") != d.code_hashes():
        verify = {}
    found = d.reusable(s, pc.sha256_file(data_path), verify, a.val_only, float(os.environ.get("LR_COEF") or d.LR_COEF))
    return None if found is None or found == Path(a.dir) / "runs" / s["tag"] else found


def run_matrix(a, specs) -> int:
    base = Path(a.dir)
    i, n = partition(a.partition)
    todo = [s for k, s in enumerate(specs) if k % n == i and (not a.only or s["tag"] == a.only)]
    if a.only and not todo:
        raise SystemExit(f"'{a.only}' is not a run of this stage/partition (see list)")
    log_dir = base / "_launch"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    record = base / f"reused_runs_part{i}of{n}.csv"
    manifest, durations = {r["tag"]: r for r in (c4.read_csv(record) if record.exists() else [])}, []
    for k, s in enumerate(todo, 1):
        out = base / "runs" / s["tag"]
        found = reuse_of(s, a)
        if found is not None:
            manifest[s["tag"]] = {"tag": s["tag"], "source": str(found), "result_sha256": __import__("pe_plan_common").sha256_file(found / "result.json")}
            c4.write_csv(record, list(manifest.values()))
            print(f"[{k}/{len(todo)}] {s['tag']}: verified identical run reused from {found}", flush=True)
            continue
        held = drive.lock(base / "_locks" / f"{s['tag']}.lock")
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
            fh.write(f"# {time.strftime('%F %T')} GPU={os.environ.get('CUDA_VISIBLE_DEVICES')} PART={a.partition}\n{' '.join(cmd)}\n")
        eta = f"  (about {sum(durations) / len(durations) * (len(todo) - k + 1) / 3600:.1f} h left)" if durations else ""
        print(f"{time.strftime('%F %T')} [{k}/{len(todo)}] {s['tag']}{eta}   log: {log}", flush=True)
        t0 = time.time()
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                fh.write(line)
                fh.flush()
            rc = proc.wait()
        held.close()
        if time.time() - t0 > 30:
            durations.append(time.time() - t0)
        if rc:
            failed = base / "failed_runs.csv"
            rows = c4.read_csv(failed) if failed.exists() else []
            c4.write_csv(failed, rows + [{"at": time.strftime("%F %T"), "tag": s["tag"], "exit_code": rc, "log": str(log)}])
            print(f"FAILED {s['tag']} (exit {rc}). Stopping; see {log}", flush=True)
            return rc
    print(f"{time.strftime('%F %T')} all runs of this partition are complete")
    return 0


def show(a, specs) -> int:
    base, done = Path(a.dir), 0
    for k, s in enumerate(specs, 1):
        out = base / "runs" / s["tag"]
        if (out / "result.json").exists():
            state = "complete"
        elif (out / "status.json").exists():
            j = c4.read_json(out / "status.json")
            state = f"{j['state']} epoch {j.get('epoch', '-')}/{j.get('of', '-')}"
        else:
            found = reuse_of(s, a) if a.data_path else None
            state = f"reusable: {found.parent.parent.name}" if found else "not started"
        done += state.startswith(("complete", "reusable"))
        print(f"{k:3d}  {s['tag']:58s} {state}")
    print(f"{len(specs)} runs in the matrix, {done} available")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["list", "status", "run", "calibrate", "baseline"])
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--dir", default="")
    p.add_argument("--runs_root", default=str(d.ROOT))
    p.add_argument("--data_path", default="")
    p.add_argument("--gen_c", default=str(c4.exp_dir("C") / "generated_data"))
    p.add_argument("--gen_6", default=str(d.stage_dir(6) / "generated_data"))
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
    a.dir = a.dir or str(d.stage_dir(a.stage))
    specs = specs_for(a.stage)
    if a.command in ("list", "status"):
        return show(a, specs)
    if a.command == "baseline":
        import step4d_sparsity as sp
        return sp.frozen_baseline(a, (0.5, 0.0) if os.environ.get("EPS0") == "1" else (0.5,))
    if a.command == "calibrate":
        import step4d_weights as we
        return we.calibrate(specs, Path(a.dir), lambda s, out: command(s, a, out))
    return run_matrix(a, specs)


if __name__ == "__main__":
    raise SystemExit(main())

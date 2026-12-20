#!/usr/bin/env python3
"""Preflight for the PE-RPET plan Darcy runs. Reads only; changes nothing. Exit code 1 on any FAIL.

Checks: git checkout, Python / torch / CUDA, free GPU memory, data file and its SHA-256, the
pretrained checkpoint (SHA-256, epoch, best_metric, u_scale versus the reference run.json), the
reference run.json arguments, output directory state, disk space, importability of the new scripts.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EXPECTED_DATA_SHA = "60b9551f1b8d07d49f431329a266cdeb9c8077b160b48652c95e4adc346fc5f6"
failures = []


def say(ok, msg):
    print(("OK    " if ok else "FAIL  ") + msg, flush=True)
    if not ok:
        failures.append(msg)


def sh(cmd, cwd=None):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--reference_run_json", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--files", nargs="*", default=["darcy_pe_v2.py", "pe_plan_common.py", "pe_plan_preflight.py",
                    "run_pe_plan_step1a.sh", "collect_pe_plan.py", "darcy_pe.py"], help="code files that must exist")
    ap.add_argument("--step1a_run_json", default="", help="Step 1A run.json: the checkpoint sha256 must equal its")
    a = ap.parse_args()

    print("== git (read only)")
    print("branch:", sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], a.repo))
    print("commit:", sh(["git", "rev-parse", "HEAD"], a.repo))
    print("remote:\n" + sh(["git", "remote", "-v"], a.repo))
    dirty = sh(["git", "status", "--porcelain"], a.repo)
    print("uncommitted changes:", "none" if not dirty else "\n" + dirty)
    for f in a.files:
        say((HERE / f).exists(), f"code file present: {f}")

    print("== environment")
    import torch
    print("python:", sys.executable, sys.version.split()[0])
    print("torch:", torch.__version__, "cuda:", torch.version.cuda)
    say(torch.cuda.is_available(), "CUDA available")
    if torch.cuda.is_available():
        say(a.gpu < torch.cuda.device_count(), f"GPU index {a.gpu} exists ({torch.cuda.device_count()} GPUs)")
        free, total = torch.cuda.mem_get_info(a.gpu)
        print(f"GPU {a.gpu}: {torch.cuda.get_device_name(a.gpu)}  free {free / 2**30:.1f} GiB of {total / 2**30:.1f} GiB")
        say(free > 12 * 2**30, "at least 12 GiB free on the selected GPU (the reference run peaked at 7.3 GB)")
    print(sh(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv"]))
    du = shutil.disk_usage(a.repo)
    say(du.free > 2 * 2**30, f"disk free {du.free / 2**30:.1f} GiB")

    print("== data and checkpoint")
    import hashlib
    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for c in iter(lambda: fh.read(1 << 20), b""):
                h.update(c)
        return h.hexdigest()
    dp_ = Path(a.data_path)
    say(dp_.exists(), f"data exists: {dp_}")
    if dp_.exists():
        s = sha(dp_)
        say(s == EXPECTED_DATA_SHA, f"data sha256 {s}")
    cp = Path(a.ckpt)
    say(cp.exists(), f"checkpoint exists: {cp}")
    ref = json.loads(Path(a.reference_run_json).read_text(encoding="utf-8"))
    if cp.exists():
        csha = sha(cp)
        print("checkpoint sha256:", csha)
        if a.step1a_run_json:
            s1a = json.loads(Path(a.step1a_run_json).read_text(encoding="utf-8"))
            say(s1a.get("init_checkpoint_sha256") == csha,
                f"checkpoint sha256 equals the one used in Step 1A ({s1a.get('init_checkpoint_sha256')})")
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        ri = ref["init_info"]
        say(ck.get("epoch") == ri["epoch"] and abs(float(ck["best_metric"]) - float(ri["best_metric"])) < 1e-12
            and abs(float(ck["u_scale"]) - float(ri["u_scale"])) < 1e-12,
            f"checkpoint epoch {ck.get('epoch')}, best_metric {ck.get('best_metric')}, u_scale {ck.get('u_scale')} "
            f"== reference init_info {ri}")
        say(ref["args"]["init_checkpoint"].endswith("pet_data/pet/seed_0/best.pt"),
            f"reference run.json init_checkpoint: {ref['args']['init_checkpoint']}")

    print("== reference run (runs_new/darcy_pe/goodstart/pet_f0.936_s0/run.json)")
    keys = ("method", "seed", "f_init", "epochs", "lr", "lr_f", "w_data", "w_bc", "w_pde", "batch_size", "grad_accum",
            "pde_batch_size", "n_obs", "sensor_seed", "exclude_jump_cells", "freeze_network", "weight_decay",
            "warmup_frac", "min_lr_ratio", "grad_clip", "dropout")
    print({k: ref["args"][k] for k in keys})

    print("== output directory")
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        print(f"NOTE  output dir exists and is not empty: {out}  (the run will refuse to overwrite; see launcher)")
    else:
        say(True, f"output dir free: {out}")

    print("== new scripts import")
    try:
        import darcy_pe_v2  # noqa: F401
        import pe_plan_common  # noqa: F401
        say(True, "darcy_pe_v2 and pe_plan_common import")
    except Exception as exc:  # noqa: BLE001
        say(False, f"import failed: {exc!r}")

    print("\nPREFLIGHT " + ("FAILED: " + "; ".join(failures) if failures else "PASSED"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

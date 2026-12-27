#!/usr/bin/env python3
"""Step 4D-4: gradient measurements at initialisation for every candidate weight (no training). Weights stay fixed in
each run; nothing is selected here."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step4c_common as c4  # noqa: E402


def calibrate(specs, base: Path, command) -> int:
    """command(spec, out_dir) -> argument list of the trainer."""
    rows = []
    for s in specs:
        out = base / "calibration" / s["tag"]
        if not (out / "grad_diag.csv").exists():
            rc = subprocess.run(command(s, out) + ["--calibrate_only"]).returncode
            if rc:
                return rc
        for r in c4.read_csv(out / "grad_diag.csv"):
            rows.append({"tag": s["tag"], "model": s["model"], "w_pde": s["w_pde"], "w_reg": s["w_reg"],
                         "effective_regularisation_w_pde_times_w_reg": s["w_pde"] * s["w_reg"], "f_init": s["f_init"], **r})
    c4.write_csv(base / "calibration" / "gradient_calibration.csv", rows)
    print(f"{len(specs)} configurations measured -> {base / 'calibration' / 'gradient_calibration.csv'}")
    return 0

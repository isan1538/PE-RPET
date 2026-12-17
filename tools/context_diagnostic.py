"""Re-score every saved R-PET/PET checkpoint with two encoder contexts (no training).

    python tools/context_diagnostic.py      # writes results/diagnostics/context_protocol.csv

full   = original protocol: context is the whole t=100 snapshot with true u,v.
sparse = context is only the run's own training points (added at migration, 2026-12-17).
"""
import contextlib
import csv
import io
import os
import re

import torch

from verify import ROOT, reevaluate

with open(os.path.join(ROOT, "results", "ledger.csv"), encoding="utf-8") as f:
    runs = list(csv.DictReader(f))

rows = []
device = "cuda" if torch.cuda.is_available() else "cpu"
for r in runs:
    if r["mode"] not in ("physics", "residual") or r["same_run_as"] or not r["rel_l2_avg"]:
        continue
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        reproduced = reevaluate(r["run"], device)
    text = log.getvalue()

    def numbers(tag):
        line = next(x for x in text.splitlines() if x.strip().startswith(tag))
        return [float(v) for v in re.findall(r"\d\.\d+", line.split(":", 1)[1])]

    full, sparse = numbers("full"), numbers("sparse")
    rows.append(dict(run=r["run"], mode=r["mode"], n_train=r["n_train"], seed=r["seed"],
                     Re_assumed_fixed=r["Re_assumed_fixed"], Re_estimated=r["Re_estimated"],
                     saved_metrics_reproduced=reproduced,
                     full_rel_l2_avg=round(sum(full) / 3, 5),
                     sparse_rel_l2_u=sparse[0], sparse_rel_l2_v=sparse[1], sparse_rel_l2_p=sparse[2],
                     sparse_rel_l2_avg=round(sum(sparse) / 3, 5)))
    print(r["run"], reproduced, rows[-1]["full_rel_l2_avg"], rows[-1]["sparse_rel_l2_avg"], flush=True)

os.makedirs(os.path.join(ROOT, "results", "diagnostics"), exist_ok=True)
with open(os.path.join(ROOT, "results", "diagnostics", "context_protocol.csv"), "w",
          newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "runs")

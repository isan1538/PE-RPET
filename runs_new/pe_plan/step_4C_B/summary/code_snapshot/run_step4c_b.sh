#!/usr/bin/env bash
# Step 4C-B. True source 0.25-3, models B and E, f_init 0.4 and 2.5, seed 0.
#   bash run_step4c_b.sh list        print the whole run matrix (no training)
#   bash run_step4c_b.sh preflight   read-only checks
#   bash run_step4c_b.sh verify      checks before training
#   bash run_step4c_b.sh one         one run (TAG=... from list; default the first)
#   bash run_step4c_b.sh all         every run; verified complete runs are skipped; an interrupted run resumes
#   bash run_step4c_b.sh status | collect
# Env: GPU (0), PART=i/2 (split over two GPUs), RESTART=1 (move an unresumable run aside), SEEDS=1,2 (only when authorised).
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXP=B
PY_EXP=step4c_source_scaling.py
FIRST_TAG=B_ftrue0.25_f0.4_seed0
source "$HERE/run_step4c_common.sh"

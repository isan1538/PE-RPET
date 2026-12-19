#!/usr/bin/env bash
# Follow-up runs after the frozen check (Step 3). Run inside tmux on the GPU host, one stage after
# the other. Each stage reuses run_darcy_pe_remote.sh (resumable: finished runs are skipped).
#
#   Stage 1  fonly      network frozen, only f learns, several starting guesses, 10 epochs each.
#                       Expect every start to end near 0.936 (the closed-form value of Step 3).
#   Stage 2  goodstart  joint training (network + f) starting from a good f (0.936, and 1.0),
#                       60 epochs, PET and R-PET. Question: does the field still degrade?
#
# Usage (from PE-RPET/code/darcy_pe):
#   DRY_RUN=1 bash run_darcy_followups.sh            # print commands only
#   bash run_darcy_followups.sh 2>&1 | tee -a darcy_followups.out
# Variables: STAGES ("1 2"), GPU, JOBS, SEEDS_F (stage 1), SEEDS_G (stage 2), plus anything
# run_darcy_pe_remote.sh reads (RPET_CODE, VENV, ...).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGES=${STAGES:-"1 2"}
GPU=${GPU:-0}
JOBS=${JOBS:-4}
SEEDS_F=${SEEDS_F:-"0"}
SEEDS_G=${SEEDS_G:-"0"}

for S in $STAGES; do
  if [[ "$S" == 1 ]]; then
    echo "=== stage 1: f only (network frozen) $(date '+%F %T')"
    RUN_TAG=fonly GPU=$GPU JOBS=$JOBS SEEDS="$SEEDS_F" METHODS="pet rpet" \
      F_INITS="0.3 0.936 2.0 4.0" EPOCHS=10 EXTRA_ARGS="--freeze_network" \
      bash "$HERE/run_darcy_pe_remote.sh"
  elif [[ "$S" == 2 ]]; then
    echo "=== stage 2: joint training from a good f $(date '+%F %T')"
    RUN_TAG=goodstart GPU=$GPU JOBS=$JOBS SEEDS="$SEEDS_G" METHODS="pet rpet" \
      F_INITS="0.936 1.0" EPOCHS=60 \
      bash "$HERE/run_darcy_pe_remote.sh"
  fi
done
echo "=== all stages finished $(date '+%F %T')"

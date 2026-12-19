#!/usr/bin/env bash
# Follow-up 2: two ways to stop joint training from wrecking the field. Run inside tmux on the GPU host.
# Each stage reuses run_darcy_pe_remote.sh (resumable: finished runs are skipped). Start: the same
# data-stage checkpoints as before. PET and R-PET, f start 0.936 (good) and 2.0 (bad), seed 0.
#
#   Stage A  alternate   alternate phases: 3 epochs f only (network frozen) -> 3 epochs network only
#                        (f frozen) -> repeat. 63 epochs = 10 full cycles + a last f phase, so the final
#                        f is fitted to the final network. Results: runs_new/darcy_pe/alternate/
#   Stage B  nojump      ordinary joint training (network + f together, 60 epochs) but cells next to
#                        permeability jumps are left out of the physics term (--exclude_jump_cells).
#                        Results: runs_new/darcy_pe/nojump/
#
# Usage (from PE-RPET/code/darcy_pe):
#   DRY_RUN=1 bash run_darcy_followups2.sh
#   bash run_darcy_followups2.sh 2>&1 | tee -a darcy_followups2.out
# Variables: STAGES ("A B"), GPU, JOBS (4), SEEDS (0), F_INITS ("0.936 2.0"), F_EPOCHS (3), NET_EPOCHS (3)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGES=${STAGES:-"A B"}
GPU=${GPU:-0}
JOBS=${JOBS:-4}
SEEDS=${SEEDS:-"0"}
F_INITS=${F_INITS:-"0.936 2.0"}
F_EPOCHS=${F_EPOCHS:-3}
NET_EPOCHS=${NET_EPOCHS:-3}
CYCLE=$((F_EPOCHS + NET_EPOCHS))
ALT_EPOCHS=${ALT_EPOCHS:-$((10 * CYCLE + F_EPOCHS))}

for S in $STAGES; do
  if [[ "$S" == A ]]; then
    echo "=== stage A: alternate f / network $(date '+%F %T')"
    RUN_TAG=alternate GPU=$GPU JOBS=$JOBS SEEDS="$SEEDS" METHODS="pet rpet" F_INITS="$F_INITS" \
      EPOCHS=$ALT_EPOCHS \
      EXTRA_ARGS="--alternate --f_epochs $F_EPOCHS --net_epochs $NET_EPOCHS --eval_every $F_EPOCHS" \
      bash "$HERE/run_darcy_pe_remote.sh"
  elif [[ "$S" == B ]]; then
    echo "=== stage B: joint training without jump cells $(date '+%F %T')"
    RUN_TAG=nojump GPU=$GPU JOBS=$JOBS SEEDS="$SEEDS" METHODS="pet rpet" F_INITS="$F_INITS" \
      EPOCHS=60 EXTRA_ARGS="--exclude_jump_cells" \
      bash "$HERE/run_darcy_pe_remote.sh"
  fi
done
echo "=== all stages finished $(date '+%F %T')"

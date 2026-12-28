#!/usr/bin/env bash
# Step 4D-X2: matched joint training. pilot = 12 runs at eps 0.5; all = 48 runs (pilot runs are kept).
# XA and XD reuse the Step 4C-C PET and constrained R-PET runs when the replay reproduces them.
#   bash run_step4dx_2.sh list|preflight|verify|one|pilot|all|status|collect
#   TAG=XC_eps0.50_f0.936_n1000_seed0 for one; PART=i/2, GPU=0|1; RESTART=1; FRESH_CONTROLS=1 retrains XA/XD too
#   SUBSET=pilot bash run_step4dx_2.sh collect      tables of the pilot only
# 'pilot' never starts the other 36 runs.
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE=2
source "$HERE/run_step4dx_common.sh"
train() {  # train <subset>: initial gradient ratios, training, then the common evaluation
  drive gradients --subset "$1" --partition "$PART" && drive run --subset "$1" --partition "$PART" && drive evaluate --subset "$1" --partition "$PART"
}
case "$MODE" in
  list) python "$HERE/step4dx_drive.py" list "${ARGS[@]}" ;;
  preflight) preflight ;;
  verify) preflight || exit 4; verify ;;
  one) ensure; TAG=${TAG:-XC_eps0.50_f0.936_n1000_seed0}; drive run --only "$TAG" && drive evaluate --only "$TAG" ;;
  pilot) ensure; train pilot ;;
  all) ensure; train all ;;
  status) status --subset "${SUBSET:-all}" ;;
  collect) python "$HERE/collect_step4dx_2.py" --subset "${SUBSET:-all}" ${PARTIAL:+--partial} ;;
  *) echo "usage: $0 list|preflight|verify|one|pilot|all|status|collect"; exit 2 ;;
esac

#!/usr/bin/env bash
# Step 4D-X1: frozen diagnostics of the six architectures (no weight is updated). 24 evaluations.
#   bash run_step4dx_1.sh list|preflight|verify|one|all|status|collect      TAG=XC for one architecture; PART=i/2, GPU=0|1
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE=1
source "$HERE/run_step4dx_common.sh"
case "$MODE" in
  list) python "$HERE/step4dx_drive.py" list "${ARGS[@]}" ;;
  preflight) preflight ;;
  verify) preflight || exit 4; verify ;;
  one) ensure; drive frozen --only "${TAG:-XC_eps0.50_f1.0_n1000_seed0}" ;;
  all) ensure; drive frozen --partition "$PART" ;;
  status) status ;;
  collect) python "$HERE/collect_step4dx_1.py" ${PARTIAL:+--partial} ;;
  *) echo "usage: $0 list|preflight|verify|one|all|status|collect"; exit 2 ;;
esac

#!/usr/bin/env bash
# Step 4D-X3 (OPTIONAL, only when authorised): sparse observations, eps 0.5, XA XC XD XF, both starts,
# 1000/500/250/100/50 nested sensors (40 runs; the 1000-sensor runs are reused) plus frozen baselines.
#   bash run_step4dx_3.sh list|preflight|verify|one|all|status|collect      TAG=... ; PART=i/2, GPU=0|1
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE=3
source "$HERE/run_step4dx_common.sh"
case "$MODE" in
  list) python "$HERE/step4dx_drive.py" list "${ARGS[@]}" ;;
  preflight) preflight ;;
  verify) preflight || exit 4; verify ;;
  one) ensure; TAG=${TAG:-XC_eps0.50_f0.936_n500_seed0}; drive run --only "$TAG" && drive evaluate --only "$TAG" ;;
  all) ensure; drive frozen --partition "$PART" && drive run --partition "$PART" && drive evaluate --partition "$PART" ;;
  status) status ;;
  collect) python "$HERE/collect_step4dx_3.py" ${PARTIAL:+--partial} ;;
  *) echo "usage: $0 list|preflight|verify|one|all|status|collect"; exit 2 ;;
esac

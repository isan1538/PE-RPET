#!/usr/bin/env bash
# Step 4D-2: correction network only, pressure and source frozen. 16 runs + 1 oracle (supervised) run.
#   bash run_step4d_2.sh list|preflight|verify|one|all|status|collect      TAG=... for one; PART=i/2, GPU=0|1, RESTART=1
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE=2
source "$HERE/run_step4d_common.sh"
case "$MODE" in
  list) python "$HERE/step4d_drive.py" list "${ARGS[@]}" ;;
  preflight) preflight ;;
  verify) preflight || exit 4; verify ;;
  one) ensure; drive run --only "${TAG:-D2-A_eps0.00_seed0}" ;;
  all) ensure; drive run --partition "$PART" ;;
  status) status ;;
  collect) collect ;;
  *) usage "-" ;;
esac

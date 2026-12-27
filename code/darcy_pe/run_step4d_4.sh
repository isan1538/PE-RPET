#!/usr/bin/env bash
# Step 4D-4: physics-weight (STUDY=pde) or correction-regularisation (STUDY=reg) study. Validation fields only by default.
#   BASIS=<neural|unres|fourier|legendre|bspline> STUDY=pde bash run_step4d_4.sh list|diagnostic|all|...
#   BASIS=... STUDY=reg W_PDE=<approved> bash run_step4d_4.sh ...
# diagnostic = gradient measurements at initialisation for every candidate weight (no training).
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE=4
source "$HERE/run_step4d_common.sh"
case "$MODE" in
  list) guard; python "$HERE/step4d_drive.py" list "${ARGS[@]}" ;;
  preflight) preflight ;;
  verify) preflight || exit 4; verify ;;
  diagnostic) ensure; drive calibrate ;;
  one) ensure; [ -n "${TAG:-}" ] || { echo "set TAG (see list)"; exit 2; }; drive run --only "$TAG" ;;
  all) ensure; drive run --partition "$PART" ;;
  status) guard; status ;;
  collect) guard; collect ;;
  *) usage "diagnostic" ;;
esac

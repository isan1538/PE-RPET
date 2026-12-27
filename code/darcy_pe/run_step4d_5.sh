#!/usr/bin/env bash
# Step 4D-5: sensor counts 1000/500/250/100/50 (nested), eps 0.5: PET, constrained R-PET and the approved structured R-PET.
#   BASIS=... W_PDE=... W_REG=... bash run_step4d_5.sh list|preflight|verify|diagnostic|one|all|status|collect
# diagnostic = frozen pretrained PET at every sensor count (no training). EPS0=1 adds the complete-physics control.
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE=5
source "$HERE/run_step4d_common.sh"
diagnostic() { drive baseline; }
case "$MODE" in
  list) guard; python "$HERE/step4d_drive.py" list "${ARGS[@]}" ;;
  preflight) preflight ;;
  verify) preflight || exit 4; verify ;;
  diagnostic) preflight || exit 4; verified || verify || exit 5; diagnostic ;;
  one) ensure; [ -n "${TAG:-}" ] || { echo "set TAG (see list)"; exit 2; }; drive run --only "$TAG" ;;
  all) ensure; drive run --partition "$PART" ;;
  status) guard; status ;;
  collect) guard; collect ;;
  *) usage "diagnostic" ;;
esac

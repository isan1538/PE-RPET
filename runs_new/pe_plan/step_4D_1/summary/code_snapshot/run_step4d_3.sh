#!/usr/bin/env bash
# Step 4D-3: structured correction bases. 12 new joint runs; PET / R-PET controls reused from Step 4C-C.
#   bash run_step4d_3.sh list|preflight|verify|analytical|one|all|status|collect
# Env: GPU, PART=i/2, RESTART=1, TAG, VAL_ONLY=1. OPTIONAL (need approval): COND=1, NO_ATT=1, LR_COEF=...
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE=3
source "$HERE/run_step4d_common.sh"
analytical() {
  mkdir -p "$LAUNCH"
  python "$HERE/step4d_basis.py" --data_dir "$GEN_C" --out_dir "$BASE/analytical" 2>&1 | tee "$LAUNCH/analytical_$STAMP.log"
  return "${PIPESTATUS[0]}"
}
case "$MODE" in
  list) python "$HERE/step4d_drive.py" list "${ARGS[@]}" ;;
  preflight) preflight ;;
  verify) preflight || exit 4; verify ;;
  analytical|diagnostic) analytical ;;
  one) ensure; drive run --only "${TAG:-fourier_C1_eps0.25_f0.936_n1000_wp0.00035_wr0.0001_seed0}" ;;
  all) ensure; drive run --partition "$PART" ;;
  status) status ;;
  collect) collect ;;
  *) usage "analytical" ;;
esac

#!/usr/bin/env bash
# Step 4D-1: projection observability. NO TRAINING (linear algebra; GPU only for inference with 4C-C checkpoints).
#   bash run_step4d_1.sh list|preflight|verify|one|all|status|collect|analytical|diagnostic
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE=1
source "$HERE/run_step4d_common.sh"
run() {
  mkdir -p "$LAUNCH"
  python "$HERE/step4d_observability.py" --data_dir "$GEN_C" --out_dir "$BASE" --data_path "$DATA" --device cuda 2>&1 | tee "$LAUNCH/analysis_$STAMP.log"
  return "${PIPESTATUS[0]}"
}
case "$MODE" in
  list) echo "4D-1: projection matrix, spectrum, minimum-norm recovery, projection families, learned-correction decomposition (no training runs)" ;;
  preflight) preflight ;;
  verify) preflight || exit 4; verify ;;
  one|all|analytical|diagnostic) preflight || exit 4; verified || verify || exit 5; run ;;
  status) status ;;
  collect) collect ;;
  *) usage "analytical, diagnostic (same as all)" ;;
esac

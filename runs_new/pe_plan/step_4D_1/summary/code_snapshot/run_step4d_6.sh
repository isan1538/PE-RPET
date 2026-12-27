#!/usr/bin/env bash
# Step 4D-6: other missing mechanisms C2-C6. Data and training need explicit approval.
#   bash run_step4d_6.sh data-test                          solver checks, amplitude table, 4 fields per split (CPU)
#   APPROVE_AMPLITUDES=1 bash run_step4d_6.sh data          full data sets (CPU), only after the table is approved
#   APPROVE_6=1 BASIS=... W_PDE=... W_REG=... MECH=C2,C3 bash run_step4d_6.sh list|one|all|status|collect
# Env: EPS=... (override levels), COND=1 (OPTIONAL conditional coefficients for field-dependent mechanisms)
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE=6
source "$HERE/run_step4d_common.sh"
approved() { [ "${APPROVE_6:-}" = 1 ] || { echo "Step 4D-6 production needs explicit approval (APPROVE_6=1)"; exit 2; }; }
data() {  # data <out> <limit>
  mkdir -p "$LAUNCH"
  python "$HERE/step4d_mechanisms.py" generate --data_path "$DATA" --out_dir "$1" --limit "$2" 2>&1 | tee "$LAUNCH/${MODE}_$STAMP.log"
  return "${PIPESTATUS[0]}"
}
case "$MODE" in
  data-test) T=$BASE/generated_data_subset; rm -f "$T/manifest.json"; data "$T" 4 ;;
  data) [ "${APPROVE_AMPLITUDES:-}" = 1 ] || { echo "Review $BASE/generated_data_subset/amplitude_table.csv first, then APPROVE_AMPLITUDES=1"; exit 2; }
        data "$GEN_6" 0 ;;
  list) guard; python "$HERE/step4d_drive.py" list "${ARGS[@]}" ;;
  preflight) preflight ;;
  verify) preflight || exit 4; verify ;;
  analytical|diagnostic) python "$HERE/step4d_solver.py" verify --out_dir "$BASE/solver" ;;
  one) approved; ensure; [ -n "${TAG:-}" ] || { echo "set TAG (see list)"; exit 2; }; drive run --only "$TAG" ;;
  all) approved; ensure; drive run --partition "$PART" ;;
  status) guard; status ;;
  collect) guard; collect ;;
  *) usage "data-test, data, analytical" ;;
esac

#!/usr/bin/env bash
# Step 4C-C. Missing forcing eps 0-0.5, models B, U, E, f_init 0.936 and 2.0, seed 0.
#   bash run_step4c_c.sh list        print the whole run matrix (no training)
#   bash run_step4c_c.sh preflight   read-only checks
#   bash run_step4c_c.sh data-test   generate and check a small subset (8 fields per split)
#   bash run_step4c_c.sh data        generate the full data set (CPU)
#   bash run_step4c_c.sh verify      checks before training
#   bash run_step4c_c.sh one         one run (TAG=... from list; default the first)
#   bash run_step4c_c.sh all         every run; verified complete runs are skipped; an interrupted run resumes
#   bash run_step4c_c.sh status | collect
# Env: GPU (0), PART=i/2 (split over two GPUs), RESTART=1 (move an unresumable run aside), SEEDS=1,2 (only when authorised).
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXP=C
PY_EXP=step4c_missing_physics.py
FIRST_TAG=B_eps0.00_f0.936_seed0
if [ "$MODE" = data ] || [ "$MODE" = data-test ]; then
  RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}; VENV=${VENV:-$RPET_CODE/../.venv-gpu}
  [ -f "$VENV/bin/activate" ] || { echo "MISSING environment $VENV"; exit 1; }
  source "$VENV/bin/activate"
  B=$HERE/../../runs_new/pe_plan/step_4C_C; mkdir -p "$B/_launch"
  if [ "$MODE" = data-test ]; then OUT=$B/generated_data_subset; EXTRA=(--limit 8 --refine_check 2); rm -f "$OUT/manifest.json"
  else OUT=$B/generated_data; EXTRA=(--refine_check 4); fi
  python "$HERE/step4c_darcy_solver.py" generate --data_path "$RPET_CODE/darcy/data/darcy_clean.npz" --out_dir "$OUT" "${EXTRA[@]}" 2>&1 | tee "$B/_launch/${MODE}_$(date +%Y%m%d_%H%M%S).log"
  exit "${PIPESTATUS[0]}"
fi
# OPTIONAL, needs approval: missing forcing with a nonzero weighted mean. OFFSET has no default.
#   OFFSET=<value> bash run_step4c_c.sh optional-data | optional-verify | optional-all | optional-collect
if [[ $MODE == optional-* ]]; then
  [ -n "${OFFSET:-}" ] || { echo "OFFSET is not set (the value must be approved first)"; exit 2; }
  RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}; VENV=${VENV:-$RPET_CODE/../.venv-gpu}
  [ -f "$VENV/bin/activate" ] || { echo "MISSING environment $VENV"; exit 1; }
  source "$VENV/bin/activate"
  export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
  B=$HERE/../../runs_new/pe_plan/step_4C_C_nonorthogonal
  DATA=$RPET_CODE/darcy/data/darcy_clean.npz
  PRE=$RPET_CODE/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt
  ARGS=(--dir "$B" --data_path "$DATA" --data_dir "$B/generated_data" --pretrained "$PRE" --device cuda)
  mkdir -p "$B"
  case $MODE in
    optional-data) python "$HERE/step4c_darcy_solver.py" generate --data_path "$DATA" --out_dir "$B/generated_data" --offset "$OFFSET" --refine_check 4 ;;
    optional-verify) python "$HERE/step4c_verify.py" --exp C --data_path "$DATA" --data_dir "$B/generated_data" --pretrained "$PRE" --out_dir "$B/verify" ;;
    optional-all) python "$HERE/$PY_EXP" baseline "${ARGS[@]}" && python "$HERE/$PY_EXP" run "${ARGS[@]}" ;;
    optional-collect) python "$HERE/collect_step4c_c.py" --dir "$B" ;;
    *) echo "unknown mode $MODE"; exit 2 ;;
  esac
  exit
fi
source "$HERE/run_step4c_common.sh"

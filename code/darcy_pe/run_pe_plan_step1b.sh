#!/usr/bin/env bash
# PE-RPET plan, Step 1B: physics-weight sweep. Plain PET restarted from the SAME original pretrained
# checkpoint as Step 1A, f trainable from 0.936, seed 0, w_pde = 0.00001, 0.0001, 0.001, 0.01, one
# after the other on one GPU, all other settings identical to Step 1A / the goodstart reference.
# Step 1A (w_pde 0, f frozen) is the zero-weight reference and is NOT rerun.
#   runs_new/pe_plan/step_1B/pet/wpde_<weight>/seed_0/   (one folder per run)
#   runs_new/pe_plan/step_1B/_launch/                    (preflight text, logs, commands)
#
#   bash run_pe_plan_step1b.sh preflight     # read-only checks
#   bash run_pe_plan_step1b.sh run           # preflight, then the four runs in order (inside tmux)
#   bash run_pe_plan_step1b.sh status        # state of each run
#   RESTART=1 bash run_pe_plan_step1b.sh run # a partial/failed run is MOVED aside (kept), then re-run
# Finished runs (result.json) are skipped, so re-running the same command resumes safely.
# Stops at the first failed run. Variables: GPU (default 0), RPET_CODE, VENV, PYTHON.
set -uo pipefail
MODE=${1:-}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}
DATA_PATH=${DATA_PATH:-$RPET_CODE/darcy/data/darcy_clean.npz}
CKPT=${CKPT:-$RPET_CODE/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt}
REF=${REF:-$ROOT/runs_new/darcy_pe/goodstart/pet_f0.936_s0/run.json}
STEP1A_RUN=$ROOT/runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0
GPU=${GPU:-0}
STEP_DIR=$ROOT/runs_new/pe_plan/step_1B
LAUNCH=$STEP_DIR/_launch
WEIGHTS=(0.00001 0.0001 0.001 0.01)
mkdir -p "$LAUNCH"

VENV=${VENV:-$RPET_CODE/../.venv-gpu}
if [[ -f "$VENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi
PY=${PYTHON:-python}
STAMP=$(date +%Y%m%d-%H%M%S)

preflight() {
  [[ -f "$STEP1A_RUN/result.json" ]] || { echo "FAIL  Step 1A result missing: $STEP1A_RUN/result.json (git pull?)"; return 1; }
  "$PY" "$HERE/pe_plan_preflight.py" --repo "$ROOT" --data_path "$DATA_PATH" --ckpt "$CKPT" \
        --reference_run_json "$REF" --out_dir "$STEP_DIR" --gpu "$GPU" \
        --step1a_run_json "$STEP1A_RUN/run.json" \
        --files darcy_pe_v2.py pe_plan_common.py pe_plan_preflight.py run_pe_plan_step1b.sh collect_pe_plan.py darcy_pe.py \
        2>&1 | tee "$LAUNCH/preflight_$STAMP.txt"
  return "${PIPESTATUS[0]}"
}

run_dir() { echo "$STEP_DIR/pet/wpde_$1/seed_0"; }

case "$MODE" in
  preflight) preflight; exit $? ;;
  status)
    for W in "${WEIGHTS[@]}"; do
      D=$(run_dir "$W")
      if [[ -f "$D/status.json" ]]; then echo "w_pde $W: $(tr -d '\n ' < "$D/status.json" | cut -c1-120)"; else echo "w_pde $W: not started"; fi
    done
    ls -t "$LAUNCH"/run_*.log 2>/dev/null | head -1 | xargs -r tail -n 4
    exit 0 ;;
  run) ;;
  *) echo "usage: bash run_pe_plan_step1b.sh preflight|run|status"; exit 2 ;;
esac

# no run may be half-done unless RESTART=1 is given: check all four before starting any
for W in "${WEIGHTS[@]}"; do
  D=$(run_dir "$W")
  if [[ ! -f "$D/result.json" && -d "$D" && -n "$(ls -A "$D" 2>/dev/null)" && "${RESTART:-0}" != 1 ]]; then
    echo "A partial or failed run exists: $D (no result.json). Nothing was changed."
    echo "To keep it aside and continue:  RESTART=1 bash run_pe_plan_step1b.sh run"
    exit 3
  fi
done
preflight || { echo "PREFLIGHT FAILED: not starting"; exit 4; }

for W in "${WEIGHTS[@]}"; do
  D=$(run_dir "$W")
  if [[ -f "$D/result.json" ]]; then echo "skip w_pde $W (already complete: $D/result.json)"; continue; fi
  if [[ -d "$D" && -n "$(ls -A "$D" 2>/dev/null)" ]]; then
    mv "$D" "$D.partial_$STAMP" && echo "moved partial run to $D.partial_$STAMP (kept)"
  fi
  CMD=("$PY" "$HERE/darcy_pe_v2.py" --method pet --data_path "$DATA_PATH" --init_checkpoint "$CKPT"
       --f_init 0.936 --seed 0 --epochs 60 --device cuda --gpu "$GPU" --num_workers 4 --eval_test
       --output_dir "$D" --w_pde "$W" --plan_step 1B --config_name "wpde_$W"
       --reference_run_json "$REF")
  { echo "# $(date '+%F %T') host $(hostname)"; printf '%q ' "${CMD[@]}"; echo; } >> "$LAUNCH/commands.txt"
  LOG="$LAUNCH/run_${W}_$STAMP.log"
  echo "$(date '+%F %T') start w_pde $W -> $D   log: $LOG"
  "${CMD[@]}" 2>&1 | tee "$LOG"
  RC=${PIPESTATUS[0]}
  if [[ $RC -ne 0 ]]; then echo "$(date '+%F %T') FAILED w_pde $W rc=$RC (stopping; see $LOG and $D/status.json)"; exit $RC; fi
  echo "$(date '+%F %T') done w_pde $W"
done
echo "$(date '+%F %T') Step 1B: all four runs complete"

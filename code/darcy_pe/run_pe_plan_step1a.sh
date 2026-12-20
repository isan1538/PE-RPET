#!/usr/bin/env bash
# PE-RPET plan, Step 1A: restart control (plain PET, --w_pde 0, f frozen at 0.936, seed 0).
# One run, one GPU, no overwriting, stops on error. Output:
#   runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/     (run itself)
#   runs_new/pe_plan/step_1A/_launch/                              (preflight text, run log, commands)
#
#   bash run_pe_plan_step1a.sh preflight        # read-only checks, prints everything it found
#   bash run_pe_plan_step1a.sh run              # preflight again, then the run (use inside tmux)
#   bash run_pe_plan_step1a.sh status           # state of the run (status.json, last log lines)
#   RESTART=1 bash run_pe_plan_step1a.sh run    # a partial / failed run exists: MOVE it aside, then run
#                                               # (moved to seed_0.partial_<time>; nothing is deleted)
# Variables: GPU (default 0), RPET_CODE (default ~/RPET/RPET/code), VENV, PYTHON.
set -uo pipefail
MODE=${1:-}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}
DATA_PATH=${DATA_PATH:-$RPET_CODE/darcy/data/darcy_clean.npz}
CKPT=${CKPT:-$RPET_CODE/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt}
REF=${REF:-$ROOT/runs_new/darcy_pe/goodstart/pet_f0.936_s0/run.json}
GPU=${GPU:-0}
STEP_DIR=$ROOT/runs_new/pe_plan/step_1A
OUT=$STEP_DIR/pet/restart_control_wpde0/seed_0
LAUNCH=$STEP_DIR/_launch
mkdir -p "$LAUNCH"

VENV=${VENV:-$RPET_CODE/../.venv-gpu}
if [[ -f "$VENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi
PY=${PYTHON:-python}
STAMP=$(date +%Y%m%d-%H%M%S)

preflight() {
  "$PY" "$HERE/pe_plan_preflight.py" --repo "$ROOT" --data_path "$DATA_PATH" --ckpt "$CKPT" \
        --reference_run_json "$REF" --out_dir "$OUT" --gpu "$GPU" 2>&1 | tee "$LAUNCH/preflight_$STAMP.txt"
  return "${PIPESTATUS[0]}"
}

case "$MODE" in
  preflight)
    preflight; exit $? ;;
  status)
    [[ -f "$OUT/status.json" ]] && cat "$OUT/status.json" || echo "no run yet: $OUT"
    ls -t "$LAUNCH"/run_*.log 2>/dev/null | head -1 | xargs -r tail -n 5
    exit 0 ;;
  run) ;;
  *) echo "usage: bash run_pe_plan_step1a.sh preflight|run|status"; exit 2 ;;
esac

if [[ -f "$OUT/result.json" ]]; then
  echo "Step 1A already complete: $OUT/result.json (nothing to do; never overwritten)"; exit 0
fi
if [[ -d "$OUT" && -n "$(ls -A "$OUT" 2>/dev/null)" ]]; then
  if [[ "${RESTART:-0}" == 1 ]]; then
    MOVED="$OUT.partial_$STAMP"
    mv "$OUT" "$MOVED" && echo "moved the partial run to $MOVED (kept)"
  else
    echo "A partial or failed run exists in $OUT (no result.json)."
    echo "Nothing was changed. To keep it aside and run again:  RESTART=1 bash run_pe_plan_step1a.sh run"
    exit 3
  fi
fi

preflight || { echo "PREFLIGHT FAILED: not starting"; exit 4; }
CMD=("$PY" "$HERE/darcy_pe_v2.py" --method pet --data_path "$DATA_PATH" --init_checkpoint "$CKPT"
     --f_init 0.936 --seed 0 --epochs 60 --device cuda --gpu "$GPU" --num_workers 4 --eval_test
     --output_dir "$OUT" --w_pde 0 --freeze_f --plan_step 1A --config_name restart_control_wpde0
     --reference_run_json "$REF")
{ echo "# $(date '+%F %T') host $(hostname)"; printf '%q ' "${CMD[@]}"; echo; } >> "$LAUNCH/commands.txt"
LOG="$LAUNCH/run_$STAMP.log"
echo "$(date '+%F %T') start step 1A -> $OUT   log: $LOG"
"${CMD[@]}" 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
if [[ $RC -ne 0 ]]; then echo "$(date '+%F %T') FAILED rc=$RC (see $LOG and $OUT/status.json)"; exit $RC; fi
echo "$(date '+%F %T') done step 1A"

#!/usr/bin/env bash
# PE-RPET plan, Step 3: zero-mean (centered) equation correction.
# Same protocol as the completed Step 2 FULL R-PET runs (both corrections): --exclude_jump_cells, w_pde 0.01,
# w_delta_reg 1e-4, f trainable, seed 0, 60 epochs, the PET data-stage checkpoint (same sha256 as Steps 1A/1B/2).
# The ONLY change is --zero_mean_equation_correction: delta_c = delta - sum(w delta)/sum(w) per sample, with the
# physics-loss weights, in the residual and in the penalty.
# Order (2 runs, one after the other, one GPU):  f_init 0.936, then f_init 2.0.
#   runs_new/pe_plan/step_3/rpet/rpetAEzm_f<start>/seed_0/     (one folder per run)
#   runs_new/pe_plan/step_3/_launch/                          (preflight text, logs, commands)
# Controls (NOT re-run): the completed Step 2 runs runs_new/pe_plan/step_2/rpet/rpetAE_f<start>/seed_0/ ;
# each Step 3 run checks its arguments, checkpoint, data, sensors, backbone, correction initialisation and initial
# predictions against that control's run.json and stops if they differ.
#
#   bash run_pe_plan_step3.sh preflight     # read-only checks
#   bash run_pe_plan_step3.sh run           # preflight, then the two runs (inside tmux)
#   bash run_pe_plan_step3.sh status        # state of each run
#   RESTART=1 bash run_pe_plan_step3.sh run # a partial/failed run is MOVED aside (kept), then re-run
# Finished runs (result.json) are skipped, so re-running the same command resumes safely.
# Stops at the first failed run. Variables: GPU (default 0), RPET_CODE, VENV, PYTHON, RESTART.
set -uo pipefail
MODE=${1:-}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}
DATA_PATH=${DATA_PATH:-$RPET_CODE/darcy/data/darcy_clean.npz}
CKPT=${CKPT:-$RPET_CODE/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt}
NOJUMP=$ROOT/runs_new/darcy_pe/nojump
STEP1A_RUN=$ROOT/runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0
STEP2=$ROOT/runs_new/pe_plan/step_2/rpet
GPU=${GPU:-0}
STEP_DIR=$ROOT/runs_new/pe_plan/step_3
LAUNCH=$STEP_DIR/_launch
STARTS=(0.936 2.0)
mkdir -p "$LAUNCH"

VENV=${VENV:-$RPET_CODE/../.venv-gpu}
if [[ -f "$VENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi
PY=${PYTHON:-python}
STAMP=$(date +%Y%m%d-%H%M%S)

controls_ok() {
  local ok=0
  for S in "${STARTS[@]}"; do
    C=$STEP2/rpetAE_f${S}/seed_0
    if [[ -f "$C/result.json" && -f "$C/run.json" ]]; then echo "OK    Step 2 control present: $C"; else echo "FAIL  Step 2 control missing or incomplete: $C (git pull?)"; ok=1; fi
  done
  return $ok
}

preflight() {
  [[ -f "$STEP1A_RUN/result.json" ]] || { echo "FAIL  Step 1A result missing: $STEP1A_RUN/result.json (git pull?)"; return 1; }
  controls_ok || return 1
  "$PY" "$HERE/pe_plan_preflight.py" --repo "$ROOT" --data_path "$DATA_PATH" --ckpt "$CKPT" \
        --reference_run_json "$NOJUMP/pet_f0.936_s0/run.json" --out_dir "$STEP_DIR" --gpu "$GPU" \
        --step1a_run_json "$STEP1A_RUN/run.json" \
        --extra_reference_run_json "$NOJUMP/pet_f2.0_s0/run.json" "$NOJUMP/rpet_f0.936_s0/run.json" "$NOJUMP/rpet_f2.0_s0/run.json" \
        --import_modules darcy_pe_v4 pe_plan_step3 pe_plan_step2 pe_plan_common \
        --files darcy_pe_v4.py pe_plan_step3.py darcy_pe_v3.py pe_plan_step2.py pe_plan_common.py pe_plan_preflight.py \
                run_pe_plan_step3.sh collect_pe_plan_step3.py darcy_pe_v2.py darcy_pe.py \
        2>&1 | tee "$LAUNCH/preflight_$STAMP.txt"
  return "${PIPESTATUS[0]}"
}

run_dir() { echo "$STEP_DIR/rpet/rpetAEzm_f$1/seed_0"; }

case "$MODE" in
  preflight) preflight; exit $? ;;
  status)
    for S in "${STARTS[@]}"; do
      D=$(run_dir "$S")
      if [[ -f "$D/status.json" ]]; then echo "rpetAEzm f_init $S: $(tr -d '\n ' < "$D/status.json" | cut -c1-120)"; else echo "rpetAEzm f_init $S: not started"; fi
    done
    ls -t "$LAUNCH"/run_*.log 2>/dev/null | head -1 | xargs -r tail -n 4
    exit 0 ;;
  run) ;;
  *) echo "usage: bash run_pe_plan_step3.sh preflight|run|status"; exit 2 ;;
esac

# no run may be half-done unless RESTART=1 is given: check all runs before starting any
for S in "${STARTS[@]}"; do
  D=$(run_dir "$S")
  if [[ ! -f "$D/result.json" && -d "$D" && -n "$(ls -A "$D" 2>/dev/null)" && "${RESTART:-0}" != 1 ]]; then
    echo "A partial or failed run exists: $D (no result.json). Nothing was changed."
    echo "To keep it aside and continue:  RESTART=1 bash run_pe_plan_step3.sh run"
    exit 3
  fi
done
preflight || { echo "PREFLIGHT FAILED: not starting"; exit 4; }

for S in "${STARTS[@]}"; do
  D=$(run_dir "$S")
  if [[ -f "$D/result.json" ]]; then echo "skip rpetAEzm f_init $S (already complete: $D/result.json)"; continue; fi
  if [[ -d "$D" && -n "$(ls -A "$D" 2>/dev/null)" ]]; then
    mv "$D" "$D.partial_$STAMP" && echo "moved partial run to $D.partial_$STAMP (kept)"
  fi
  REF=$NOJUMP/rpet_f${S}_s0/run.json
  CTRL=$STEP2/rpetAE_f${S}/seed_0/run.json
  CMD=("$PY" "$HERE/darcy_pe_v4.py" --method rpet --zero_mean_equation_correction --data_path "$DATA_PATH" --init_checkpoint "$CKPT"
       --f_init "$S" --seed 0 --epochs 60 --device cuda --gpu "$GPU" --num_workers 4 --eval_test
       --w_pde 0.01 --exclude_jump_cells --output_dir "$D" --plan_step 3 --config_name "rpetAEzm_f${S}"
       --reference_run_json "$REF" --step1a_run_json "$STEP1A_RUN/run.json" --control_run_json "$CTRL")
  { echo "# $(date '+%F %T') host $(hostname)"; printf '%q ' "${CMD[@]}"; echo; } >> "$LAUNCH/commands.txt"
  LOG="$LAUNCH/run_rpetAEzm_f${S}_$STAMP.log"
  echo "$(date '+%F %T') start rpetAEzm f_init $S -> $D   log: $LOG"
  "${CMD[@]}" 2>&1 | tee "$LOG"
  RC=${PIPESTATUS[0]}
  if [[ $RC -ne 0 ]]; then echo "$(date '+%F %T') FAILED rpetAEzm f_init $S rc=$RC (stopping; see $LOG and $D/status.json)"; exit $RC; fi
  echo "$(date '+%F %T') done rpetAEzm f_init $S"
done
echo "$(date '+%F %T') Step 3: all runs complete"

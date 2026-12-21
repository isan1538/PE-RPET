#!/usr/bin/env bash
# PE-RPET plan, Step 2: separate the two R-PET corrections.
# Saved nojump protocol: --exclude_jump_cells, w_pde 0.01, f trainable, seed 0, 60 epochs, f_init 0.936 and 2.0.
# ONE pretrained backbone (the PET data-stage checkpoint, same sha256 as Steps 1A/1B) for all four variants:
#   rpetA    R-PET attention correction only   (--method rpet --no_equation_correction)   <- runs first
#   pet      PET, neither correction
#   rpetE    R-PET equation correction only    (--method rpet --no_attention_correction)
#   rpetAE   full R-PET, both corrections
# Order: all four variants for f_init 0.936, then all four for f_init 2.0 (8 runs, one after the other, one GPU).
#   runs_new/pe_plan/step_2/<method>/<variant>_f<start>/seed_0/     (one folder per run)
#   runs_new/pe_plan/step_2/_launch/                                (preflight text, logs, commands)
#
#   bash run_pe_plan_step2.sh preflight     # read-only checks (prints INFO on the rpet_data checkpoint)
#   bash run_pe_plan_step2.sh run           # preflight, then the runs in order (inside tmux)
#   bash run_pe_plan_step2.sh status        # state of each run
#   RESTART=1 bash run_pe_plan_step2.sh run # a partial/failed run is MOVED aside (kept), then re-run
#   ONLY=rpetA bash run_pe_plan_step2.sh run   # optional: only variants whose name matches (rpetA|pet|rpetE|rpetAE)
# Finished runs (result.json) are skipped, so re-running the same command resumes safely.
# Stops at the first failed run. Variables: GPU (default 0), RPET_CODE, VENV, PYTHON, ONLY, RESTART.
set -uo pipefail
MODE=${1:-}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}
DATA_PATH=${DATA_PATH:-$RPET_CODE/darcy/data/darcy_clean.npz}
CKPT=${CKPT:-$RPET_CODE/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt}
RPET_CKPT=${RPET_CKPT:-$RPET_CODE/runs_remote/full/darcy/nobs_1000/rpet_data/rpet/seed_0/best.pt}
NOJUMP=$ROOT/runs_new/darcy_pe/nojump
STEP1A_RUN=$ROOT/runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0
GPU=${GPU:-0}
STEP_DIR=$ROOT/runs_new/pe_plan/step_2
LAUNCH=$STEP_DIR/_launch
STARTS=(0.936 2.0)
VARIANTS=("rpet:rpetA:--no_equation_correction" "pet:pet:" "rpet:rpetE:--no_attention_correction" "rpet:rpetAE:")
ONLY=${ONLY:-}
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
        --reference_run_json "$NOJUMP/pet_f0.936_s0/run.json" --out_dir "$STEP_DIR" --gpu "$GPU" \
        --step1a_run_json "$STEP1A_RUN/run.json" --rpet_ckpt "$RPET_CKPT" \
        --extra_reference_run_json "$NOJUMP/pet_f2.0_s0/run.json" "$NOJUMP/rpet_f0.936_s0/run.json" "$NOJUMP/rpet_f2.0_s0/run.json" \
        --import_modules darcy_pe_v3 pe_plan_step2 pe_plan_common \
        --files darcy_pe_v3.py pe_plan_step2.py pe_plan_common.py pe_plan_preflight.py run_pe_plan_step2.sh \
                collect_pe_plan_step2.py darcy_pe_v2.py darcy_pe.py \
        2>&1 | tee "$LAUNCH/preflight_$STAMP.txt"
  return "${PIPESTATUS[0]}"
}

run_dir() { echo "$STEP_DIR/$1/$2_f$3/seed_0"; }          # method variant start
selected() { [[ -z "$ONLY" || "$1" == "$ONLY" ]]; }

case "$MODE" in
  preflight) preflight; exit $? ;;
  status)
    for S in "${STARTS[@]}"; do
      for V in "${VARIANTS[@]}"; do
        IFS=: read -r M NAME FLAG <<< "$V"
        D=$(run_dir "$M" "$NAME" "$S")
        if [[ -f "$D/status.json" ]]; then echo "$NAME f_init $S: $(tr -d '\n ' < "$D/status.json" | cut -c1-120)"; else echo "$NAME f_init $S: not started"; fi
      done
    done
    ls -t "$LAUNCH"/run_*.log 2>/dev/null | head -1 | xargs -r tail -n 4
    exit 0 ;;
  run) ;;
  *) echo "usage: bash run_pe_plan_step2.sh preflight|run|status"; exit 2 ;;
esac

# no run may be half-done unless RESTART=1 is given: check all selected runs before starting any
for S in "${STARTS[@]}"; do
  for V in "${VARIANTS[@]}"; do
    IFS=: read -r M NAME FLAG <<< "$V"
    selected "$NAME" || continue
    D=$(run_dir "$M" "$NAME" "$S")
    if [[ ! -f "$D/result.json" && -d "$D" && -n "$(ls -A "$D" 2>/dev/null)" && "${RESTART:-0}" != 1 ]]; then
      echo "A partial or failed run exists: $D (no result.json). Nothing was changed."
      echo "To keep it aside and continue:  RESTART=1 bash run_pe_plan_step2.sh run"
      exit 3
    fi
  done
done
preflight || { echo "PREFLIGHT FAILED: not starting"; exit 4; }

for S in "${STARTS[@]}"; do
  for V in "${VARIANTS[@]}"; do
    IFS=: read -r M NAME FLAG <<< "$V"
    selected "$NAME" || continue
    D=$(run_dir "$M" "$NAME" "$S")
    if [[ -f "$D/result.json" ]]; then echo "skip $NAME f_init $S (already complete: $D/result.json)"; continue; fi
    if [[ -d "$D" && -n "$(ls -A "$D" 2>/dev/null)" ]]; then
      mv "$D" "$D.partial_$STAMP" && echo "moved partial run to $D.partial_$STAMP (kept)"
    fi
    EXTRA=(); [[ -n "$FLAG" ]] && EXTRA=("$FLAG")
    REF=$NOJUMP/${M}_f${S}_s0/run.json
    CMD=("$PY" "$HERE/darcy_pe_v3.py" --method "$M" ${EXTRA[@]+"${EXTRA[@]}"} --data_path "$DATA_PATH" --init_checkpoint "$CKPT"
         --f_init "$S" --seed 0 --epochs 60 --device cuda --gpu "$GPU" --num_workers 4 --eval_test
         --w_pde 0.01 --exclude_jump_cells --output_dir "$D" --plan_step 2 --config_name "${NAME}_f${S}"
         --reference_run_json "$REF" --step1a_run_json "$STEP1A_RUN/run.json")
    { echo "# $(date '+%F %T') host $(hostname)"; printf '%q ' "${CMD[@]}"; echo; } >> "$LAUNCH/commands.txt"
    LOG="$LAUNCH/run_${NAME}_f${S}_$STAMP.log"
    echo "$(date '+%F %T') start $NAME f_init $S -> $D   log: $LOG"
    "${CMD[@]}" 2>&1 | tee "$LOG"
    RC=${PIPESTATUS[0]}
    if [[ $RC -ne 0 ]]; then echo "$(date '+%F %T') FAILED $NAME f_init $S rc=$RC (stopping; see $LOG and $D/status.json)"; exit $RC; fi
    echo "$(date '+%F %T') done $NAME f_init $S"
  done
done
echo "$(date '+%F %T') Step 2: all selected runs complete"

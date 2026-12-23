#!/usr/bin/env bash
# Step 4B-2: 12 matched runs (configurations A-F, f_init 0.936 and 2.0, seed 0), one after the other on one GPU.
#   bash run_pe_plan_step4b2.sh preflight   read-only checks
#   bash run_pe_plan_step4b2.sh verify      operator + D10 checks and calibration repeat (no training)
#   bash run_pe_plan_step4b2.sh first       only A (PET strong), f_init 0.936
#   bash run_pe_plan_step4b2.sh all         all 12; verified complete runs are skipped
#   bash run_pe_plan_step4b2.sh status
# An interrupted run continues from its last finished epoch when 'first' or 'all' is started again.
# RESTART=1: a run folder that cannot be continued is MOVED aside (kept), then started afresh.
# Stops at the first failure. Env: GPU (default 0), RPET_CODE, VENV.
set -uo pipefail
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)/runs_new/pe_plan
RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}
DATA=$RPET_CODE/darcy/data/darcy_clean.npz
PRE=$RPET_CODE/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt
STEP=$ROOT/step_4B2
LAUNCH=$STEP/_launch
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
STAMP=$(date +%Y%m%d_%H%M%S)

status() {
  [ -f "$STEP/verify/status.json" ] && echo "verify: $(grep -o '"state": "[a-z]*"' "$STEP/verify/status.json")" || echo "verify: not run"
  local d
  for cfg in "${ORDER[@]}"; do
    set -- $cfg
    d=$(run_dir "$1" "$2")
    if [ -f "$d/status.json" ]; then echo "$1 f_init $2: $(tr -d '\n' < "$d/status.json" | cut -c1-150)"; else echo "$1 f_init $2: not started"; fi
  done
}
run_dir() {
  case $1 in A) n=pet/A_pet_strong ;; B) n=pet/B_pet_projected ;; C) n=pet/C_pet_weak ;;
             D) n=rpet/D_rpet_strong ;; E) n=rpet/E_rpet_projected ;; F) n=rpet/F_rpet_weak ;; esac
  echo "$STEP/${n}_f$2/seed_0"
}
ORDER=("A 0.936" "A 2.0" "B 0.936" "B 2.0" "C 0.936" "C 2.0" "D 0.936" "D 2.0" "E 0.936" "E 2.0" "F 0.936" "F 2.0")

if [ "$MODE" = status ]; then
  status; ls -t "$LAUNCH"/run_*.log 2>/dev/null | head -1 | xargs -r tail -n 3; exit 0
fi
case "$MODE" in preflight|verify|first|all) ;; *) echo "usage: $0 preflight|verify|first|all|status"; exit 2 ;; esac

# Same environment as the Step 2/3 training and the Step 4B-1 calibration; never fall back to another Python.
VENV=${VENV:-$RPET_CODE/../.venv-gpu}
[ -f "$VENV/bin/activate" ] || { echo "MISSING environment $VENV (set VENV=...)"; exit 1; }
source "$VENV/bin/activate"
mkdir -p "$LAUNCH"

preflight() {
  local bad=0 f
  for f in "$DATA" "$PRE" "$ROOT/step_2/pet/pet_f0.936/seed_0/run.json" "$ROOT/step_3/rpet/rpetAEzm_f0.936/seed_0/run.json" \
           "$ROOT/step_4B1/calibration/calibration_per_batch.csv" "$ROOT/step_4B1/calibration/calibration_config.json"; do
    [ -f "$f" ] && echo "ok      $f" || { echo "MISSING $f"; bad=1; }
  done
  echo "60b9551f1b8d07d49f431329a266cdeb9c8077b160b48652c95e4adc346fc5f6  $DATA" | sha256sum -c - || bad=1
  echo "e1ff15d83fb4387d66ff34d04bc50b1101ea2f199f893b0979679b1a884518ae  $PRE" | sha256sum -c - || bad=1
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); assert torch.cuda.is_available() and torch.__version__ == '2.6.0+cu124'" || bad=1
  (cd "$HERE" && python -c "import step4b2_train") && echo "ok      imports" || bad=1
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv || bad=1
  df -h "$ROOT" | tail -1
  echo "git: $(git -C "$HERE" log --oneline -1)"
  [ $bad -eq 0 ] && echo "PREFLIGHT PASSED" || { echo "PREFLIGHT FAILED"; return 1; }
}

verified() {  # passed, and run with the code that is checked out now
  (cd "$HERE" && python -c "
import json,sys,step4b2_verify as v
s=json.load(open(sys.argv[1]))
sys.exit(0 if s['state']=='passed' and not s['tiny'] and s['script_sha256']==v.code_hashes() else 1)" "$STEP/verify/status.json" 2>/dev/null)
}
verify() {
  mkdir -p "$STEP/verify"
  python "$HERE/step4b2_verify.py" --data_path "$DATA" --pretrained "$PRE" --out_dir "$STEP/verify" --device cuda 2>&1 | tee "$LAUNCH/verify_$STAMP.log"
  return "${PIPESTATUS[0]}"
}

one() {  # one <config> <f_init>
  local d log rc
  d=$(run_dir "$1" "$2")
  if [ -d "$d" ] && [ -n "$(ls -A "$d")" ] && [ ! -f "$d/result.json" ] && [ ! -f "$d/resume.pt" ]; then
    if [ "${RESTART:-0}" = 1 ]; then mv "$d" "$d.moved_$STAMP" && echo "moved $d aside (kept)"
    else echo "$d is incomplete without a resume state. Nothing changed. Use RESTART=1."; exit 3; fi
  fi
  log=$LAUNCH/run_$1_f$2_$STAMP.log
  CMD=(python "$HERE/step4b2_train.py" --config "$1" --f_init "$2" --data_path "$DATA" --pretrained "$PRE" --output_dir "$d" --verify_status "$STEP/verify/status.json" --device cuda)
  { echo "# $(date '+%F %T') host $(hostname) GPU=${GPU:-0}"; printf '%q ' "${CMD[@]}"; echo; } >> "$LAUNCH/commands.txt"
  echo "$(date '+%F %T') start $1 f_init $2 -> $d   log: $log"
  "${CMD[@]}" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "$(date '+%F %T') FAILED $1 f_init $2 (rc=$rc). Stopping; see $log and $d/status.json"; exit "$rc"; fi
}

preflight || exit 4
[ "$MODE" = preflight ] && exit 0
if [ "$MODE" = verify ] || ! verified; then verify || { echo "VERIFICATION FAILED: not training"; exit 5; }; fi
[ "$MODE" = verify ] && exit 0
if [ "$MODE" = first ]; then one A 0.936; echo "First run finished."; exit 0; fi
for cfg in "${ORDER[@]}"; do set -- $cfg; one "$1" "$2"; done
echo "$(date '+%F %T') Step 4B-2: all 12 runs complete"

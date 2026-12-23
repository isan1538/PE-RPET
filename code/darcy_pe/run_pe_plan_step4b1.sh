#!/usr/bin/env bash
# Step 4B-1: verification and gradient calibration only (no training).
# Usage: bash run_pe_plan_step4b1.sh preflight|verify|run|status     Env: GPU=0, RESTART=1, RPET_CODE, VENV, PYTHON
set -euo pipefail
MODE=${1:-}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)/runs_new/pe_plan
RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}
# Same environment as the Step 2 and Step 3 training runs (torch 2.6.0); never fall back to another Python silently.
VENV=${VENV:-$RPET_CODE/../.venv-gpu}
[ -f "$VENV/bin/activate" ] || { echo "MISSING environment $VENV (set VENV=...)"; exit 1; }
source "$VENV/bin/activate"
PYTHON=${PYTHON:-python3}
DATA=$RPET_CODE/darcy/data/darcy_clean.npz
PRE=$RPET_CODE/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt
STEP=$ROOT/step_4B1
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}

preflight() {
  local bad=0
  for f in "$DATA" "$PRE" "$ROOT/step_2/pet/pet_f0.936/seed_0/run.json" "$ROOT/step_3/rpet/rpetAEzm_f0.936/seed_0/run.json" \
           "$ROOT/step_4A/diagnostic/per_field.csv"; do
    [ -f "$f" ] && echo "ok      $f" || { echo "MISSING $f"; bad=1; }
  done
  sha256sum "$DATA" "$PRE" | cut -c1-16
  "$PYTHON" -c "import torch,numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); assert torch.cuda.is_available()" || bad=1
  (cd "$HERE" && "$PYTHON" -c "import step4b1_calibrate") && echo "ok      imports" || bad=1
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv || bad=1
  echo "git: $(git -C "$HERE" log --oneline -1)"
  [ $bad -eq 0 ] && echo "PREFLIGHT PASSED" || { echo "PREFLIGHT FAILED"; return 1; }
}

launch() {  # launch <output name> <extra args...>
  local out=$STEP/$1; shift
  if [ -e "$out" ] && [ -n "$(ls -A "$out")" ]; then
    if [ "${RESTART:-0}" = "1" ]; then
      mv "$out" "${out}.moved_$(date +%Y%m%d_%H%M%S)"
    else
      echo "$out already exists. Nothing overwritten. Use RESTART=1 to move it aside and run again."; exit 1
    fi
  fi
  mkdir -p "$STEP/_launch"
  local log=$STEP/_launch/$(basename "$out")_$(date +%Y%m%d_%H%M%S).log
  "$PYTHON" "$HERE/step4b1_calibrate.py" --data_path "$DATA" --pretrained "$PRE" --out_dir "$out" --device cuda "$@" 2>&1 | tee "$log"
}

case "$MODE" in
  preflight) preflight ;;
  verify) preflight; launch verify --verify_only ;;
  run) preflight; launch calibration --n_batches 16 --num_workers 4 ;;
  status)
    for n in verify calibration; do
      [ -f "$STEP/$n/status.json" ] && echo "$n: $(cat "$STEP/$n/status.json")" || echo "$n: not started"
    done ;;
  *) echo "usage: $0 preflight|verify|run|status"; exit 2 ;;
esac

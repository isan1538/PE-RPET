#!/usr/bin/env bash
# Step 4A: frozen-model weak-form diagnostic (inference only, no training).
# Usage: bash run_pe_plan_step4a.sh preflight|verify|run|status     Env: GPU=0, RESTART=1, BATCH=4, RPET_CODE, VENV, PYTHON
set -euo pipefail
MODE=${1:-}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)/runs_new/pe_plan
RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}
VENV=${VENV:-$HOME/RPET/RPET/.venv}
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
PYTHON=${PYTHON:-python3}
DATA=$RPET_CODE/darcy/data/darcy_clean.npz
PRE=$RPET_CODE/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt
STEP=$ROOT/step_4A
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
RUNS="step_1A/pet/restart_control_wpde0 step_1B/pet/wpde_0.00001 step_1B/pet/wpde_0.0001 step_1B/pet/wpde_0.001
step_1B/pet/wpde_0.01 step_2/pet/pet_f0.936 step_2/pet/pet_f2.0 step_2/rpet/rpetAE_f0.936 step_2/rpet/rpetAE_f2.0
step_3/rpet/rpetAEzm_f0.936 step_3/rpet/rpetAEzm_f2.0"

preflight() {
  local bad=0
  for f in "$DATA" "$PRE" "${PRE%best.pt}result.json"; do [ -f "$f" ] && echo "ok      $f" || { echo "MISSING $f"; bad=1; }; done
  for d in $RUNS; do
    for f in final.pt run.json result.json; do
      [ -f "$ROOT/$d/seed_0/$f" ] && echo "ok      $d/seed_0/$f" || { echo "MISSING $d/seed_0/$f"; bad=1; }
    done
  done
  "$PYTHON" -c "import torch,numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || bad=1
  (cd "$HERE" && "$PYTHON" -c "import step4a_diagnostic") && echo "ok      imports" || bad=1
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv || bad=1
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
  "$PYTHON" "$HERE/step4a_diagnostic.py" --data_path "$DATA" --out_dir "$out" --device cuda --batch "${BATCH:-4}" "$@" 2>&1 | tee "$log"
}

case "$MODE" in
  preflight) preflight ;;
  verify) launch verify --verify_only ;;
  run) preflight; launch diagnostic --pretrained "$PRE" ;;
  status)
    for n in verify diagnostic; do
      [ -f "$STEP/$n/status.json" ] && echo "$n: $(cat "$STEP/$n/status.json")" || echo "$n: not started"
    done ;;
  *) echo "usage: $0 preflight|verify|run|status"; exit 2 ;;
esac

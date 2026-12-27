# Shared by run_step4d_{1..6}.sh (sourced; do not run). Needs: STAGE, MODE, HERE.
set -uo pipefail
ROOT=$(cd "$HERE/../.." && pwd)/runs_new/pe_plan
RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}
DATA=$RPET_CODE/darcy/data/darcy_clean.npz
PRE=$RPET_CODE/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt
BASE=$ROOT/step_4D_$STAGE
GEN_C=$ROOT/step_4C_C/generated_data
GEN_6=$ROOT/step_4D_6/generated_data
LAUNCH=$BASE/_launch
GPU=${GPU:-0}
PART=${PART:-0/1}
[[ $GPU =~ ^[0-9]+$ ]] || { echo "GPU must be one device index, got '$GPU'"; exit 2; }
[[ $PART =~ ^([0-9]+)/([0-9]+)$ ]] && [ "${BASH_REMATCH[1]}" -lt "${BASH_REMATCH[2]}" ] || { echo "PART must be i/n with 0 <= i < n, got '$PART'"; exit 2; }
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
STAMP=$(date +%Y%m%d_%H%M%S)

VENV=${VENV:-$RPET_CODE/../.venv-gpu}
[ -f "$VENV/bin/activate" ] || { echo "MISSING environment $VENV (set VENV=...)"; exit 1; }
source "$VENV/bin/activate"

ARGS=(--stage "$STAGE" --data_path "$DATA" --gen_c "$GEN_C" --gen_6 "$GEN_6" --pretrained "$PRE" --device cuda)
[ "${VAL_ONLY:-$([ "$STAGE" = 4 ] && echo 1 || echo 0)}" = 1 ] && ARGS+=(--val_only)

need_config() {  # later stages: no configuration is ever chosen silently
  local v miss=""
  for v in "$@"; do [ -n "${!v:-}" ] || miss="$miss $v"; done
  [ -z "$miss" ] || { echo "Set explicitly (approved values):$miss"; exit 2; }
}
guard() {
  case $STAGE in
    4) need_config BASIS STUDY; [ "${STUDY:-}" = reg ] && need_config W_PDE ;;
    5) need_config BASIS W_PDE W_REG ;;
    6) need_config BASIS W_PDE W_REG MECH ;;
  esac
  return 0
}

preflight() {
  local bad=0 f need=("$DATA" "$PRE" "$GEN_C/manifest.json" "$GEN_C/evaluation_only_forcing.npz" "$ROOT/step_2/pet/pet_f0.936/seed_0/run.json"
                      "$ROOT/step_3/rpet/rpetAEzm_f0.936/seed_0/run.json" "$ROOT/step_4B1/calibration/calibration_config.json" "$ROOT/step_4C_C/verify/status.json")
  for f in "${need[@]}"; do [ -f "$f" ] && echo "ok      $f" || { echo "MISSING $f"; bad=1; }; done
  echo "60b9551f1b8d07d49f431329a266cdeb9c8077b160b48652c95e4adc346fc5f6  $DATA" | sha256sum -c - || bad=1
  echo "e1ff15d83fb4387d66ff34d04bc50b1101ea2f199f893b0979679b1a884518ae  $PRE" | sha256sum -c - || bad=1
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); assert torch.cuda.is_available() and torch.__version__ == '2.6.0+cu124'" || bad=1
  python -c "import scipy, matplotlib; print('scipy', scipy.__version__, 'matplotlib', matplotlib.__version__)" || { echo "MISSING scipy/matplotlib inside $VENV"; bad=1; }
  (cd "$HERE" && python -c "import step4d_train, step4d_oracle, step4d_verify, step4d_mechanisms, collect_step4d") && echo "ok      imports" || bad=1
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv || bad=1
  df -h "$ROOT" | tail -1
  echo "git: $(git -C "$HERE" log --oneline -1)"
  [ $bad -eq 0 ] && echo "PREFLIGHT PASSED" || { echo "PREFLIGHT FAILED"; return 1; }
}

verified() {
  (cd "$HERE" && python -c "
import json,sys,step4d_common as d
s=json.load(open(sys.argv[1]))
sys.exit(0 if s['state']=='passed' and not s['tiny'] and s['script_sha256']==d.code_hashes() else 1)" "$BASE/verify/status.json" 2>/dev/null)
}
verify() {
  mkdir -p "$BASE/verify" "$LAUNCH"
  python "$HERE/step4d_verify.py" --stage "$STAGE" --data_path "$DATA" --gen_c "$GEN_C" --gen_6 "$GEN_6" --pretrained "$PRE" --device cuda 2>&1 | tee "$LAUNCH/verify_$STAMP.log"
  return "${PIPESTATUS[0]}"
}
ensure() {  # preflight, verification and stage-specific prerequisites before any training
  guard
  preflight || exit 4
  verified || verify || { echo "VERIFICATION FAILED: not training"; exit 5; }
  if [ "$STAGE" = 3 ] && [ ! -f "$BASE/analytical/analytical_recovery.csv" ]; then analytical || exit 6; fi
  if [ "$STAGE" = 5 ] && [ ! -f "$BASE/baseline/frozen_summary.csv" ]; then diagnostic || exit 6; fi
}
drive() {  # drive <command> [extra driver arguments]
  local cmd=$1; shift
  mkdir -p "$LAUNCH"
  python "$HERE/step4d_drive.py" "$cmd" "${ARGS[@]}" "$@" 2>&1 | tee -a "$LAUNCH/${cmd}_part${PART//\//of}_$STAMP.log"
  return "${PIPESTATUS[0]}"
}
status() {
  [ "$STAGE" = 1 ] && { cat "$BASE/validation.txt" 2>/dev/null | head -3 || echo "not run"; return 0; }
  python "$HERE/step4d_drive.py" status "${ARGS[@]}"
  ls -t "$LAUNCH"/run_*.log 2>/dev/null | head -1 | xargs -r tail -n 3
  [ -f "$BASE/failed_runs.csv" ] && cat "$BASE/failed_runs.csv"
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
}
collect() { python "$HERE/collect_step4d_$STAGE.py" ${PARTIAL:+--partial}; }
usage() { echo "usage: $0 list|preflight|verify|one|all|status|collect  (also: $1)"; exit 2; }

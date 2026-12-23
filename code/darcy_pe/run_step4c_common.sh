# Shared by run_step4c_{a,b,c}.sh (sourced; do not run). Needs: EXP (A|B|C), PY_EXP (entry script), MODE.
set -uo pipefail
ROOT=$(cd "$HERE/../.." && pwd)/runs_new/pe_plan
RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}
DATA=$RPET_CODE/darcy/data/darcy_clean.npz
PRE=$RPET_CODE/runs_remote/full/darcy/nobs_1000/pet_data/pet/seed_0/best.pt
BASE=$ROOT/step_4C_$EXP
GEN=$ROOT/step_4C_C/generated_data
LAUNCH=$BASE/_launch
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
STAMP=$(date +%Y%m%d_%H%M%S)

VENV=${VENV:-$RPET_CODE/../.venv-gpu}
[ -f "$VENV/bin/activate" ] || { echo "MISSING environment $VENV (set VENV=...)"; exit 1; }
source "$VENV/bin/activate"

ARGS=(--data_path "$DATA" --pretrained "$PRE" --device cuda)
[ "$EXP" = C ] && ARGS+=(--data_dir "$GEN")
[ -n "${SEEDS:-}" ] && ARGS+=(--seeds "$SEEDS")

preflight() {
  local bad=0 f need=("$DATA" "$PRE" "$ROOT/step_2/pet/pet_f0.936/seed_0/run.json" "$ROOT/step_3/rpet/rpetAEzm_f0.936/seed_0/run.json"
                      "$ROOT/step_4B1/calibration/calibration_config.json" "$ROOT/step_4B2/verify/status.json")
  [ "$EXP" = C ] && need+=("$GEN/manifest.json")
  for f in "${need[@]}"; do [ -f "$f" ] && echo "ok      $f" || { echo "MISSING $f"; bad=1; }; done
  echo "60b9551f1b8d07d49f431329a266cdeb9c8077b160b48652c95e4adc346fc5f6  $DATA" | sha256sum -c - || bad=1
  echo "e1ff15d83fb4387d66ff34d04bc50b1101ea2f199f893b0979679b1a884518ae  $PRE" | sha256sum -c - || bad=1
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); assert torch.cuda.is_available() and torch.__version__ == '2.6.0+cu124'" || bad=1
  python -c "import scipy, matplotlib; print('scipy', scipy.__version__, 'matplotlib', matplotlib.__version__)" || { echo "MISSING scipy/matplotlib: pip install scipy matplotlib (inside $VENV)"; bad=1; }
  (cd "$HERE" && python -c "import step4c_train, step4c_verify") && echo "ok      imports" || bad=1
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv || bad=1
  df -h "$ROOT" | tail -1
  echo "git: $(git -C "$HERE" log --oneline -1)"
  [ $bad -eq 0 ] && echo "PREFLIGHT PASSED" || { echo "PREFLIGHT FAILED"; return 1; }
}

verified() {
  (cd "$HERE" && python -c "
import json,sys,step4c_common as c
s=json.load(open(sys.argv[1]))
sys.exit(0 if s['state']=='passed' and not s['tiny'] and s['script_sha256']==c.code_hashes() else 1)" "$BASE/verify/status.json" 2>/dev/null)
}
verify() {
  mkdir -p "$BASE/verify" "$LAUNCH"
  local extra=(); [ "$EXP" = C ] && extra=(--data_dir "$GEN")
  python "$HERE/step4c_verify.py" --exp "$EXP" --data_path "$DATA" --pretrained "$PRE" --device cuda "${extra[@]}" 2>&1 | tee "$LAUNCH/verify_$STAMP.log"
  local rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] && [ "$EXP" = A ] && { python "$HERE/$PY_EXP" refs "${ARGS[@]}" 2>&1 | tee "$LAUNCH/refs_$STAMP.log"; rc=${PIPESTATUS[0]}; }
  return "$rc"
}
ensure() {  # verification and, for B and C, the frozen baseline, before any training
  preflight || exit 4
  verified || verify || { echo "VERIFICATION FAILED: not training"; exit 5; }
  if [ "$EXP" != A ] && [ ! -f "$BASE/baseline/frozen_summary.csv" ]; then
    mkdir -p "$LAUNCH"; python "$HERE/$PY_EXP" baseline "${ARGS[@]}" 2>&1 | tee "$LAUNCH/baseline_$STAMP.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "BASELINE FAILED"; exit 6; }
  fi
}

case "$MODE" in
  list|status) python "$HERE/$PY_EXP" "$MODE" ${SEEDS:+--seeds "$SEEDS"}
               if [ "$MODE" = status ]; then ls -t "$LAUNCH"/run_*.log 2>/dev/null | head -1 | xargs -r tail -n 3; fi ;;
  preflight) preflight ;;
  verify) preflight || exit 4; verify ;;
  one) ensure; [ -n "${TAG:-}" ] || TAG=$FIRST_TAG; python "$HERE/$PY_EXP" run "${ARGS[@]}" --only "$TAG" ;;
  all) ensure; python "$HERE/$PY_EXP" run "${ARGS[@]}" --partition "${PART:-1/1}" ;;
  collect) python "$HERE/collect_step4c_${EXP,,}.py" ${SEEDS:+--seeds "$SEEDS"} ${PARTIAL:+--partial} ;;
  *) echo "usage: $0 list|preflight|verify|one|all|status|collect"; exit 2 ;;
esac

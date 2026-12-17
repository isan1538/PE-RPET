#!/usr/bin/env bash
# Darcy parameter estimation, PET vs R-PET: recover the unknown source term f (truth 1.0).
#
# Runs on the GPU host that already holds the R-PET clone (data + data-stage checkpoints):
#   RPET_CODE   ~/RPET/RPET/code                         (R-PET repo, code/ folder)
#   data        $RPET_CODE/darcy/data/darcy_clean.npz    (SHA-256 60b9551f...c5f6)
#   checkpoints $RPET_CODE/runs_remote/full/darcy/nobs_1000/{pet,rpet}_data/{pet,rpet}/seed_S/best.pt
#
# Matrix: METHODS x F_INITS x SEEDS (default 2 x 2 x 3 = 12 runs). Runs with result.json are
# skipped, so re-running the same RUN_TAG resumes the matrix. JOBS>1 runs that many at once
# on the same GPU (each run needs a few GB; the A6000 has 48 GB).
#
# Usage (from PE-RPET/code/darcy_pe, inside tmux):
#   DRY_RUN=1 bash run_darcy_pe_remote.sh                       # print the commands only
#   RUN_TAG=pilot SEEDS=0 F_INITS=2.0 EPOCHS=2 bash run_darcy_pe_remote.sh
#   RUN_TAG=main GPU=0 JOBS=4 bash run_darcy_pe_remote.sh 2>&1 | tee -a darcy_pe_main.out
# Variables: RUN_TAG METHODS F_INITS SEEDS EPOCHS GPU JOBS RPET_CODE VENV OUT EXTRA_ARGS DRY_RUN
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"                       # PE-RPET repository root
RUN_TAG=${RUN_TAG:-main}
RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}
DATA_PATH=${DATA_PATH:-$RPET_CODE/darcy/data/darcy_clean.npz}
SOURCE=${SOURCE:-$RPET_CODE/runs_remote/full/darcy/nobs_1000}
OUT=${OUT:-$ROOT/runs_new/darcy_pe/$RUN_TAG}
METHODS=${METHODS:-"pet rpet"}
F_INITS=${F_INITS:-"2.0 0.5"}
SEEDS=${SEEDS:-"0 1 2"}
EPOCHS=${EPOCHS:-60}
GPU=${GPU:-0}
JOBS=${JOBS:-1}
NUM_WORKERS=${NUM_WORKERS:-4}
DRY_RUN=${DRY_RUN:-0}
EXTRA_ARGS=${EXTRA_ARGS:-}

VENV=${VENV:-$RPET_CODE/../.venv-gpu}
if [[ -f "$VENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi
PY=${PYTHON:-python}

if [[ "$DRY_RUN" != 1 ]]; then
  [[ -f "$DATA_PATH" ]] || { echo "missing data: $DATA_PATH" >&2; exit 2; }
  mkdir -p "$OUT/logs"
  {
    echo "date: $(date '+%F %T')"; echo "host: $(hostname)"
    echo "pe_rpet_commit: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null)"
    echo "rpet_commit: $(git -C "$RPET_CODE" rev-parse HEAD 2>/dev/null)"
    echo "data_sha256: $(sha256sum "$DATA_PATH" | cut -d' ' -f1)"
    echo "methods: $METHODS  f_inits: $F_INITS  seeds: $SEEDS  epochs: $EPOCHS  gpu: $GPU  jobs: $JOBS"
    echo "extra_args: $EXTRA_ARGS"
    "$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.is_available())"
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
  } > "$OUT/manifest_$(date +%Y%m%d-%H%M%S).txt" 2>&1
fi

running=0
for SEED in $SEEDS; do
  for M in $METHODS; do
    for F0 in $F_INITS; do
      NAME="${M}_f${F0}_s${SEED}"
      DIR="$OUT/$NAME"
      INIT="$SOURCE/${M}_data/$M/seed_${SEED}/best.pt"
      CMD=("$PY" "$HERE/darcy_pe.py" --method "$M" --data_path "$DATA_PATH"
           --init_checkpoint "$INIT" --f_init "$F0" --seed "$SEED" --epochs "$EPOCHS"
           --device cuda --gpu "$GPU" --num_workers "$NUM_WORKERS" --eval_test
           --output_dir "$DIR")
      # shellcheck disable=SC2206
      [[ -n "$EXTRA_ARGS" ]] && CMD+=($EXTRA_ARGS)
      if [[ "$DRY_RUN" == 1 ]]; then printf '%q ' "${CMD[@]}"; echo; continue; fi
      if [[ -f "$DIR/result.json" ]]; then echo "skip $NAME (done)"; continue; fi
      [[ -f "$INIT" ]] || { echo "missing checkpoint $INIT" >&2; echo "$NAME missing_ckpt" >> "$OUT/FAILED_JOBS.txt"; continue; }
      echo "$(date '+%F %T') start $NAME"
      ( "${CMD[@]}" > "$OUT/logs/$NAME.log" 2>&1 \
          && echo "$(date '+%F %T') done  $NAME" \
          || { echo "$(date '+%F %T') FAIL  $NAME"; echo "$NAME" >> "$OUT/FAILED_JOBS.txt"; } ) &
      running=$((running + 1))
      if (( running >= JOBS )); then wait -n; running=$((running - 1)); fi
    done
  done
done
wait
[[ "$DRY_RUN" == 1 ]] && exit 0
"$PY" "$HERE/summarize_darcy_pe.py" "$OUT"

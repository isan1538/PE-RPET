#!/usr/bin/env bash
# Step 4C-A. Fine-tuning seeds 0-4, configurations A B D E, f_init 0.936 and 2.0.
#   bash run_step4c_a.sh list        print the whole run matrix (no training)
#   bash run_step4c_a.sh preflight   read-only checks
#   bash run_step4c_a.sh verify      checks before training
#   bash run_step4c_a.sh one         one run (TAG=... from list; default the first)
#   bash run_step4c_a.sh all         every run; verified complete runs are skipped; an interrupted run resumes
#   bash run_step4c_a.sh status | collect
# Env: GPU (0), PART=i/2 (split over two GPUs), RESTART=1 (move an unresumable run aside), SEEDS=1,2 (only when authorised).
MODE=${1:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXP=A
PY_EXP=step4c_multiseed.py
FIRST_TAG=A_f0.936_seed1
# OPTIONAL, needs approval: fine-tune from another, independently pretrained PET checkpoint (same data-stage protocol).
#   CKPT=/path/to/other/best.pt bash run_step4c_a.sh optional-pretrain     (after 'verify'; SEEDS defaults to 0)
if [ "$MODE" = optional-pretrain ]; then
  [ -f "${CKPT:-}" ] || { echo "CKPT must point to an existing independently pretrained checkpoint"; exit 2; }
  RPET_CODE=${RPET_CODE:-$HOME/RPET/RPET/code}; VENV=${VENV:-$RPET_CODE/../.venv-gpu}
  [ -f "$VENV/bin/activate" ] || { echo "MISSING environment $VENV"; exit 1; }
  source "$VENV/bin/activate"
  export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
  SHA=$(sha256sum "$CKPT" | cut -d' ' -f1)
  B=$HERE/../../runs_new/pe_plan/step_4C_A_pretrain_${SHA:0:8}
  mkdir -p "$B/verify"; cp "$HERE/../../runs_new/pe_plan/step_4C_A/verify/status.json" "$B/verify/" || { echo "run 'verify' first"; exit 5; }
  python "$HERE/$PY_EXP" run --dir "$B" --data_path "$RPET_CODE/darcy/data/darcy_clean.npz" --pretrained "$CKPT" --independent_pretrain --pretrained_sha "$SHA" --seeds "${SEEDS:-0}" --device cuda
  exit
fi
source "$HERE/run_step4c_common.sh"

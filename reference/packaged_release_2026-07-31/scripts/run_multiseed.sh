#!/usr/bin/env bash
set -euo pipefail

SEEDS=(0 1 2 3 4)
N_TRAIN="${N_TRAIN:-500}"
N_COLLOC="${N_COLLOC:-5000}"
STEPS="${STEPS:-20000}"
DATA="${DATA:-data/raw/cylinder_nektar_wake.mat}"
DEVICE="${DEVICE:-cuda}"

for SEED in "${SEEDS[@]}"; do
  for SPEC in \
    "pet_certain physics 100" \
    "pet_uncertain physics 150" \
    "rpet_certain residual 100" \
    "rpet_uncertain residual 150"; do
    read -r NAME MODE REYNOLDS <<< "${SPEC}"
    OUT="results/multiseed/${NAME}_seed${SEED}"
    mkdir -p "${OUT}"

    rpet-train \
      --data_path "${DATA}" --device "${DEVICE}" \
      --mode "${MODE}" --Re "${REYNOLDS}" \
      --alpha 1.0 --beta_residual_attn 0.1 \
      --n_train "${N_TRAIN}" --n_colloc "${N_COLLOC}" \
      --steps "${STEPS}" --print_every 1000 --eval_every 1000 \
      --seed "${SEED}" --out_dir "${OUT}" \
      --save_path "${OUT}/ckpt.pt"
  done
done

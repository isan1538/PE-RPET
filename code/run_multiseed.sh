#!/bin/bash
SEEDS=(0 1 2 3 4)
N_TRAIN=500
N_COLLOC=5000
STEPS=20000
DATA=../cylinder_nektar_wake.mat
GPU=0

for SEED in "${SEEDS[@]}"; do
  OUT=./results_multiseed/pet_certain_seed${SEED}
  mkdir -p ${OUT}
  CUDA_VISIBLE_DEVICES=${GPU} python RPET_PE_0622.py \
    --data_path ${DATA} --mode physics --Re 100 --alpha 1.0 --beta_residual_attn 0.1 \
    --n_train ${N_TRAIN} --n_colloc ${N_COLLOC} --steps ${STEPS} \
    --print_every 1000 --eval_every 1000 --seed ${SEED} \
    --out_dir ${OUT} --save_path ${OUT}/ckpt.pt

  OUT=./results_multiseed/pet_uncertain_seed${SEED}
  mkdir -p ${OUT}
  CUDA_VISIBLE_DEVICES=${GPU} python RPET_PE_0622.py \
    --data_path ${DATA} --mode physics --Re 150 --alpha 1.0 --beta_residual_attn 0.1 \
    --n_train ${N_TRAIN} --n_colloc ${N_COLLOC} --steps ${STEPS} \
    --print_every 1000 --eval_every 1000 --seed ${SEED} \
    --out_dir ${OUT} --save_path ${OUT}/ckpt.pt

  OUT=./results_multiseed/rpet_certain_seed${SEED}
  mkdir -p ${OUT}
  CUDA_VISIBLE_DEVICES=${GPU} python RPET_PE_0622.py \
    --data_path ${DATA} --mode residual --Re 100 --alpha 1.0 --beta_residual_attn 0.1 \
    --n_train ${N_TRAIN} --n_colloc ${N_COLLOC} --steps ${STEPS} \
    --print_every 1000 --eval_every 1000 --seed ${SEED} \
    --out_dir ${OUT} --save_path ${OUT}/ckpt.pt

  OUT=./results_multiseed/rpet_uncertain_seed${SEED}
  mkdir -p ${OUT}
  CUDA_VISIBLE_DEVICES=${GPU} python RPET_PE_0622.py \
    --data_path ${DATA} --mode residual --Re 150 --alpha 1.0 --beta_residual_attn 0.1 \
    --n_train ${N_TRAIN} --n_colloc ${N_COLLOC} --steps ${STEPS} \
    --print_every 1000 --eval_every 1000 --seed ${SEED} \
    --out_dir ${OUT} --save_path ${OUT}/ckpt.pt
done

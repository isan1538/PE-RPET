#!/usr/bin/env bash
set -euo pipefail

rpet-train \
  --data_path data/raw/cylinder_nektar_wake.mat \
  --device cuda \
  --mode residual \
  --Re 100 \
  --n_train 500 \
  --n_colloc 5000 \
  --steps 20000 \
  --out_dir results/rpet_certain \
  --save_path checkpoints/rpet_certain/ckpt.pt

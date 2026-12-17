#!/usr/bin/env bash
set -euo pipefail

rpet-pinn \
  --data_path data/raw/cylinder_nektar_wake.mat \
  --device cuda \
  --Re 100 \
  --n_train 500 \
  --n_colloc 5000 \
  --steps 20000 \
  --out_dir results/pinn_certain \
  --save_path checkpoints/pinn_certain/ckpt.pt

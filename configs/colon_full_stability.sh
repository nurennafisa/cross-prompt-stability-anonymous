#!/usr/bin/env bash
set -euo pipefail

PRISM_DIR="${PRISM_DIR:-/path/to/PRISM}"
PRISM_NN_DIR="${PRISM_NN_DIR:-/path/to/prism_nn}"
COLON_DATA_DIR="${COLON_DATA_DIR:-/path/to/MSD_Task10_Colon_PRISM_format}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-/path/to/sam_med3d_turbo.pth}"

python train.py \
  --mode full_stability \
  --data colon \
  --data_dir "${COLON_DATA_DIR}" \
  --save_dir ./checkpoints \
  --save_name colon_full_stability \
  --prism_dir "${PRISM_DIR}" \
  --prism_nn_dir "${PRISM_NN_DIR}" \
  --pretrained_checkpoint "${PRETRAINED_CKPT}" \
  --device cuda:0 \
  --epochs 75 \
  --lr 1e-5 \
  --weight_decay 1e-5 \
  --lambda_global 0.001 \
  --lambda_s 0.5 \
  --lambda_b 0.3 \
  --lambda_e 0.1 \
  --warmup_epochs 15 \
  --ramp_epochs 10 \
  --grad_clip 1.0 \
  --prompt_set oracle \
  --validate_every 1

#!/usr/bin/env bash
set -euo pipefail

# Anonymous artifact config. Set these paths before running, or override them inline:
#   PRISM_DIR=/path/to/PRISM PANCREAS_DATA_DIR=/path/to/data PRETRAINED_CKPT=/path/to/ckpt bash configs/pancreas_full_stability.sh
PRISM_DIR="${PRISM_DIR:-/path/to/PRISM}"
PRISM_NN_DIR="${PRISM_NN_DIR:-/path/to/prism_nn}"
PANCREAS_DATA_DIR="${PANCREAS_DATA_DIR:-/path/to/MSD_Task07_Pancreas_PRISM_format}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-/path/to/sam_med3d_turbo.pth}"

python train.py \
  --mode full_stability \
  --data pancreas \
  --data_dir "${PANCREAS_DATA_DIR}" \
  --save_dir ./checkpoints \
  --save_name pancreas_full_stability \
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
  --validate_every 1 \
  --val_split test

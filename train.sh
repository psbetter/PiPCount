#!/usr/bin/env bash
set -euo pipefail

# Example:
#   SAM3_STAGE1_CHECKPOINT_PATH_OVERRIDE="/home/pengshun/count-anything-main/pretrained/sam3.pt" CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 bash train.sh

CONFIG_PATH="${CONFIG_PATH:-config/cam_train_cloc.yaml}"
NUM_GPUS="${NUM_GPUS:-1}"

PYTHONPATH="$(pwd):${PYTHONPATH:-}" \
python -m train.train \
  -c "${CONFIG_PATH}" \
  --use-cluster 0 \
  --num-gpus "${NUM_GPUS}"

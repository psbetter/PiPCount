#!/usr/bin/env bash
set -euo pipefail

# Example:
#   CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 CONFIG_PATH="config/test_fsc147.yaml" bash test.sh

CONFIG_PATH="${CONFIG_PATH:-config/test_fsc147.yaml}"
NUM_GPUS="${NUM_GPUS:-1}"

PYTHONPATH="$(pwd):${PYTHONPATH:-}" \
python -m train.train \
  -c "${CONFIG_PATH}" \
  --use-cluster 0 \
  --num-gpus "${NUM_GPUS}"

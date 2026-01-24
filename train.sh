#!/bin/bash
# Examples:
#   bash train.sh --single_process --gpus 1,3 --epochs 10
#   bash train.sh --gpus 1,3,4 --epochs 100 (multi-process/DDP)
#
# Note: --gpus argument specifies actual GPU indices to use.
# This script will set CUDA_VISIBLE_DEVICES to make those GPUs available.
python -m sidgen.train \
  --output_dir runs/sidgen \
  --exp_dir_prefix default \
  --yaml configs/masked_diffusion.yaml \
  "$@"

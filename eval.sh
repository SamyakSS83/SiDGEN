#!/bin/bash
# Evaluate SIDGen model
# Usage: bash eval.sh [ARGS]
# Example: bash eval.sh --checkpoint runs/sidgen/split/default/checkpoints/last.ckpt

python scripts/evaluate_sidgen.py \
  --checkpoint checkpoints/last.ckpt \
  --fasta_dir data/fasta \
  --output_dir results/eval/default \
  "$@"

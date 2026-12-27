#!/bin/bash
# Evaluate a trained checkpoint on GF1-10 test set
# Usage: bash eval.sh <best.pth>
CKPT=${1:?usage: bash eval.sh <best.pth>}
cd "$(dirname "$0")"
python ../src/test.py --config configs/gf1_ds10_200_new.yaml --checkpoint "$CKPT" --split-root split --multiplier 14

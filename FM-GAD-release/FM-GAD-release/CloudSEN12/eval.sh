#!/bin/bash
# Evaluate a trained checkpoint on CloudSEN12 test set
# Usage: bash eval.sh <best.pth>
CKPT=${1:?usage: bash eval.sh <best.pth>}
cd "$(dirname "$0")"
python ../src/test.py --config configs/cloudsen12_1920.yaml --checkpoint "$CKPT" --split-root split --multiplier 14

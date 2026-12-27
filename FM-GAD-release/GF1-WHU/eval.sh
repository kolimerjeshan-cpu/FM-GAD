#!/bin/bash
CKPT=${1:?usage: bash eval.sh <best.pth>}
cd "$(dirname "$0")"
python ../src/test.py --config configs/gf1.yaml --checkpoint "$CKPT" --split-root split --multiplier 14

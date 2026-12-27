#!/bin/bash
# FM-GAD training on GF1-WHU (1/16 labeled ratio, seed 1)
# Usage: bash train.sh [ratio] [seed] [lr]
RATIO=${1:-1_16}
SEED=${2:-1}
LR=${3:-0.00002}
cd "$(dirname "$0")"
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --nproc_per_node=1 \
  --master_addr=localhost --master_port=29500 \
  ../src/fixmatch_distill_with_models.py \
  --config configs/gf1.yaml --ratios $RATIO --seeds $SEED \
  --lr $LR --weights 0 --weights_dis 0.1 --no_clip_expert --no_mf \
  --save-root . --run-prefix save_gf1whu --port 29500

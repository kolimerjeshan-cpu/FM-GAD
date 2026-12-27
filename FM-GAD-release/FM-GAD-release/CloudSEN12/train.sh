#!/bin/bash
# FM-GAD training on CloudSEN12 (Sentinel-2, 512x512, 1920/240/240)
RATIO=${1:-1_16}
SEED=${2:-1}
LR=${3:-0.00002}
cd "$(dirname "$0")"
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --nproc_per_node=1 \
  --master_addr=localhost --master_port=29520 \
  ../src/fixmatch_distill_with_models.py \
  --config configs/cloudsen12_1920.yaml --ratios $RATIO --seeds $SEED \
  --lr $LR --weights 0 --weights_dis 0.1 --no_clip_expert --no_mf --loss-align \
  --save-root . --run-prefix save_cloudsen12 --port 29520

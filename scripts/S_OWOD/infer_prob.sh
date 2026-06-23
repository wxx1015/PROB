#!/usr/bin/env bash
set -euo pipefail
set -x

python infer.py \
    --checkpoint /mnt/data/kky/output/PROB/exps/PROB/SOWODB/t1.pth \
    --output_dir /mnt/data/kky/output/PROB/exps/OUTPUTS/PROB_INFER/SOWODB/t1/viz_output \
    --use_test_set \
    --every_n 50 \
    --max_images 200 \
    --dataset OWDETR \
    --test_set owdetr_test \
    --num_classes 81 \
    --PREV_INTRODUCED_CLS 0 \
    --CUR_INTRODUCED_CLS 20 \
    --model_type prob  \
    --unknown_score_threshold 0.6 \
    --nms_iou_threshold 0.25



    
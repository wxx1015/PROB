#!/usr/bin/env bash
set -euo pipefail
set -x

python infer.py \
    --checkpoint /mnt/data/kky/output/PROB/exps/PROB/MOWODB/t1.pth \
    --output_dir /mnt/data/kky/output/PROB/exps/OUTPUTS/PROB_INFER/MOWODB/t1/viz_output \
    --use_test_set \
    --every_n 15 \
    --max_images 400 \
    --dataset TOWOD \
    --test_set owod_all_task_test \
    --num_classes 81 \
    --PREV_INTRODUCED_CLS 0 \
    --CUR_INTRODUCED_CLS 20 \
    --model_type prob  \
    --unknown_score_threshold 0.6 \
    --nms_iou_threshold 0.25 \
    --known_score_threshold 0.4
    

# python infer.py \
#     --checkpoint /mnt/data/kky/output/PROB/exps/PROB/MOWODB/t2.pth \
#     --output_dir /mnt/data/kky/output/PROB/exps/OUTPUTS/PROB_INFER/MOWODB/t2/viz_output \
#     --use_test_set \
#     --every_n 50 \
#     --max_images 200 \
#     --dataset TOWOD \
#     --test_set owod_all_task_test \
#     --num_classes 81 \
#     --PREV_INTRODUCED_CLS 20 \
#     --CUR_INTRODUCED_CLS 20 \
#     --model_type prob \
#     --unknown_score_threshold 0.6 \
#     --nms_iou_threshold 0.25
    
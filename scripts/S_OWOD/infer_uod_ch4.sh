#!/usr/bin/env bash
set -euo pipefail
set -x


# SOWODB UOD_CH4_FULL t1
python infer.py \
    --checkpoint /mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH4_FULL/t1/train/checkpoints/checkpoint_epoch_0024.pth \
    --output_dir /mnt/data/kky/output/PROB/exps/OUTPUTS/CH4/viz_output/FULL \
    --use_test_set \
    --every_n 45 \
    --max_images 200 \
    --nms_iou_threshold 0.2 \
    --unknown_score_threshold 0.35 \
    --unknown_score_scale 10 \
    --known_score_threshold 0.4 


# SOWODB UOD_CH4_NO_CGQR t1
python infer.py \
    --checkpoint /mnt/data/kky/output/PROB/exps/SOWODB/UOD_ABL_T1_CH4/C4_2_Decorr/train/checkpoints/checkpoint_epoch_0019.pth \
    --output_dir /mnt/data/kky/output/PROB/exps/OUTPUTS/CH4/viz_output/NO_CGQR \
    --use_test_set \
    --every_n 45 \
    --max_images 200 \
    --nms_iou_threshold 0.2 \
    --unknown_score_threshold 0.35 \
    --known_score_threshold 0.4 

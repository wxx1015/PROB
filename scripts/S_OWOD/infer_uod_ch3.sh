#!/usr/bin/env bash
set -euo pipefail
set -x


# SOWODB UOD_CH3_FULL t1
python infer.py \
    --checkpoint /mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH3_FULL/t1/train/checkpoints/checkpoint_epoch_0019.pth \
    --output_dir /mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH3_FULL/t1/viz_output \
    --use_test_set \
    --every_n 50 \
    --max_images 200 \
    --dataset OWDETR \
    --test_set owdetr_test \
    --unknown_score_threshold 0.35 \
    --nms_iou_threshold 0.5 \
    --unknown_score_scale 10

# # SOWODB UOD_CH3_FULL t2_ft
# python infer.py \
#     --checkpoint /mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH3_FULL/t2_ft/train/checkpoints/checkpoint_epoch_0089.pth \
#     --output_dir /mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH3_FULL/t2_ft/viz_output \
#     --use_test_set \
#     --every_n 50 \
#     --max_images 200 \
#     --unknown_score_threshold 0.35

# # SOWODB UOD_CH4_FULL t1
# python infer.py \
#     --checkpoint /mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH4_FULL/t1/train/checkpoints/checkpoint_epoch_0024.pth \
#     --output_dir /mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH4_FULL/t1/viz_output \
#     --use_test_set \
#     --every_n 50 \
#     --max_images 200 \
#     --unknown_score_threshold 0.2 

# # SOWODB UOD_CH4_FULL t2_ft
# python infer.py \
#     --checkpoint /mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH4_FULL/t2_ft/train/checkpoints/checkpoint_epoch_0064.pth \
#     --output_dir /mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH4_FULL/t2_ft/viz_output \
#     --use_test_set \
#     --every_n 50 \
#     --max_images 200 \
#     --unknown_score_threshold 0.2 

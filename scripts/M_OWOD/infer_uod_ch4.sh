#!/usr/bin/env bash
set -euo pipefail
set -x


# MOWODB UOD_CH4_FULL t1
python infer.py \
    --checkpoint /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH4_FULL/t1/checkpoint0038.pth \
    --output_dir /mnt/data/kky/output/PROB/exps/OUTPUTS/CH4/MOWODB/FULL \
    --use_test_set \
    --every_n 15 \
    --max_images 400 \
    --nms_iou_threshold 0.2 \
    --unknown_score_threshold 0.1 \
    --unknown_score_scale 5 \
    --known_score_threshold 0.5 


# # MOWODB UOD_CH4_NO_CGQR t1
# python infer.py \
#     --checkpoint /mnt/data/kky/output/PROB/exps/MOWODB/UOD_ABL_T1_CH4_ON_CH3_O4_03/C4_2_CH3Best_Decorr/checkpoint0036.pth \
#     --output_dir /mnt/data/kky/output/PROB/exps/OUTPUTS/CH4/MOWODB/NO_CGQR \
#     --use_test_set \
#     --every_n 45 \
#     --max_images 200 \
#     --nms_iou_threshold 0.2 \
#     --unknown_score_threshold 0.5 \
#     --known_score_threshold 0.5 

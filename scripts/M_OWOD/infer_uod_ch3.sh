#!/usr/bin/env bash
set -euo pipefail
set -x


# MOWODB UOD_CH3_FULL t1
python infer.py \
    --checkpoint /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH3_FULL/t1/checkpoint0035.pth \
    --output_dir /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH3_FULL/t1/viz_output \
    --use_test_set \
    --every_n 15 \
    --max_images 400 \
    --nms_iou_threshold 0.3 \
    --unknown_score_threshold 0.24 \
    --unknown_score_scale 2 \
    --known_score_threshold 0.4 

python infer.py \
    --checkpoint /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH3_FULL/t3_ft/checkpoint0139.pth \
    --output_dir /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH3_FULL/t3_ft/viz_output \
    --use_test_set \
    --every_n 15 \
    --max_images 400 \
    --nms_iou_threshold 0.3 \
    --unknown_score_threshold 0.24 \
    --unknown_score_scale 2 \
    --known_score_threshold 0.4 


# # MOWODB UOD_CH3_FULL t2_ft
# python infer.py \
#     --checkpoint /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH3_FULL/t2_ft/checkpoint0070.pth \
#     --output_dir /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH3_FULL/t2_ft/viz_output \
#     --use_test_set \
#     --every_n 15 \
#     --max_images 200 \
#     --nms_iou_threshold 0.5 \
#     --unknown_score_threshold 0.1 \
#     --unknown_score_scale 1.1

# python infer.py \
#     --checkpoint /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH3_FULL/t3_ft/checkpoint0139.pth \
#     --output_dir /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH3_FULL/t3_ft/viz_output \
#     --use_test_set \
#     --every_n 50 \
#     --max_images 200 \
#     --nms_iou_threshold 0.5 \
#     --unknown_score_threshold 0.2 \
#     --unknown_score_scale 1.1



# # MOWODB UOD_CH4_FULL t1
# python infer.py \
#     --checkpoint /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH4_FULL/t1/checkpoint0025.pth \
#     --output_dir /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH4_FULL/t1/viz_output \
#     --use_test_set \
#     --every_n 50 \
#     --max_images 200 \
#     --unknown_score_scale 1.5 \
#     --nms_iou_threshold 0.4

# # MOWODB UOD_CH4_FULL t2_ft
# python infer.py \
#     --checkpoint /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH4_FULL/t2_ft/checkpoint0060.pth \
#     --output_dir /mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH4_FULL/t2_ft/viz_output \
#     --use_test_set \
#     --every_n 50 \
#     --max_images 200 \
#     --unknown_score_scale 1.5 \
#     --nms_iou_threshold 0.4

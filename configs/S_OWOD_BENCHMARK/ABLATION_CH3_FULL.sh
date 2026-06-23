#!/usr/bin/env bash
set -euo pipefail
set -x

BASE_ROOT="/mnt/data/kky/output/PROB/exps/SOWODB/ABLATION_FULL"
REPLAY_DIR="UOD_ABL_CH3"

COMMON_ARGS=(
  --dataset OWDETR
  --test_set owdetr_test
  --model_type uod
  --with_box_refine
  --exemplar_replay_dir ${REPLAY_DIR}
  --viz
)

# CH3 消融 A：Unknown + Pseudo
CH3_A_ARGS=(
  --uod_enable_unknown
  --uod_enable_pseudo
  --uod_pseudo_bbox_loss_coef 3
  --uod_pseudo_giou_loss_coef 1
  --uod_pseudo_obj_loss_coef 1.5
  --uod_pseudo_unk_loss_coef 0
  --uod_haux_low_obj_coef 0
  --uod_haux_mid_unknown_coef 0
  --uod_haux_high_unknown_coef 0
)

# CH3 消融 B：Unknown + Pseudo + BatchDynamic
CH3_B_ARGS=(
  --uod_enable_unknown
  --uod_enable_pseudo
  --uod_enable_batch_dynamic
  --uod_pseudo_bbox_loss_coef 3
  --uod_pseudo_giou_loss_coef 1
  --uod_pseudo_obj_loss_coef 1.5
  --uod_pseudo_unk_loss_coef 0
  --uod_haux_low_obj_coef 0
  --uod_haux_mid_unknown_coef 0
  --uod_haux_high_unknown_coef 0
)

run_stage() {
  local out_dir="$1"
  shift
  torchrun --standalone --nnodes=1 --nproc-per-node=gpu \
    main_open_world.py \
    --output_dir "${out_dir}" \
    "${COMMON_ARGS[@]}" \
    "$@"
}

# ========== 配置 A ==========
EXP_A="${BASE_ROOT}/ABL_CH3_A_Pseudo"
echo ">>> S-OWODB CH3 Ablation A (Unknown+Pseudo) full tasks"

run_stage "${EXP_A}/t1" \
  --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 19 \
  --train_set owdetr_t1_train --epochs 41 --uod_start_epoch 12 --lr_drop 31 \
  --exemplar_replay_selection --exemplar_replay_max_length 850 \
  --exemplar_replay_cur_file learned_owdetr_t1_ft.txt \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t2" \
  --PREV_INTRODUCED_CLS 19 --CUR_INTRODUCED_CLS 21 \
  --train_set owdetr_t2_train --epochs 51 --uod_start_epoch 46 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 1679 \
  --exemplar_replay_prev_file learned_owdetr_t1_ft.txt \
  --exemplar_replay_cur_file learned_owdetr_t2_ft.txt \
  --resume "${EXP_A}/t1/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t2_ft" \
  --PREV_INTRODUCED_CLS 19 --CUR_INTRODUCED_CLS 21 \
  --train_set "${REPLAY_DIR}/learned_owdetr_t2_ft" --epochs 121 --lr_drop 50 \
  --resume "${EXP_A}/t2/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t3" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set owdetr_t3_train --epochs 131 --uod_start_epoch 126 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 2345 \
  --exemplar_replay_prev_file learned_owdetr_t2_ft.txt \
  --exemplar_replay_cur_file learned_owdetr_t3_ft.txt \
  --resume "${EXP_A}/t2_ft/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t3_ft" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set "${REPLAY_DIR}/learned_owdetr_t3_ft" --epochs 201 --lr_drop 50 \
  --resume "${EXP_A}/t3/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t4" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set owdetr_t4_train --epochs 211 --uod_start_epoch 206 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 2664 \
  --exemplar_replay_prev_file learned_owdetr_t3_ft.txt \
  --exemplar_replay_cur_file learned_owdetr_t4_ft.txt --num_inst_per_class 40 \
  --resume "${EXP_A}/t3_ft/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t4_ft" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set "${REPLAY_DIR}/learned_owdetr_t4_ft" --epochs 301 --lr_drop 50 \
  --resume "${EXP_A}/t4/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_A_ARGS[@]}"
sleep 10

# ========== 配置 B==========
EXP_B="${BASE_ROOT}/ABL_CH3_B_BatchDynamic"
echo ">>> S-OWODB CH3 Ablation B (Unknown+Pseudo+BatchDynamic) full tasks"

run_stage "${EXP_B}/t1" \
  --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 19 \
  --train_set owdetr_t1_train --epochs 41 --uod_start_epoch 12 --lr_drop 31 \
  --exemplar_replay_selection --exemplar_replay_max_length 850 \
  --exemplar_replay_cur_file learned_owdetr_t1_ft.txt \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t2" \
  --PREV_INTRODUCED_CLS 19 --CUR_INTRODUCED_CLS 21 \
  --train_set owdetr_t2_train --epochs 51 --uod_start_epoch 46 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 1679 \
  --exemplar_replay_prev_file learned_owdetr_t1_ft.txt \
  --exemplar_replay_cur_file learned_owdetr_t2_ft.txt \
  --resume "${EXP_B}/t1/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t2_ft" \
  --PREV_INTRODUCED_CLS 19 --CUR_INTRODUCED_CLS 21 \
  --train_set "${REPLAY_DIR}/learned_owdetr_t2_ft" --epochs 121 --lr_drop 50 \
  --resume "${EXP_B}/t2/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t3" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set owdetr_t3_train --epochs 131 --uod_start_epoch 126 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 2345 \
  --exemplar_replay_prev_file learned_owdetr_t2_ft.txt \
  --exemplar_replay_cur_file learned_owdetr_t3_ft.txt \
  --resume "${EXP_B}/t2_ft/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t3_ft" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set "${REPLAY_DIR}/learned_owdetr_t3_ft" --epochs 201 --lr_drop 50 \
  --resume "${EXP_B}/t3/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t4" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set owdetr_t4_train --epochs 211 --uod_start_epoch 206 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 2664 \
  --exemplar_replay_prev_file learned_owdetr_t3_ft.txt \
  --exemplar_replay_cur_file learned_owdetr_t4_ft.txt --num_inst_per_class 40 \
  --resume "${EXP_B}/t3_ft/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t4_ft" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set "${REPLAY_DIR}/learned_owdetr_t4_ft" --epochs 301 --lr_drop 50 \
  --resume "${EXP_B}/t4/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_B_ARGS[@]}"
sleep 10

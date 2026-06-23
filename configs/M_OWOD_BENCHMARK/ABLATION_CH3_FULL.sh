#!/usr/bin/env bash
set -euo pipefail
set -x

# 基础路径
BASE_ROOT="/mnt/data/kky/output/PROB/exps/MOWODB/ABLATION_FULL"

# 公共参数
COMMON_ARGS=(
  --dataset TOWOD
  --test_set owod_all_task_test
  --model_type uod
  --with_box_refine
  --exemplar_replay_dir "UOD_ABL_CH3"
  --viz
)

# CH3 消融配置 A 的参数（Unknown + Pseudo）
CH3_A_ARGS=(
  --uod_enable_unknown
  --uod_enable_pseudo
  --unk_loss_coef 4e-4
  --uod_pseudo_obj_loss_coef 1
  --uod_cls_soft_attn_alpha 0.5
  --uod_cls_soft_attn_min 0.25
  --uod_haux_low_obj_coef 0
  --uod_haux_mid_unknown_coef 0
  --uod_haux_high_unknown_coef 0
  --uod_pos_unk_min 0.08
)

# CH3 消融配置 B 的参数（Unknown + Pseudo + BatchDynamic）
CH3_B_ARGS=(
  --uod_enable_unknown
  --uod_enable_pseudo
  --uod_enable_batch_dynamic
  --unk_loss_coef 4e-4
  --uod_pseudo_obj_loss_coef 1
  --uod_cls_soft_attn_alpha 0.5
  --uod_cls_soft_attn_min 0.25
  --uod_haux_low_obj_coef 0
  --uod_haux_mid_unknown_coef 0
  --uod_haux_high_unknown_coef 0
  --uod_pos_unk_min 0.08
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

# ============================================================
# 消融配置 A：Unknown + Pseudo
# ============================================================
EXP_A="${BASE_ROOT}/ABL_CH3_A_Pseudo"
echo ">>> Running CH3 Ablation A (Unknown+Pseudo) on full 4 tasks"

run_stage "${EXP_A}/t1" \
  --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t1_train \
  --epochs 41 \
  --uod_start_epoch 12 \
  --exemplar_replay_selection \
  --exemplar_replay_max_length 850 \
  --exemplar_replay_cur_file learned_owod_t1_ft.txt \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t2" \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t2_train \
  --epochs 51 \
  --uod_start_epoch 46 \
  --freeze_prob_model \
  --exemplar_replay_selection \
  --exemplar_replay_max_length 1743 \
  --exemplar_replay_prev_file learned_owod_t1_ft.txt \
  --exemplar_replay_cur_file learned_owod_t2_ft.txt \
  --resume "${EXP_A}/t1/train/checkpoints/checkpoint_latest.pth" \
  --lr 2e-5 \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t2_ft" \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH3/learned_owod_t2_ft" \
  --epochs 111 \
  --lr_drop 40 \
  --resume "${EXP_A}/t2/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t3" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t3_train \
  --epochs 121 \
  --uod_start_epoch 116 \
  --freeze_prob_model \
  --exemplar_replay_selection \
  --exemplar_replay_max_length 2361 \
  --exemplar_replay_prev_file learned_owod_t2_ft.txt \
  --exemplar_replay_cur_file learned_owod_t3_ft.txt \
  --resume "${EXP_A}/t2_ft/train/checkpoints/checkpoint_latest.pth" \
  --lr 2e-5 \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t3_ft" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH3/learned_owod_t3_ft" \
  --epochs 181 \
  --lr_drop 35 \
  --resume "${EXP_A}/t3/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t4" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t4_train \
  --epochs 191 \
  --uod_start_epoch 186 \
  --freeze_prob_model \
  --exemplar_replay_selection \
  --exemplar_replay_max_length 2749 \
  --exemplar_replay_prev_file learned_owod_t3_ft.txt \
  --exemplar_replay_cur_file learned_owod_t4_ft.txt \
  --num_inst_per_class 40 \
  --resume "${EXP_A}/t3_ft/train/checkpoints/checkpoint_latest.pth" \
  --lr 2e-5 \
  "${CH3_A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t4_ft" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH3/learned_owod_t4_ft" \
  --epochs 261 \
  --lr_drop 50 \
  --resume "${EXP_A}/t4/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_A_ARGS[@]}"
sleep 10

# ============================================================
# 消融配置 B：Unknown + Pseudo + BatchDynamic
# ============================================================
EXP_B="${BASE_ROOT}/ABL_CH3_B_BatchDynamic"
echo ">>> Running CH3 Ablation B (Unknown+Pseudo+BatchDynamic) on full 4 tasks"

run_stage "${EXP_B}/t1" \
  --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t1_train \
  --epochs 41 \
  --uod_start_epoch 12 \
  --exemplar_replay_selection \
  --exemplar_replay_max_length 850 \
  --exemplar_replay_cur_file learned_owod_t1_ft.txt \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t2" \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t2_train \
  --epochs 51 \
  --uod_start_epoch 46 \
  --freeze_prob_model \
  --exemplar_replay_selection \
  --exemplar_replay_max_length 1743 \
  --exemplar_replay_prev_file learned_owod_t1_ft.txt \
  --exemplar_replay_cur_file learned_owod_t2_ft.txt \
  --resume "${EXP_B}/t1/train/checkpoints/checkpoint_latest.pth" \
  --lr 2e-5 \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t2_ft" \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH3/learned_owod_t2_ft" \
  --epochs 111 \
  --lr_drop 40 \
  --resume "${EXP_B}/t2/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t3" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t3_train \
  --epochs 121 \
  --uod_start_epoch 116 \
  --freeze_prob_model \
  --exemplar_replay_selection \
  --exemplar_replay_max_length 2361 \
  --exemplar_replay_prev_file learned_owod_t2_ft.txt \
  --exemplar_replay_cur_file learned_owod_t3_ft.txt \
  --resume "${EXP_B}/t2_ft/train/checkpoints/checkpoint_latest.pth" \
  --lr 2e-5 \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t3_ft" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH3/learned_owod_t3_ft" \
  --epochs 181 \
  --lr_drop 35 \
  --resume "${EXP_B}/t3/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t4" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t4_train \
  --epochs 191 \
  --uod_start_epoch 186 \
  --freeze_prob_model \
  --exemplar_replay_selection \
  --exemplar_replay_max_length 2749 \
  --exemplar_replay_prev_file learned_owod_t3_ft.txt \
  --exemplar_replay_cur_file learned_owod_t4_ft.txt \
  --num_inst_per_class 40 \
  --resume "${EXP_B}/t3_ft/train/checkpoints/checkpoint_latest.pth" \
  --lr 2e-5 \
  "${CH3_B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t4_ft" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH3/learned_owod_t4_ft" \
  --epochs 261 \
  --lr_drop 50 \
  --resume "${EXP_B}/t4/train/checkpoints/checkpoint_latest.pth" \
  "${CH3_B_ARGS[@]}"

echo "All CH3 ablations on M-OWODB completed."
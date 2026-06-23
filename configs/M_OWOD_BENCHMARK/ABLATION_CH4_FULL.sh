#!/usr/bin/env bash
set -euo pipefail
set -x

BASE_ROOT="/mnt/data/kky/output/PROB/exps/MOWODB/ABLATION_FULL"

COMMON_ARGS=(
  --dataset TOWOD
  --test_set owod_all_task_test
  --model_type uod
  --with_box_refine
  --exemplar_replay_dir "UOD_ABL_CH4"
  --viz
)

# 基础 CH4 参数（共用）
CH4_BASE=(
  --uod_enable_unknown
  --uod_enable_pseudo
  --uod_enable_batch_dynamic
  --uod_enable_cls_soft_attn
  --unk_loss_coef 8e-4
  --uod_pseudo_obj_loss_coef 1.5
  --uod_pseudo_unk_loss_coef 0
  --uod_cls_soft_attn_alpha 0.5
  --uod_cls_soft_attn_min 0.25
  --uod_start_epoch 12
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

# ------------------------------------------------------------
# 消融 A：ODQE only
# ------------------------------------------------------------
EXP_A="${BASE_ROOT}/ABL_CH4_A_ODQE"
echo ">>> Running CH4 Ablation A (ODQE) on full 4 tasks"
A_ARGS=("${CH4_BASE[@]}" --uod_enable_odqe)

# run_stage "${EXP_A}/t1" \
#   --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
#   --train_set owod_t1_train --epochs 41 --exemplar_replay_selection \
#   --exemplar_replay_max_length 850 --exemplar_replay_cur_file learned_owod_t1_ft.txt \
#   "${A_ARGS[@]}"
# sleep 5

run_stage "${EXP_A}/t2" \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 --uod_start_epoch 46\
  --train_set owod_t2_train --epochs 51 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 1743 \
  --exemplar_replay_prev_file learned_owod_t1_ft.txt \
  --exemplar_replay_cur_file learned_owod_t2_ft.txt \
  --resume "${EXP_A}/t1/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t2_ft" \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 --uod_start_epoch 116\
  --train_set "UOD_ABL_CH4/learned_owod_t2_ft" --epochs 111 --lr_drop 40 \
  --resume "${EXP_A}/t2/train/checkpoints/checkpoint_latest.pth" \
  "${A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t3" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t3_train --epochs 121 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 2361 \
  --exemplar_replay_prev_file learned_owod_t2_ft.txt \
  --exemplar_replay_cur_file learned_owod_t3_ft.txt \
  --resume "${EXP_A}/t2_ft/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t3_ft" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH4/learned_owod_t3_ft" --epochs 181 --lr_drop 35 \
  --resume "${EXP_A}/t3/train/checkpoints/checkpoint_latest.pth" \
  "${A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t4" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 --uod_start_epoch 186\
  --train_set owod_t4_train --epochs 191 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 2749 \
  --exemplar_replay_prev_file learned_owod_t3_ft.txt \
  --exemplar_replay_cur_file learned_owod_t4_ft.txt --num_inst_per_class 40 \
  --resume "${EXP_A}/t3_ft/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${A_ARGS[@]}"
sleep 5

run_stage "${EXP_A}/t4_ft" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH4/learned_owod_t4_ft" --epochs 261 --lr_drop 50 \
  --resume "${EXP_A}/t4/train/checkpoints/checkpoint_latest.pth" \
  "${A_ARGS[@]}"
sleep 10

# ------------------------------------------------------------
# 消融 B：Decorr only
# ------------------------------------------------------------
EXP_B="${BASE_ROOT}/ABL_CH4_B_Decorr"
echo ">>> Running CH4 Ablation B (Decorr) on full 4 tasks"
B_ARGS=("${CH4_BASE[@]}" --uod_enable_decorr)

run_stage "${EXP_B}/t1" \
  --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t1_train --epochs 41 --exemplar_replay_selection \
  --exemplar_replay_max_length 850 --exemplar_replay_cur_file learned_owod_t1_ft.txt \
  "${B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t2" \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 --uod_start_epoch 46\
  --train_set owod_t2_train --epochs 51 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 1743 \
  --exemplar_replay_prev_file learned_owod_t1_ft.txt \
  --exemplar_replay_cur_file learned_owod_t2_ft.txt \
  --resume "${EXP_B}/t1/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t2_ft" \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20\
  --train_set "UOD_ABL_CH4/learned_owod_t2_ft" --epochs 111 --lr_drop 40 \
  --resume "${EXP_B}/t2/train/checkpoints/checkpoint_latest.pth" \
  "${B_ARGS[@]}"
sleep 5


run_stage "${EXP_B}/t3" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 --uod_start_epoch 116\
  --train_set owod_t3_train --epochs 121 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 2361 \
  --exemplar_replay_prev_file learned_owod_t2_ft.txt \
  --exemplar_replay_cur_file learned_owod_t3_ft.txt \
  --resume "${EXP_B}/t2_ft/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t3_ft" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH4/learned_owod_t3_ft" --epochs 181 --lr_drop 35 \
  --resume "${EXP_B}/t3/train/checkpoints/checkpoint_latest.pth" \
  "${B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t4" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 --uod_start_epoch 186\
  --train_set owod_t4_train --epochs 191 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 2749 \
  --exemplar_replay_prev_file learned_owod_t3_ft.txt \
  --exemplar_replay_cur_file learned_owod_t4_ft.txt --num_inst_per_class 40 \
  --resume "${EXP_B}/t3_ft/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${B_ARGS[@]}"
sleep 5

run_stage "${EXP_B}/t4_ft" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH4/learned_owod_t4_ft" --epochs 261 --lr_drop 50 \
  --resume "${EXP_B}/t4/train/checkpoints/checkpoint_latest.pth" \
  "${B_ARGS[@]}"
sleep 10

# ------------------------------------------------------------
# 消融 C：ODQE + Decorr
# ------------------------------------------------------------
EXP_C="${BASE_ROOT}/ABL_CH4_C_ODQE_Decorr"
echo ">>> Running CH4 Ablation C (ODQE + Decorr) on full 4 tasks"
C_ARGS=("${CH4_BASE[@]}" --uod_enable_odqe --uod_enable_decorr)

run_stage "${EXP_C}/t1" \
  --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
  --train_set owod_t1_train --epochs 41 --exemplar_replay_selection \
  --exemplar_replay_max_length 850 --exemplar_replay_cur_file learned_owod_t1_ft.txt \
  "${C_ARGS[@]}"
sleep 5

run_stage "${EXP_C}/t2" \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 --uod_start_epoch 46\
  --train_set owod_t2_train --epochs 51 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 1743 \
  --exemplar_replay_prev_file learned_owod_t1_ft.txt \
  --exemplar_replay_cur_file learned_owod_t2_ft.txt \
  --resume "${EXP_C}/t1/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${C_ARGS[@]}"
sleep 5

run_stage "${EXP_C}/t2_ft" \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20\
  --train_set "UOD_ABL_CH4/learned_owod_t2_ft" --epochs 111 --lr_drop 40 \
  --resume "${EXP_C}/t2/train/checkpoints/checkpoint_latest.pth" \
  "${C_ARGS[@]}"
sleep 5

run_stage "${EXP_C}/t3" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 --uod_start_epoch 116\
  --train_set owod_t3_train --epochs 121 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 2361 \
  --exemplar_replay_prev_file learned_owod_t2_ft.txt \
  --exemplar_replay_cur_file learned_owod_t3_ft.txt \
  --resume "${EXP_C}/t2_ft/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${C_ARGS[@]}"
sleep 5

run_stage "${EXP_C}/t3_ft" \
  --PREV_INTRODUCED_CLS 40 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH4/learned_owod_t3_ft" --epochs 181 --lr_drop 35 \
  --resume "${EXP_C}/t3/train/checkpoints/checkpoint_latest.pth" \
  "${C_ARGS[@]}"
sleep 5

run_stage "${EXP_C}/t4" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 --uod_start_epoch 186\
  --train_set owod_t4_train --epochs 191 --freeze_prob_model \
  --exemplar_replay_selection --exemplar_replay_max_length 2749 \
  --exemplar_replay_prev_file learned_owod_t3_ft.txt \
  --exemplar_replay_cur_file learned_owod_t4_ft.txt --num_inst_per_class 40 \
  --resume "${EXP_C}/t3_ft/train/checkpoints/checkpoint_latest.pth" --lr 2e-5 \
  "${C_ARGS[@]}"
sleep 5

run_stage "${EXP_C}/t4_ft" \
  --PREV_INTRODUCED_CLS 60 --CUR_INTRODUCED_CLS 20 \
  --train_set "UOD_ABL_CH4/learned_owod_t4_ft" --epochs 261 --lr_drop 50 \
  --resume "${EXP_C}/t4/train/checkpoints/checkpoint_latest.pth" \
  "${C_ARGS[@]}"
sleep 10

echo "All CH4 ablations on M-OWODB completed."
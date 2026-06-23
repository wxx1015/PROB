#!/usr/bin/env bash
set -euo pipefail
set -x

export CUDA_VISIBLE_DEVICES=0,1,2,3

# usage() {
#   echo "Usage:  [-- extra args passed to main_open_world.py]"
#   echo "  OUTPUT_ROOT: 根输出目录，结果将写入 OUTPUT_ROOT/<scale>/<subdir>"
#   echo "  额外参数会原样传给 main_open_world.py（例如 --with_box_refine 等）。"
#   exit 1
# }

# if [[ $# -lt 1 ]]; then
#   usage
# fi

OUTPUT_ROOT="/mnt/data/kky/output/PROB/exps/OUTPUTS/CH4"

EXTRA_ARGS=("$@")


SCALES=(5 10 15 20)

WEIGHTS=(
"/mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH4_FULL/t1,MOWODB/UOD_CH4_FULL_t1"
"/mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH4_FULL/t2_ft,MOWODB/UOD_CH4_FULL_t2_ft"
"/mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH4_FULL/t3_ft,MOWODB/UOD_CH4_FULL_t3_ft"
"/mnt/data/kky/output/PROB/exps/MOWODB/UOD_CH4_FULL/t4_ft,MOWODB/UOD_CH4_FULL_t4_ft"
"/mnt/data/kky/output/PROB/exps/MOWODB/UOD_ABL_T1_CH4_ON_CH3_O4_03/C4_1_CH3Best_ODQE,MOWODB/UOD_CH4_C4_1"
"/mnt/data/kky/output/PROB/exps/MOWODB/UOD_ABL_T1_CH4_ON_CH3_O4_03/C4_2_CH3Best_Decorr,MOWODB/UOD_CH4_C4_2"
"/mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH4_FULL/t1/train/checkpoints,SOWODB/UOD_CH4_FULL_t1"
"/mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH4_FULL/t2_ft/train/checkpoints,SOWODB/UOD_CH4_FULL_t2_ft"
"/mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH4_FULL/t3_ft/train/checkpoints,SOWODB/UOD_CH4_FULL_t3_ft"
"/mnt/data/kky/output/PROB/exps/SOWODB/UOD_CH4_FULL/t4_ft/train/checkpoints,SOWODB/UOD_CH4_FULL_t4_ft"
"/mnt/data/kky/output/PROB/exps/SOWODB/UOD_ABL_T1_CH4/C4_1_ODQE/train/checkpoints,SOWODB/UOD_CH4_C4_1"
"/mnt/data/kky/output/PROB/exps/SOWODB/UOD_ABL_T1_CH4/C4_2_Decorr/train/checkpoints,SOWODB/UOD_CH4_C4_2"
)

mkdir -p "$OUTPUT_ROOT"

for item in "${WEIGHTS[@]}"; do
  [[ -z "$item" || "${item:0:1}" == "#" ]] && continue
  weight_path="${item%%,*}"
  subdir="${item#*,}"
  weight_path=$(echo "$weight_path" | xargs)
  subdir=$(echo "$subdir" | xargs)

  if [[ -z "$weight_path" || -z "$subdir" ]]; then
    echo "Skipping malformed entry: $item" >&2
    continue
  fi
  # Determine list of .pth files to evaluate: support directory or single file
  if [[ -d "$weight_path" ]]; then
    mapfile -t PTH_FILES < <(find "$weight_path" -maxdepth 1 -type f -name '*.pth' | sort)
    if [[ ${#PTH_FILES[@]} -eq 0 ]]; then
      echo "No .pth files found in directory: $weight_path" >&2
      continue
    fi
  elif [[ -f "$weight_path" ]]; then
    PTH_FILES=("$weight_path")
  else
    echo "Checkpoint path not found or not a file/dir: $weight_path" >&2
    continue
  fi

  for pth_file in "${PTH_FILES[@]}"; do
    if [[ ! -f "$pth_file" ]]; then
      echo "Checkpoint file not found: $pth_file" >&2
      continue
    fi

    prev_cur=$(python - "$pth_file" - <<'PY'
import sys
import torch
path = sys.argv[1]
ckpt = torch.load(path, map_location='cpu')
args = ckpt.get('args', None)
prev = None
cur = None
if args is not None:
    if isinstance(args, dict):
        prev = args.get('PREV_INTRODUCED_CLS')
        cur = args.get('CUR_INTRODUCED_CLS')
    else:
        prev = getattr(args, 'PREV_INTRODUCED_CLS', None)
        cur = getattr(args, 'CUR_INTRODUCED_CLS', None)
# fallback to top-level keys
if prev is None or cur is None:
    sys.stderr.write('Failed to find PREV_INTRODUCED_CLS/CUR_INTRODUCED_CLS in checkpoint\n')
    sys.exit(2)
print(f"{prev} {cur}")
PY
    ) || {
      echo "Failed to extract PREV/CUR from $pth_file, skipping." >&2
      continue
    }

    read -r PREV_INTRODUCED_CLS CUR_INTRODUCED_CLS <<< "$prev_cur"
    echo "Checkpoint: $pth_file | PREV=$PREV_INTRODUCED_CLS CUR=$CUR_INTRODUCED_CLS"

    pth_basename=$(basename "$pth_file" .pth)
    for scale in "${SCALES[@]}"; do
      target_subdir="$subdir/$pth_basename"
      out_dir="$OUTPUT_ROOT/$scale/$target_subdir"
      mkdir -p "$out_dir"

      echo "Running eval: checkpoint=$pth_file scale=$scale out_dir=$out_dir"

      torchrun --standalone --nnodes=1 --nproc-per-node=gpu \
        "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/main_open_world.py" \
        --output_dir "$out_dir" \
        --eval_checkpoint "$pth_file" \
        --PREV_INTRODUCED_CLS "$PREV_INTRODUCED_CLS" \
        --CUR_INTRODUCED_CLS "$CUR_INTRODUCED_CLS" \
        --eval \
        --model_type uod \
        --with_box_refine \
        --eval_batch_size 15 \
        --uod_postprocess_unknown_scale "$scale" \
        "${EXTRA_ARGS[@]}"

    done
  done

done

echo "All done. Results under: $OUTPUT_ROOT" 

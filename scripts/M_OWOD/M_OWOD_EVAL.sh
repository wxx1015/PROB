#!/usr/bin/env bash

set -euo pipefail

export CUDA_VISIBLE_DEVICES=1,2,3,4

# CH3_CONFIG_PATH="configs/EVAL/M_OWODB/CH3_EVAL.sh"
# source "${CH3_CONFIG_PATH}"

CH4_CONFIG_PATH="configs/M_OWOD_BENCHMARK/EVAL_CH4.sh"
source "${CH4_CONFIG_PATH}"


run_eval_pipeline

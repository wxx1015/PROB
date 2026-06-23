#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,2,3

# bash configs/M_OWOD_BENCHMARK/ABLATION_CH3_FULL.sh

# sleep 5

bash configs/M_OWOD_BENCHMARK/ABLATION_CH4_FULL.sh

sleep 5

bash  configs/S_OWOD_BENCHMARK/ABLATION_CH3_FULL.sh

sleep 5

bash configs/S_OWOD_BENCHMARK/ABLATION_CH4_FULL.sh
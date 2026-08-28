#!/bin/bash
# Ground the generated titles against the item corpus and report Recall/NDCG@{5,10,20,50}.
#
#   sh evaluate.sh <result_file> <gpu_id> [dataset] [base_model]
#
# <result_file> is the basename (no .json) of a file written by inference_ddp.py
# into ../../results/. Metrics land in ./results/<result_file>.json.

RES_FILE=$1
GPU_ID=${2:-0}
DATASET=${3:-ml-1m}
BASE_MODEL=${4:-meta-llama/Llama-3.1-8B}

CUDA_VISIBLE_DEVICES=$GPU_ID python -u evaluate.py \
    --filename="$RES_FILE" \
    --dataset="$DATASET" \
    --base_model="$BASE_MODEL"

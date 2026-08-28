#!/bin/bash
# Data pruning: surrogate training -> influence score -> effort score -> coverage-enhanced selection.
#
#   sh prune.sh <data_name> <surrogate_model> <lamda> <group_number> <log_name> <gpu_id> [base_model] [n_fewshot]
#
# Examples
#   sh prune.sh ml-1m SASRec 1.0 50 log 0 meta-llama/Llama-3.1-8B 1024
#   sh prune.sh games SASRec 0.3 50 log 0
#
# The effort score needs the full-data prompt file built by gen_fewshot.py; see
# ../finetune/data/gen_fewshot.sh. Pass --train_data_path to prune.py to point
# somewhere other than ../finetune/data/<data_name>/train/train-<n_users>.json.

DATA_NAME=${1:-ml-1m}
MODEL_NAME=${2:-SASRec}
LAMDA=${3:-1.0}
GROUP_NUMBER=${4:-50}
LOG_NAME=${5:-log}
GPU_ID=${6:-0}
BASE_MODEL=${7:-meta-llama/Llama-3.1-8B}
N_FEWSHOT=${8:-1024}

# set before python starts: the CUDA context is created on the first torch.cuda call
export CUDA_VISIBLE_DEVICES=$GPU_ID

python -u prune.py \
    --data_name="$DATA_NAME" \
    --model_name="$MODEL_NAME" \
    --lamda="$LAMDA" \
    --k="$GROUP_NUMBER" \
    --log_name="$LOG_NAME" \
    --gpu_id="$GPU_ID" \
    --base_model="$BASE_MODEL" \
    --n_fewshot="$N_FEWSHOT"

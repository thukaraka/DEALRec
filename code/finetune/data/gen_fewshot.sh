#!/bin/bash
# Build the BIGRec-style prompt files for a dataset.
#
#   sh gen_fewshot.sh <dataset> <n_fewshot> [base_model] [cutoff_len]
#
# Writes three files:
#   <dataset>/train/train-<n_fewshot>.json   few-shot training prompts
#   <dataset>/valid/valid-<n_fewshot>.json   matching validation prompts
#   <dataset>/test/test.json                 every user, used by inference_ddp.py
#
# The train/valid splits are drawn from ../../prune/selected/<dataset>_<n_fewshot>.pt,
# so run the pruning stage first. Passing the full number of users as <n_fewshot>
# instead builds the full-data prompt file the effort score is computed over.

DATASET=${1:-ml-1m}
N_FEWSHOT=${2:-1024}
BASE_MODEL=${3:-meta-llama/Llama-3.1-8B}
CUTOFF_LEN=${4:-512}
SEED=2023

for SPLIT in train valid test
do
    python -u gen_fewshot.py \
        --seed=$SEED \
        --n_sample="$N_FEWSHOT" \
        --dataset="$DATASET" \
        --output_dir=$SPLIT \
        --base_model="$BASE_MODEL" \
        --cutoff_len="$CUTOFF_LEN"
done

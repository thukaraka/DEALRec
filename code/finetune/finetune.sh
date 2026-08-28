#!/bin/bash
# Few-shot fine-tuning of BIGRec on the samples DEALRec selected, then generation
# and evaluation.
#
#   sh finetune.sh <dataset> [base_model] [n_fewshot] [n_gpu]
#
# Examples
#   sh finetune.sh ml-1m meta-llama/Llama-3.1-8B 1024 4
#   sh finetune.sh games /path/to/llama-7b-hf 1024 4
#
# Run the pruning stage first so that ../prune/selected/<dataset>_<n_fewshot>.pt exists.

set -e

DATASET=${1:-ml-1m}
BASE_MODEL=${2:-meta-llama/Llama-3.1-8B}
FEWSHOT=${3:-1024}
N_GPU=${4:-4}

GPUS=$(seq -s, 0 $((N_GPU - 1)))
CUTOFF_LEN=512

# accelerate config  # uncomment to (re)configure accelerate interactively

# generate data for LLM-based recommender models (BIGRec)
cd data/
sh gen_fewshot.sh "$DATASET" "$FEWSHOT" "$BASE_MODEL" "$CUTOFF_LEN"
cd ../

for seed in 2023
do
    for sample in $FEWSHOT
    do  
        # few-shot fine-tuning
        echo "seed: $seed"
        CUDA_VISIBLE_DEVICES=$GPUS accelerate launch finetune.py \
            --base_model "$BASE_MODEL" \
            --train_data_path ./data/${DATASET}/train/train-${sample}.json \
            --val_data_path ./data/${DATASET}/valid/valid-${sample}.json \
            --output_dir ./model/${DATASET}/${seed}_${sample} \
            --batch_size 128 \
            --micro_batch_size 8 \
            --num_epochs 50 \
            --learning_rate 1e-4 \
            --cutoff_len $CUTOFF_LEN \
            --lora_r 8 \
            --lora_alpha 16 \
            --lora_dropout 0.05 \
            --lora_target_modules '[q_proj,v_proj]' \
            --train_on_inputs \
            --group_by_length \
            --load_in_8bit True \
            --dtype auto \
            --attn_implementation sdpa \
            --seed $seed \
            --sample $sample
        
        # generate
        mkdir -p ./results/${DATASET}
        CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node=$N_GPU --master_port=16253 inference_ddp.py \
            --base_model "$BASE_MODEL" \
            --lora_weights ./model/${DATASET}/${seed}_${sample} \
            --dataset ${DATASET} \
            --result_json_data ./results/${DATASET}/${seed}_${sample}.json

        # evaluate
        cd data/
        echo "current work directory: $(pwd)"
        sh evaluate.sh ${DATASET}/${seed}_${sample} 0 ${DATASET} "$BASE_MODEL"
        cd ../
    done
done

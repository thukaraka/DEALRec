# Data-efficient Fine-tuning for LLM-based Recommendation
:bulb: This is the pytorch implementation of our paper 
> [Data-efficient Fine-tuning for LLM-based Recommendation](https://arxiv.org/pdf/2401.17197)

> [Xinyu Lin](https://scholar.google.com/citations?view_op=list_works&hl=en&hl=en&user=0O_bs3UAAAAJ&sortby=pubdate), [Wenjie Wang](https://wenjiewwj.github.io/), [Yongqi Li](https://liyongqi67.github.io/), [Shuo Yang](https://shuoyang-1998.github.io/), [Fuli Feng](https://fulifeng.github.io/), [Yinwei Wei](https://weiyinwei.github.io/), [Tat-Seng Chua](https://www.chuatatseng.com/)

## Environment

There are two supported environments.

**Llama 3.1 8B (recommended, and what MovieLens-1M is set up for)**
```
conda create -n dealrec-llama31 python=3.10 -y && conda activate dealrec-llama31
pip install -r requirements-llama31.txt
```

**LLaMA-1 7B (the original paper environment)**
```
conda env create -f DEALRec.yaml
```

The two are not interchangeable: `DEALRec.yaml` pins `transformers==4.32`, which
predates Llama 3.x support -- it cannot read Llama 3.1's `rope_scaling`
(`{"rope_type": "llama3"}`) or its 128k-vocab fast tokenizer. Use
`DEALRec.yaml` only to reproduce the published Games/Book/MicroLens numbers.

**Potential issue for peft installation** (LLaMA-1 environment only): Please check your peft version after environment installation. If it is not properly installed, you may run the following commands (refer to [Issue](https://github.com/tloen/alpaca-lora/issues/293) for details)
```
pip uninstall peft -y
pip install git+https://github.com/huggingface/peft.git@e536616888d51b453ed354a6f1e243fecb02ea08
```

## Usage

### Data
The experimental data are in './data' folder, including Games, MicroLens-50K, and Book. 

#### MovieLens-1M
ML-1M is not shipped in this repository -- download it and convert it into the
same layout with `data/prepare_ml1m.py`:
```
cd ./data/
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip ml-1m.zip
python -u prepare_ml1m.py --raw_dir=./ml-1m --output_dir=./ml-1m
```
This writes the same files the shipped datasets have (`training_dict.npy`,
`sequential_train.txt`, `title_maps.npy`, ...) into `./data/ml-1m/`. Defaults:
ratings >= 4 count as positive interactions, 5-core filtering, and a
leave-one-out split (last interaction -> test, second-to-last -> validation).
`--max_seq_len` (default 50) caps the training history; keep it aligned with
`--max_seq_length` of the surrogate model, and note that longer histories make
the LLM prompts slower to build. Run `python prepare_ml1m.py --help` for the
full list of knobs.

### :red_circle: Pruning
The code for data pruning, including the score calculation and the coverage-enhanced sample selection is in './code/prune/'.
You can prune the data by running
```
python -u prune.py --data_name=$1 --model_name=$2 --lamda=$3 --k=$4 --log_name=$5 --gpu_id=$6
``` 
or use prune.sh
```
sh prune.sh <data_name> <surrogate_model_name> <lamda> <group_number> <log_name> <gpu_id> [base_model] [n_fewshot]
```
- The selected samples' indices will be saved in './code/prune/selected/' folder.
- The explanation of hyper-parameters can be found in './code/prune/utils.py'. 
- The default hyper-parameter settings are detailed in './code/prune/hyper-parameters.txt'.
- The **effort score** needs the full-data prompt file, so build it before pruning
  (see the walkthrough below). `prune.py` finds it automatically at
  `code/finetune/data/<data_name>/train/train-<n_users>.json`; pass
  `--train_data_path` to point somewhere else.

:star2: The surrogate model implemented here is SASRec. But it is highlighted that DEALRec is applicable to any other surrogate models, e.g., DCRec (refer to Section 4.3.2).

### :large_blue_circle: Few-shot Fine-tuning
Fine-tune LLM-based recommender model ([BIGRec](https://github.com/SAI990323/Grounding4Rec)) with few-shot samples obtained from pruning process.
The code for fine-tuning is in 'code/finetune/'. 
Fine-tune BIGRec with few-shot samples and get the results by running
```
sh finetune.sh <data_name> [base_model] [n_fewshot] [n_gpu]
```
This builds the prompt files, fine-tunes the LoRA adapter, generates with
`inference_ddp.py` and evaluates -- all in one go.

### :white_circle: Examples
1. Prune the data on Games
```
cd ./code/prune/
sh prune.sh games SASRec 0.3 50 log 0
```
2. Fine-tune BIGRec with few-shot samples (set at 1024 by default).
```
cd ./code/finetune/
sh finetune.sh games
```

### :movie_camera: Walkthrough: MovieLens-1M with Llama 3.1 8B

Llama 3.1 is a gated model -- accept the licence on the
[model page](https://huggingface.co/meta-llama/Llama-3.1-8B) and
`huggingface-cli login` first, or pass a local path as `<base_model>`.

Use the **base** model (`meta-llama/Llama-3.1-8B`), not `-Instruct`: BIGRec
fine-tunes on plain Alpaca-style completions with no chat template.

```
BASE_MODEL=meta-llama/Llama-3.1-8B

# 0. build the ML-1M files (see "Data" above)
cd ./data/
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip && unzip ml-1m.zip
python -u prepare_ml1m.py --raw_dir=./ml-1m --output_dir=./ml-1m
N_USERS=$(wc -l < ./ml-1m/sequential_train.txt)   # printed by prepare_ml1m.py too

# 1. build the full-data prompt file the effort score is computed over
cd ../code/finetune/data/
sh gen_fewshot.sh ml-1m $N_USERS $BASE_MODEL

# 2. prune: surrogate training -> influence + effort scores -> coverage-enhanced selection
cd ../../prune/
sh prune.sh ml-1m SASRec 1.0 50 log 0 $BASE_MODEL 1024
# -> ./selected/ml-1m_1024.pt

# 3. few-shot fine-tune, generate and evaluate
cd ../finetune/
sh finetune.sh ml-1m $BASE_MODEL 1024 4
```

Results land in `code/finetune/results/ml-1m/<seed>_<n_fewshot>.json`
(generations) and `code/finetune/data/results/ml-1m/<seed>_<n_fewshot>.json`
(Recall/NDCG@{5,10,20,50}).

**Memory.** Step 2 loads the backbone in int8 and takes a *per-sample* backward
pass over the full training set, so it is the slowest stage; `--load_in_4bit`
roughly halves its memory. Step 3 defaults to 4 GPUs, `micro_batch_size 8`; drop
to `--micro_batch_size 4` or add `--gradient_checkpointing True` if you run out.

**Other backbones.** Nothing in the pipeline is Llama-specific any more -- it
loads through `AutoModelForCausalLM`, so Qwen, Mistral and LLaMA-1/2 checkpoints
work by changing `<base_model>`.

### Evaluation
The codes and running scripts for evaluation are in 'code/finetune/data/' folder. You should first run **inference_ddp.py** to save the generation results from BIGRec, then evaluate the results via **evaluate.sh**.
```
sh evaluate.sh <result_file> <gpu_id> [dataset] [base_model]
```
Evaluation follows BIGRec's grounding step: the generated text and every item
title are embedded with the *base* model, and each generation is matched to its
nearest item title.

### Notes on the Llama 3.1 port

The scripts were originally written against LLaMA-1 7B and `transformers==4.32`.
The changes needed to run a modern backbone, all of which are backwards
compatible with LLaMA-1/2:

- **Auto classes.** `LlamaTokenizer`/`LlamaForCausalLM` are replaced by
  `AutoTokenizer`/`AutoModelForCausalLM` (`code/llm_compat.py`). The
  sentencepiece-based `LlamaTokenizer` cannot read Llama 3.1's 128k-vocab
  `tokenizer.json`.
- **Special tokens.** The hardcoded `pad/bos/eos = 0/1/2` (from the
  `decapoda-research` LLaMA-1 export) is gone. In Llama 3.1 id 0 is `!`, so
  padding with it fed exclamation marks into every prompt. Padding now uses
  `<|finetune_right_pad_id|>` when the checkpoint provides it.
- **Padding side.** Training and scoring now pad on the **right**. A
  decoder-only model reads its RoPE positions off the position in the tensor, so
  the inherited alpaca-lora `padding_side="left"` shifted every token of a padded
  sample. Inference still pads left, which is where left padding belongs.
- **Quantisation.** `load_in_8bit=True` goes through `BitsAndBytesConfig`, and
  `prepare_model_for_int8_training` through `prepare_model_for_kbit_training`.
- **Precision.** Training defaults to bfloat16 on GPUs that support it; Llama 3.1
  overflows in float16.
- **Attention.** `--attn_implementation {eager,sdpa,flash_attention_2}` replaces
  the fastchat LLaMA-2 flash-attention monkey patch, which was applied only when
  the GPU happened to be named `NVIDIA RTX A5000`.
- **Effort score.** `code/prune/effort_util.py` used to vendor
  `transformers==4.32`'s `Trainer._inner_training_loop` and `LlamaModel.forward`
  (~1100 lines). Those internals no longer exist, so the per-sample gradient is
  now computed directly from the logits: same quantity, no `Trainer` internals,
  works with any causal LM. The layer it differentiates is read from the config
  instead of being hardcoded to `layers.31`.
- **Adapter saving.** The alpaca-lora `model.state_dict` monkey-patch was
  removed. It was needed for `peft==0.3.0.dev0`; on peft >= 0.4 it makes
  `save_pretrained()` filter out every LoRA weight, so fine-tuning finished with
  an empty adapter file.
- **torch.compile.** Dropped in both training and inference: it rewrites the
  module tree and broke adapter saving.

Bugs fixed along the way, independent of the backbone:

- `gen_fewshot.sh` only built the *train* split, while `finetune.sh` expects a
  `valid-<n>.json` and `inference_ddp.py` a `test.json`. It now builds all three,
  and the test split lands in `<dataset>/test/` instead of `<dataset>/valid/`.
- `prune.py` saved its output using `args.data`, which does not exist
  (`AttributeError` after the whole pruning run had completed) -- now
  `args.data_name`, and `selected/` is created if missing.
- `evaluate.py` read generations from `../../results/`, one level above where
  `inference_ddp.py` writes them.
- The surrogate checkpoint was saved as a pickled `nn.Module`, which
  `torch.load` refuses to read under torch >= 2.6's `weights_only=True` default.
  It is saved as a state dict now, with a fallback for existing checkpoints.
- `finetune.py` iterated `--train_data_path` character by character when `fire`
  passed it a single path as a `str`.
- The prompt-truncation loop in `gen_fewshot.py` raised `IndexError` instead of
  stopping once a single interaction was left.
- `surrogate.py` set `CUDA_VISIBLE_DEVICES` after `set_seed()` had already
  initialised the CUDA context, so `--gpu_id` had no effect.

## Citation
If you find our work is useful for your research, please consider citing: 
```
@inproceedings{lin2024data,
  title={Data-efficient Fine-tuning for LLM-based Recommendation},
  author={Lin, Xinyu and Wang, Wenjie and Li, Yongqi and Yang, Shuo and Feng, Fuli and Wei, Yinwei and Chua, Tat-Seng},
  booktitle={SIGIR},
  pages={365--374},
  year={2024}
}
```

## License

NUS © [NExT++](https://www.nextcenter.org/)
import os
import sys

import torch
import transformers
from datasets import concatenate_datasets, load_dataset
from peft import LoraConfig, get_peft_model

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm_compat import (  # noqa: E402
    align_special_tokens,
    load_causal_lm,
    load_tokenizer,
    prepare_for_kbit_training,
)

from effort_util import EffortScorer  # noqa: E402


def generate_prompt(data_point):
    # sorry about the formatting disaster gotta move fast
    if data_point["input"]:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
{data_point["instruction"]}

### Input:
{data_point["input"]}

### Response:
{data_point["output"]}"""


def get_effort_score(args):

    base_model = args.base_model
    train_data_path = args.train_data_path
    cutoff_len = args.cutoff_len
    lora_r = args.lora_r
    lora_alpha = args.lora_alpha
    lora_dropout = args.lora_dropout
    lora_target_modules = [_.strip() for _ in args.lora_target_modules.split(",")]
    resume_from_checkpoint = args.resume_from_checkpoint

    assert base_model, "Please specify --base_model, e.g. --base_model='meta-llama/Llama-3.1-8B'"

    os.environ["WANDB_DISABLED"] = "true"

    device_map = "auto"
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}

    model = load_causal_lm(
        base_model,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        dtype=args.dtype,
        device_map=device_map,
        attn_implementation=args.attn_implementation,
    )
    # right padding, unlike the alpaca-lora original: a decoder-only model derives
    # its RoPE positions from the position in the tensor, so left padding shifts every
    # token of a padded sample and makes the score depend on the batch composition.
    # Left padding is only needed for batched *generation* (see inference_ddp.py).
    tokenizer = load_tokenizer(base_model, padding_side="right")
    align_special_tokens(model, tokenizer)

    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding=False,
            return_tensors=None,
        )
        if (
            result["input_ids"][-1] != tokenizer.eos_token_id
            and len(result["input_ids"]) < cutoff_len
            and add_eos_token
        ):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)

        result["labels"] = result["input_ids"].copy()

        return result

    def generate_and_tokenize_prompt(data_point):
        return tokenize(generate_prompt(data_point))

    if args.load_in_8bit or args.load_in_4bit:
        # gradient checkpointing would drop the activations the per-sample
        # backward pass needs, so it stays off here
        model = prepare_for_kbit_training(model, use_gradient_checkpointing=False)

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)

    # prepare training samples
    if train_data_path.endswith(".json"):
        train_data_list = [load_dataset("json", data_files=train_data_path)]
    else:
        train_data_list = [load_dataset(train_data_path)]

    for i in range(len(train_data_list)):
        train_data_list[i] = train_data_list[i].map(lambda x: generate_and_tokenize_prompt(x))

    train_data = concatenate_datasets([_["train"] for _ in train_data_list])
    train_data = train_data.remove_columns(
        [c for c in train_data.column_names if c not in ("input_ids", "attention_mask", "labels")]
    )
    print(f"** {len(train_data)} training samples to score")

    if resume_from_checkpoint:
        model = load_lora_checkpoint(model, resume_from_checkpoint)

    model.config.use_cache = False

    # calculate effort score for each sample
    scorer = EffortScorer(
        model,
        train_data,
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        batch_size=args.effort_batch_size,
        layer_idx=args.grad_layer,
        target_module=args.grad_module,
    )
    # freeze all layers except for the last layer of LoRA
    scorer.freeze_layers()

    all_gradients = scorer.sample_gradients()
    effort_scores = torch.norm(all_gradients, dim=1)

    return effort_scores.cpu()


def load_lora_checkpoint(model, resume_from_checkpoint):
    """Warm-start from an existing LoRA adapter, when one is available.

    The paper warm-starts from `alpaca-lora-7B`. There is no equivalent public
    adapter for Llama 3.1 8B, so this is optional -- leave
    `--resume_from_checkpoint` empty to score with a freshly initialised
    adapter, which is the setting the ML-1M defaults assume.
    """
    from peft import set_peft_model_state_dict

    candidates = [
        os.path.join(resume_from_checkpoint, "adapter_model.safetensors"),
        os.path.join(resume_from_checkpoint, "adapter_model.bin"),
        os.path.join(resume_from_checkpoint, "pytorch_model.bin"),
    ]
    checkpoint_name = next((c for c in candidates if os.path.exists(c)), None)
    if checkpoint_name is None:
        print(f"Checkpoint not found under {resume_from_checkpoint}, "
              f"scoring with a freshly initialised adapter")
        return model

    print(f"Restarting from {checkpoint_name}")
    if checkpoint_name.endswith(".safetensors"):
        from safetensors.torch import load_file

        adapters_weights = load_file(checkpoint_name)
    else:
        adapters_weights = torch.load(checkpoint_name, map_location="cpu")
    set_peft_model_state_dict(model, adapters_weights)
    return model

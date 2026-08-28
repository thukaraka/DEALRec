import os
import sys
from typing import List

import fire
import torch

import transformers
from datasets import load_dataset, concatenate_datasets
from transformers import EarlyStoppingCallback

from peft import (  # noqa: E402
    LoraConfig,
    get_peft_model,
    set_peft_model_state_dict,
)

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm_compat import (  # noqa: E402
    align_special_tokens,
    eval_strategy_kwargs,
    load_causal_lm,
    load_tokenizer,
    prepare_for_kbit_training,
)

def train(
    # model/data params
    base_model: str = "",  # the only required argument
    train_data_path: List[str] = [""],
    val_data_path: List[str] = [""],
    output_dir: str = "./lora-alpaca",
    sample: int = -1,
    seed: int = 0,
    # training hyperparams
    batch_size: int = 128,
    micro_batch_size: int = 4,
    num_epochs: int = 3,
    learning_rate: float = 3e-4,
    cutoff_len: int = 512,
    # lora hyperparams
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_target_modules: List[str] = [
        "q_proj",
        "v_proj",
    ],
    # llm hyperparams
    train_on_inputs: bool = True,  # if False, masks out inputs in loss
    group_by_length: bool = False,  # faster, but produces an odd training loss curve
    # backbone loading (Llama 3.1 8B and friends)
    load_in_8bit: bool = True,
    load_in_4bit: bool = False,
    dtype: str = "auto",  # auto -> bfloat16 when the GPU supports it
    attn_implementation: str = "sdpa",  # eager | sdpa | flash_attention_2
    gradient_checkpointing: bool = False,
    early_stopping_patience: int = 5,
    eval_steps: int = 100,
    # wandb params
    wandb_project: str = "",
    wandb_run_name: str = "",
    wandb_watch: str = "",  # options: false | gradients | all
    wandb_log_model: str = "",  # options: false | true
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter

):
    print(
        f"Training Alpaca-LoRA model with params:\n"
        f"base_model: {base_model}\n"
        f"train_data_path: {train_data_path}\n"
        f"val_data_path: {val_data_path}\n"
        f"sample: {sample}\n"
        f"seed: {seed}\n"
        f"output_dir: {output_dir}\n"
        f"batch_size: {batch_size}\n"
        f"micro_batch_size: {micro_batch_size}\n"
        f"num_epochs: {num_epochs}\n"
        f"learning_rate: {learning_rate}\n"
        f"cutoff_len: {cutoff_len}\n"
        f"lora_r: {lora_r}\n"
        f"lora_alpha: {lora_alpha}\n"
        f"lora_dropout: {lora_dropout}\n"
        f"lora_target_modules: {lora_target_modules}\n"
        f"train_on_inputs: {train_on_inputs}\n"
        f"group_by_length: {group_by_length}\n"
        f"wandb_project: {wandb_project}\n"
        f"wandb_run_name: {wandb_run_name}\n"
        f"wandb_watch: {wandb_watch}\n"
        f"wandb_log_model: {wandb_log_model}\n"
        f"resume_from_checkpoint: {resume_from_checkpoint}\n"
        f"load_in_8bit: {load_in_8bit}\n"
        f"load_in_4bit: {load_in_4bit}\n"
        f"dtype: {dtype}\n"
        f"attn_implementation: {attn_implementation}\n"
    )
    assert (
        base_model
    ), "Please specify a --base_model, e.g. --base_model='meta-llama/Llama-3.1-8B'"
    gradient_accumulation_steps = batch_size // micro_batch_size
    # mixed precision only applies on GPU; leaving fp16=True on CPU is a hard error
    on_gpu = torch.cuda.is_available()
    use_bf16 = on_gpu and torch.cuda.is_bf16_supported() and dtype != "float16"
    # print(f"gradient_accumulation_steps: {gradient_accumulation_steps}")

    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    # Check if parameter passed or if set within environ
    use_wandb = len(wandb_project) > 0 or (
        "WANDB_PROJECT" in os.environ and len(os.environ["WANDB_PROJECT"]) > 0
    )
    # Only overwrite environ if wandb param passed
    if len(wandb_project) > 0:
        os.environ["WANDB_PROJECT"] = wandb_project
    if len(wandb_watch) > 0:
        os.environ["WANDB_WATCH"] = wandb_watch
    if len(wandb_log_model) > 0:
        os.environ["WANDB_LOG_MODEL"] = wandb_log_model
    # os.environ["WANDB_DISABLED"] = "true"

    model = load_causal_lm(
        base_model,
        load_in_8bit=load_in_8bit,
        load_in_4bit=load_in_4bit,
        dtype=dtype,
        device_map=device_map,
        attn_implementation=attn_implementation,
    )
    # right padding for training: a decoder-only model reads its RoPE positions off
    # the position in the tensor, so left padding (the alpaca-lora default, meant for
    # batched *inference*) shifts every token of a padded sample
    tokenizer = load_tokenizer(base_model, padding_side="right")
    align_special_tokens(model, tokenizer)

    def tokenize(prompt, add_eos_token=True):
        # there's probably a way to do this with the tokenizer settings
        # but again, gotta move fast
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
        full_prompt = generate_prompt(data_point)
        tokenized_full_prompt = tokenize(full_prompt)
        if not train_on_inputs:
            user_prompt = generate_prompt({**data_point, "output": ""})
            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            tokenized_full_prompt["labels"] = [
                -100
            ] * user_prompt_len + tokenized_full_prompt["labels"][
                user_prompt_len:
            ]  # could be sped up, probably
        return tokenized_full_prompt

    if load_in_8bit or load_in_4bit:
        model = prepare_for_kbit_training(model, use_gradient_checkpointing=gradient_checkpointing)

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)


    train_data_list = []
    val_data_list = []

    # fire hands a single --train_data_path through as a str; iterating that would
    # walk it character by character
    if isinstance(train_data_path, str):
        train_data_path = [train_data_path]
    if isinstance(val_data_path, str):
        val_data_path = [val_data_path]

    for path in train_data_path:
        if path.endswith(".json"):
            train_data_list.append(load_dataset("json", data_files=path))
        else:
            train_data_list.append(load_dataset(path))

    for path in val_data_path:
        if path.endswith(".json"):
            val_data_list.append(load_dataset("json", data_files=path))
        else:
            val_data_list.append(load_dataset(path))

    for i in range(len(train_data_list)):
        train_data_list[i]["train"] = train_data_list[i]["train"].shuffle(seed=seed).select(range(sample)) if sample > -1 else train_data_list[i]["train"].shuffle(seed=seed)
        train_data_list[i]["train"] = train_data_list[i]["train"].shuffle(seed=seed)
        train_data_list[i] = train_data_list[i].map(lambda x: generate_and_tokenize_prompt(x))
    for i in range(len(val_data_list)):
        val_data_list[i] = val_data_list[i].map(lambda x: generate_and_tokenize_prompt(x))
    train_data = concatenate_datasets([_["train"] for _ in train_data_list])
    val_data = concatenate_datasets([_["train"] for _ in val_data_list])
    

    if resume_from_checkpoint:
        # Warm-start from an existing LoRA adapter. The paper starts from
        # alpaca-lora-7B; there is no public equivalent for Llama 3.1 8B, so leave
        # this empty to fine-tune a freshly initialised adapter instead.
        candidates = [
            os.path.join(resume_from_checkpoint, "adapter_model.safetensors"),
            os.path.join(resume_from_checkpoint, "adapter_model.bin"),
            os.path.join(resume_from_checkpoint, "pytorch_model.bin"),
        ]
        checkpoint_name = next((c for c in candidates if os.path.exists(c)), None)
        adapter_dir = resume_from_checkpoint
        # only the adapter is loaded here, so the trainer must not also try to
        # restore an optimizer/scheduler state from this path
        resume_from_checkpoint = False
        if checkpoint_name is None:
            print(f"No adapter found under {adapter_dir}, starting from a fresh LoRA")
        else:
            print(f"Restarting from {checkpoint_name}")
            if checkpoint_name.endswith(".safetensors"):
                from safetensors.torch import load_file

                adapters_weights = load_file(checkpoint_name)
            else:
                adapters_weights = torch.load(checkpoint_name, map_location="cpu")
            set_peft_model_state_dict(model, adapters_weights)

    model.print_trainable_parameters()  # Be more transparent about the % of trainable params.

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    trainer = transformers.Trainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=val_data,
        args=transformers.TrainingArguments(
            per_device_train_batch_size=micro_batch_size,
            per_device_eval_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=20,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            # Llama 3.1 was trained in bfloat16 and overflows in float16
            bf16=use_bf16,
            fp16=on_gpu and not use_bf16,
            logging_steps=8,
            optim="adamw_torch",
            eval_steps=eval_steps,
            save_steps=eval_steps,  # must match eval_steps for load_best_model_at_end
            save_strategy="steps",
            output_dir=output_dir,
            save_total_limit=1,
            load_best_model_at_end=True,
            gradient_checkpointing=gradient_checkpointing,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to="wandb" if use_wandb else "none",
            run_name=wandb_run_name if use_wandb else None,
            seed=seed,
            **eval_strategy_kwargs("steps"),
        ),
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        callbacks = [EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)]
    )
    model.config.use_cache = False

    # NOTE: alpaca-lora patched model.state_dict here to funnel it through
    # get_peft_model_state_dict(). That was needed for peft 0.3.0.dev0; on peft >= 0.4
    # PeftModel.save_pretrained() already extracts the adapter, and the patch makes it
    # filter everything out -- the run then finishes with a 0-tensor adapter file.

    # NOTE: torch.compile() is deliberately not applied here either -- it rewrites the
    # module tree, which breaks PEFT's adapter saving the same way.

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    model.save_pretrained(output_dir)

    print("\n If there's a warning about missing keys above, please disregard :)")


def generate_prompt(data_point):
    return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
{data_point["instruction"]}

### Input:
{data_point["input"]}

### Response:
{data_point["output"]}"""

if __name__ == "__main__":
    fire.Fire(train)
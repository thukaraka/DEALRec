"""Shared helpers for loading the backbone LLM.

The original code was written against LLaMA-1 7B and `transformers==4.32`:
it used `LlamaTokenizer`/`LlamaForCausalLM` directly, hardcoded
`pad_token_id=0`, `bos_token_id=1` and `eos_token_id=2`, and passed
`load_in_8bit=True` straight to `from_pretrained`.

None of that carries over to Llama 3.1 8B:

* Llama 3.1 ships a *fast* BPE tokenizer (`tokenizer.json`, 128k vocab); the
  sentencepiece-based `LlamaTokenizer` cannot read it.
* Its special-token ids are different -- id 0 is `!`, not `<unk>`, so padding
  with 0 quietly feeds exclamation marks into every prompt, and id 2 is not the
  end-of-text token.
* Quantised loading now goes through `BitsAndBytesConfig`.

These helpers keep every entry point (`prune`, `finetune`, `inference`,
`evaluate`) loading the model the same way, and they stay valid for LLaMA-1/2
so the published Games/Book/MicroLens numbers can still be reproduced.
"""

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Llama 3.1 reserves a dedicated padding token; other checkpoints may not.
PAD_TOKEN_CANDIDATES = ("<|finetune_right_pad_id|>", "<|pad|>", "<pad>", "[PAD]")


def load_tokenizer(base_model, padding_side="left"):
    """Load the tokenizer and give it a padding token that is *not* content.

    Falls back to the end-of-sequence token when the checkpoint has no reserved
    pad token. That is safe here because labels are padded with -100 by
    `DataCollatorForSeq2Seq` and inference uses an attention mask.
    """
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)

    if tokenizer.pad_token_id is None:
        vocab = tokenizer.get_vocab()
        for candidate in PAD_TOKEN_CANDIDATES:
            if candidate in vocab:
                tokenizer.pad_token = candidate
                break
        else:
            if tokenizer.unk_token is not None:
                tokenizer.pad_token = tokenizer.unk_token
            else:
                tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = padding_side
    print(f"** tokenizer: {type(tokenizer).__name__}, vocab {len(tokenizer)}, "
          f"pad={tokenizer.pad_token!r} ({tokenizer.pad_token_id}), "
          f"eos={tokenizer.eos_token!r} ({tokenizer.eos_token_id})")
    return tokenizer


def resolve_dtype(dtype):
    """`bfloat16` is the right default for Llama 3.1; `float16` for LLaMA-1/2."""
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype in (None, "auto"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return getattr(torch, dtype)


def quantization_config(load_in_8bit=False, load_in_4bit=False, compute_dtype=torch.bfloat16):
    if not (load_in_8bit or load_in_4bit):
        return None
    from transformers import BitsAndBytesConfig

    if load_in_4bit:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    return BitsAndBytesConfig(load_in_8bit=True)


def load_causal_lm(base_model, load_in_8bit=False, load_in_4bit=False, dtype="auto",
                   device_map="auto", attn_implementation=None):
    """Load the backbone with `AutoModelForCausalLM`.

    `attn_implementation` replaces the fastchat LLaMA-2 flash-attention monkey
    patch the original code applied: pass "flash_attention_2" when flash-attn is
    installed, otherwise "sdpa" (PyTorch's built-in fused attention, which is
    already a large win over "eager").
    """
    torch_dtype = resolve_dtype(dtype)

    kwargs = dict(torch_dtype=torch_dtype, device_map=device_map)
    quant_config = quantization_config(load_in_8bit, load_in_4bit, torch_dtype)
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    config = AutoConfig.from_pretrained(base_model)
    print(f"** model: {type(model).__name__}, {config.num_hidden_layers} layers, "
          f"dtype {torch_dtype}, 8bit={load_in_8bit}, 4bit={load_in_4bit}")
    return model


def align_special_tokens(model, tokenizer):
    """Copy the tokenizer's special-token ids onto the model config.

    Replaces the `pad/bos/eos = 0/1/2` block the original scripts hardcoded for
    the `decapoda-research` LLaMA-1 export.
    """
    model.config.pad_token_id = tokenizer.pad_token_id
    if tokenizer.bos_token_id is not None:
        model.config.bos_token_id = tokenizer.bos_token_id
    if tokenizer.eos_token_id is not None and model.config.eos_token_id is None:
        model.config.eos_token_id = tokenizer.eos_token_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model


def prepare_for_kbit_training(model, use_gradient_checkpointing=False):
    """`prepare_model_for_int8_training` was renamed in peft 0.4."""
    try:
        from peft import prepare_model_for_kbit_training
    except ImportError:  # peft < 0.4
        from peft import prepare_model_for_int8_training as prepare_model_for_kbit_training
    return prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=use_gradient_checkpointing)


def eval_strategy_kwargs(strategy, **extra):
    """`evaluation_strategy` was renamed to `eval_strategy` in transformers 4.41.

    The old name kept working until it was removed in 4.46, so pick whichever
    the installed version actually declares.
    """
    import inspect

    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    return {key: strategy, **extra}


def strip_response(text, marker="### Response:"):
    """Pull the completion out of a decoded Alpaca-style prompt."""
    if marker in text:
        text = text.split(marker)[-1]
    return text.strip()

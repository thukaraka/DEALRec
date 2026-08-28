"""Per-sample "effort" scores for the LLM-based recommender.

The effort score of Eq.(12) is the norm of the gradient that a single training
sample induces on the last LoRA ``B`` matrix of the LLM. The original
implementation obtained it by vendoring `transformers==4.32`'s
`Trainer._inner_training_loop` and `LlamaModel.forward` and patching a handful
of lines. That copy pinned the whole project to 4.32, which predates Llama 3.x
support (`transformers.deepspeed`, `ShardedDDPOption` and
`is_torch_tpu_available` have all since been removed).

This module computes the same quantity directly instead:

* per-sample cross entropy is derived from the logits, so no model class has to
  be subclassed and any `AutoModelForCausalLM` works (Llama 3.1, Qwen, Mistral...);
* the sample loop is a plain `DataLoader` walk, so no `Trainer` internals are
  touched.

The gradients differ from the original by a constant factor of two -- the old
code back-propagated the batch mean *and* each sample without zeroing in
between -- which cancels in the min-max normalisation applied in `prune.py`.
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler
from tqdm import tqdm


def get_model_device(model):
    """The device the model's embeddings live on.

    With `device_map="auto"` the weights may be spread over several GPUs; the
    inputs have to land where the embedding layer is.
    """
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, NotImplementedError):
        return next(model.parameters()).device


def find_target_parameter(model, layer_idx=None, module="v_proj", suffix="lora_B"):
    """Locate the LoRA ``B`` weight used for the effort score.

    The original code hardcoded `layers.31...` for the 32-layer LLaMA-7B. Llama
    3.1 8B also has 32 layers, but other checkpoints do not, so the last decoder
    layer is resolved from the config instead.

    Returns ``(name, parameter)``.
    """
    if layer_idx is None:
        config = getattr(model, "config", None)
        num_layers = getattr(config, "num_hidden_layers", None)
        if num_layers is None:
            raise ValueError("could not read num_hidden_layers from the model config; "
                             "pass --grad_layer explicitly")
        layer_idx = num_layers - 1

    needle = f"layers.{layer_idx}.self_attn.{module}.{suffix}"
    matches = [(n, p) for n, p in model.named_parameters() if needle in n and n.endswith("weight")]
    if not matches:
        raise ValueError(
            f"no parameter matching '{needle}...weight' found. Check that LoRA is attached to "
            f"'{module}' (see --lora_target_modules) and that layer {layer_idx} exists.")
    if len(matches) > 1:
        raise ValueError(f"'{needle}' is ambiguous, matched: {[n for n, _ in matches]}")
    return matches[0]


class EffortScorer:
    """Collects the per-sample gradient of a single parameter.

    Args:
        model: a (PEFT-wrapped) causal LM.
        dataset: tokenised training samples, in the order the scores are
            reported in -- the sampler is deliberately sequential so that score
            ``i`` belongs to training sample ``i``.
        data_collator: pads a list of samples into a batch.
        batch_size: samples per forward pass. Gradients are still taken one
            sample at a time; a larger batch only amortises the forward pass and
            costs more activation memory.
        layer_idx / target_module: which LoRA ``B`` weight to differentiate.
    """

    def __init__(self, model, dataset, data_collator, batch_size=1,
                 layer_idx=None, target_module="v_proj", num_workers=0):
        self.model = model
        self.dataset = dataset
        self.data_collator = data_collator
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.target_name, self.target_param = find_target_parameter(
            model, layer_idx=layer_idx, module=target_module)
        print(f"** effort score taken w.r.t. '{self.target_name}' "
              f"({self.target_param.numel()} parameters)")

    def freeze_layers(self):
        """Train nothing but the parameter the score is taken w.r.t.

        Keeping the rest frozen means `backward()` only populates one `.grad`,
        which is what makes a per-sample backward pass affordable.
        """
        n_frozen = 0
        for name, param in self.model.named_parameters():
            if name != self.target_name and param.requires_grad:
                param.requires_grad = False
                n_frozen += 1
        self.target_param.requires_grad = True
        print(f"** froze {n_frozen} parameters, kept '{self.target_name}' trainable")

    def get_dataloader(self):
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            sampler=SequentialSampler(self.dataset),
            collate_fn=self.data_collator,
            num_workers=self.num_workers,
            pin_memory=False,
            drop_last=False,
        )

    @staticmethod
    def sample_losses(logits, labels):
        """Cross entropy per sample, averaged over the sample's own valid tokens.

        `DataCollatorForSeq2Seq` pads labels with -100, so normalising by the
        number of unmasked tokens keeps a short sample in a padded batch from
        looking artificially easy.
        """
        shift_logits = logits[..., :-1, :].contiguous().float()
        shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)

        loss_fct = nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        token_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        ).view(shift_labels.size())

        n_valid = (shift_labels != -100).sum(dim=1).clamp(min=1)
        return token_loss.sum(dim=1) / n_valid

    def sample_gradients(self):
        """Per-sample gradients of the target parameter, shape (n_samples, D)."""
        self.model.eval()  # no dropout: the score must be deterministic
        device = get_model_device(self.model)
        gradients = []

        dataloader = self.get_dataloader()
        for batch in tqdm(dataloader, total=len(dataloader), desc="effort score"):
            labels = batch["labels"]
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

            outputs = self.model(**inputs)
            losses = self.sample_losses(outputs.logits, labels)

            for i, loss in enumerate(losses):
                self.model.zero_grad(set_to_none=True)
                loss.backward(retain_graph=(i < len(losses) - 1))
                grad = self.target_param.grad
                if grad is None:
                    raise RuntimeError(
                        f"'{self.target_name}' received no gradient. The parameter is probably "
                        "detached from the graph -- check that LoRA is attached and that "
                        "gradient checkpointing is disabled.")
                gradients.append(grad.detach().reshape(1, -1).float().cpu())

            self.model.zero_grad(set_to_none=True)
            del outputs, losses

        return torch.cat(gradients, dim=0)

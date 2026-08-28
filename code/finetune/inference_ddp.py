import sys

import fire
import torch
torch.set_num_threads(1)


import transformers
import json
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from peft import PeftModel
from transformers import GenerationConfig

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm_compat import (  # noqa: E402
    align_special_tokens,
    load_causal_lm,
    load_tokenizer,
    strip_response,
)

# data
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

# ddp
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel

from tqdm import tqdm

import ipdb  


if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

try:
    if torch.backends.mps.is_available():
        device = "mps"
except:  # noqa: E722
    pass


def main(
    load_8bit: bool = False,
    base_model: str = "meta-llama/Llama-3.1-8B",
    lora_weights: str = "/your/path/to/lora/adapter/",
    dataset: str = "ml-1m",
    result_json_data: str = "/path/for/saving/generation/results/",
    batch_size: int=2,
    beam_size: int=4,
    max_new_tokens: int=72,
    dtype: str="auto",
    attn_implementation: str="sdpa",
):
    assert (base_model), "Please specify a --base_model, e.g. --base_model='meta-llama/Llama-3.1-8B'"
    
    test_data_path = f"data/{dataset}/test/test.json"
    print("test data path:", test_data_path)
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    torch.cuda.set_device(local_rank)

    dist.init_process_group(backend="nccl", world_size=world_size, rank=local_rank)

    device_map = {"": local_rank}
    device = torch.device("cuda",local_rank)

    # left padding so that every sequence in a batch ends at the same position and
    # generation continues from the real last token
    tokenizer = load_tokenizer(base_model, padding_side="left")

    model = load_causal_lm(
        base_model,
        load_in_8bit=load_8bit,
        dtype=dtype,
        device_map=device_map,
        attn_implementation=attn_implementation,
    )
    model = PeftModel.from_pretrained(
        model,
        lora_weights,
        torch_dtype=model.dtype,
        device_map=device_map,
    )

    # take the special-token ids from the tokenizer rather than the LLaMA-1
    # decapoda-research constants (0/1/2), which mean something else in Llama 3.x
    align_special_tokens(model, tokenizer)

    model = DistributedDataParallel(model, device_ids=[local_rank])

    model.eval()
    # torch.compile() is not applied: it re-traces on every new sequence length and
    # interacts badly with beam search, so it slows this loop down rather than up


    class TestData(Dataset):

        def __init__(self, path):
            super().__init__()

            with open(test_data_path, 'r') as f:
                test_data = json.load(f)

            self.instructions = [_['instruction'] for _ in test_data]
            self.inputs = [_['input'] for _ in test_data]
            self.golds = [_['output'] for _ in test_data]

        def __len__(self):
            assert len(self.instructions) == len(self.inputs)
            return len(self.instructions)
        def __getitem__(self, idx):
            return (self.instructions[idx], self.inputs[idx], self.golds[idx])
        
    class TestCollator(object):

        def __init__(self, tokenizer):
            self.tokenizer = tokenizer
            # padding token and side are already set by load_tokenizer()
            assert self.tokenizer.pad_token_id is not None
            assert self.tokenizer.padding_side == "left"

        def __call__(self, batch):
            # print(batch)
            # print("** batch length", len(batch))
            instructions = [_[0] for _ in batch]
            inputs = [_[1] for _ in batch]
            golds = [_[2] for _ in batch]
            prompt = [generate_prompt(instruction, input) for instruction, input in zip(instructions, inputs)]
            inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512)

            return (inputs, golds)
        
    def evaluate(
        inputs=None,
        num_beams=4,
        max_new_tokens=max_new_tokens,
        **kwargs,
    ):
        generation_config = GenerationConfig(
            num_beams=num_beams,
            num_return_sequences=1,
            do_sample=False,
            # without these the run stops on Llama-1's id 2 and pads with id 0
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=model.module.config.eos_token_id,
            **kwargs,
        )
        with torch.no_grad():
            generation_output = model.module.generate(
                **inputs,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=True,
                max_new_tokens=max_new_tokens,
            )
        # ipdb.set_trace()
        s = generation_output.sequences
        # only decode the continuation: with a 128k-vocab tokenizer, re-decoding the
        # prompt and string-splitting it is both slower and easier to get wrong
        s = s[:, inputs["input_ids"].shape[1]:]
        output = tokenizer.batch_decode(s, skip_special_tokens=True)
        output = [strip_response(_) for _ in output]
        # real_outputs = [output[i * num_beams: (i + 1) * num_beams] for i in range(len(output) // num_beams)]
        real_outputs = output
        return real_outputs

    # test json file
    with open(test_data_path, 'r') as f:
        test_file = json.load(f)

    # initialize dataset
    test_data = TestData(test_data_path)

    # set sampler
    ddp_sampler = DistributedSampler(test_data, num_replicas=world_size, rank=local_rank, shuffle=False, drop_last=False)
    
    # set collator
    test_data = TestData(test_data_path)
    collator = TestCollator(tokenizer)
    
    # set dataloader
    test_loader = DataLoader(test_data, batch_size=batch_size, collate_fn=collator,
                             sampler=ddp_sampler, num_workers=2, shuffle=False, pin_memory=True)

    # batch inference
    all_device_output = []
    all_device_target = []
    for i, batch_ in enumerate(tqdm(test_loader)):
        while True:

            try:
                inputs_ = batch_[0].to(device)
                targets = batch_[1]
                output = evaluate(inputs_, num_beams=beam_size)
                break

            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                beam_size = beam_size - 1
                print(f"Out of memory! retrying with beam size {beam_size}")
                if beam_size < 1:
                    raise RuntimeError(
                        "out of memory even with a beam size of 1; lower --batch_size "
                        "or load the backbone with --load_8bit=True")

        # device gather
        localrank_gather_list  = [None for _ in range(world_size)]
        dist.all_gather_object(obj=local_rank, object_list=localrank_gather_list)
        output_gather_list = [None for _ in range(world_size)]
        dist.all_gather_object(obj=output, object_list=output_gather_list)
        targets_gather_list = [None for _ in range(world_size)]
        dist.all_gather_object(obj=targets, object_list=targets_gather_list)
        # batch_gather_list = [None for _ in range(world_size)]
        # dist.all_gather_object(obj=batch_, object_list=batch_gather_list)

        if local_rank == 0:
            for output_device in output_gather_list:
                all_device_output += output_device
            for target_device in targets_gather_list:
                all_device_target += target_device
        dist.barrier()
        
    if local_rank==0:
        res = []
        for i, _ in tqdm(enumerate(all_device_target)):
            instance = {}
            instance['predict'] = all_device_output[i]
            instance['output'] = all_device_target[i]
            res.append(instance)
            
    dist.barrier()

    if local_rank ==0:
        try:
            with open(result_json_data, 'w') as f:
                json.dump(res, f, indent=4)
        except:
            with open("ddp_inference_output.json", 'w') as f:
                json.dump(res, f, indent=4)
    dist.barrier()

def generate_prompt(instruction, input=None):
    if input:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.  

### Instruction:
{instruction}

### Input:
{input}

### Response:
"""
    else:
        return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.  

### Instruction:
{instruction}

### Response:
"""


if __name__ == "__main__":
    fire.Fire(main)
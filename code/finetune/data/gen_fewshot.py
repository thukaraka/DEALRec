import os
import sys

import numpy as np 
import fire
import torch

import json
import random
from tqdm import tqdm

import copy

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from llm_compat import load_tokenizer  # noqa: E402


# One entry per dataset: the instruction the model is fine-tuned on, and the
# sentence that introduces the interaction history.
DATASET_PROMPTS = {
    "games": (
        "Given the game products that the user purchased before, please recommend a new game product that the user likes to the user.",
        "The user has purchased the following game products before, with titles as: {history}",
    ),
    "book": (
        "Given the books that the user purchased before, please recommend a new book that the user likes to the user.",
        "The user has purchased the following books before, with titles as: {history}",
    ),
    "microlens-50k": (
        "Given the micro-videos that the user watched before, please recommend a new micro-video that the user likes to the user.",
        "The user has watched the following micro-videos before, with titles as: {history}",
    ),
    "ml-1m": (
        "Given the movies that the user watched before, please recommend a new movie that the user likes to the user.",
        "The user has watched the following movies before, with titles as: {history}",
    ),
}


def gen_fewshot(
    # model/data params
    base_model: str = "meta-llama/Llama-3.1-8B",
    input_dir: str = "../../../data/",
    output_dir: str = "train",  # train | valid | test
    n_sample: int = 1024,
    dataset: str = "ml-1m",
    cutoff_len: int = 512,
    seed: int = 2023,
):  
    if dataset not in DATASET_PROMPTS:
        raise ValueError(f"unknown dataset '{dataset}'; add its prompts to DATASET_PROMPTS "
                         f"(currently: {sorted(DATASET_PROMPTS)})")
    split = output_dir
    if split not in ("train", "valid", "test"):
        raise ValueError(f"--output_dir must be one of train/valid/test, got '{split}'")

    input_dir = input_dir + dataset + "/"
    random.seed(seed)
    # only used to measure prompt length for truncation, so padding never applies
    tokenizer = load_tokenizer(base_model, padding_side="right")

    def generate_and_truncate_prompt(instruction, i, o):
        full_prompt = generate_prompt(instruction, i, o)
        history = truncate_item(full_prompt)
        return history

    def truncate_item(q):
        q_instruct = q.split("### Input:", 1)[0]
        q_input = q.split('### Input:\n', 1)[1]
        q_input = "### Input:\n" + q_input.split('### Response:',1)[0]
        q_input1 = q_input.split(": ",1)[0] + ": "
        q_input2 = q_input.split(": ",1)[1]
        q_input2 = q_input2.split("\n\n",1)[0] + ";"
        q_response = "### Response:" + q.split('### Response:', 1)[1]
        # drop the oldest interaction until the prompt fits within cutoff_len; stop at
        # the last one so that a single over-long title cannot walk off the end
        while len(tokenizer(q_instruct+q_input1+q_input2+"\n\n"+q_response, padding=False)['input_ids']) > cutoff_len:
            if '; ' not in q_input2:
                break
            q_input2 = q_input2.split('; ',1)[1]
        return q_input1.split(":\n",1)[1]+q_input2
    

    #======================================================================================================#
                                        # construct few-shot samples #                                       
    #======================================================================================================#

    # 1. randomly sample 1024 samples from user sequences.
    # 2. truncate the sampled 1024 samples
    # 3. save into json file with the format of "instruction", "input", "output"
        
    def read_npy(file):
        return np.load(file,allow_pickle=True)

    def read_txt(file):
        with open(file,'r') as f:
            return f.readlines()
        
    instruction, input_template = DATASET_PROMPTS[dataset]

    def get_input(history_list, view="title"):
        assert view == "title", f"unsupported view '{view}'"
        return input_template.format(history=history_list)

    title_maps = read_npy(input_dir+'/title_maps.npy').item()
    sequential_train = read_txt(input_dir+'/sequential_train.txt')
    sequential_valid = read_txt(input_dir+'/sequential_valid.txt')
    sequential_test = read_txt(input_dir+'/sequential_test.txt')


    if split == "test":
        # the test split always covers every user: it is what the metrics are computed over
        fewshot_train = sequential_test
    elif n_sample == len(sequential_train):
        # full-data run, e.g. the prompt file the effort score is computed over
        fewshot_train = sequential_train
        fewshot_valid = sequential_valid
    else:
        selected = f"../../prune/selected/{dataset}_{n_sample}.pt"
        print(f"loading the selected indices from {selected} ...")
        if not os.path.exists(selected):
            raise FileNotFoundError(
                f"{selected} not found. Run the pruning stage first:\n"
                f"  cd ../../prune/ && sh prune.sh {dataset} SASRec <lamda> <k> log 0")
        fewshot_idx = torch.load(selected)
        fewshot_train = [sequential_train[idx] for idx in fewshot_idx]
        fewshot_valid = [sequential_valid[idx] for idx in fewshot_idx]

    last_index = -1 if split == "train" else -2

    datapoints = []
    test_cnt = 0
    for idx, sample in tqdm(enumerate(fewshot_train)):

        sample = sample.strip().split()
        
        if split == "train":
            _, i_ids, target_iid = sample[0], sample[1:last_index], sample[last_index]

        elif split == "valid":
            i_ids = sample[1:]
            sample_valid = fewshot_valid[idx].strip().split()
            if len(sample_valid)==1:
                continue
            target_iid = sample_valid[1]
        elif split == "test":
            sample_train = sequential_train[idx].strip().split()
            sample_valid = sequential_valid[idx].strip().split()
            sample_test = sequential_test[idx].strip().split()
            if len(sample_test)==1:
                continue
            test_cnt += 1
            i_ids = sample_train[1:] + sample_valid[1:] if len(sample_valid)>1 else sample_train[1:]
            target_iid = sample[1:] if len(sample)>1 else sample_train[1]

        res = {"instruction":instruction, \
               "input":None, "output":None}
        
        # title
        titles = [title_maps['seqid2title'][i_id] for i_id in i_ids]
        input_prompt = "; ".join(titles)
        if "\n" in input_prompt:
            input_prompt = "".join(input_prompt.split('\n'))
        input_prompt = get_input(input_prompt,"title")

        # transfer target into a list, original is a string, only one item
        if split == "test":
            target = []
            for tid in target_iid:
                t_str = title_maps['seqid2title'][tid]
                if "\n" in t_str:
                    t_str = "".join(t_str.split('\n'))
                target.append(t_str)
        else:
            target = title_maps['seqid2title'][target_iid]

        # the response only matters for measuring the prompt length here
        response = target[0] if isinstance(target, list) else target
        q_input2 = generate_and_truncate_prompt(instruction, input_prompt, response)

        res["input"] = q_input2

        if split == "test":
            res["output"] = target
        else:
            res["output"] = f"{target}"
            
        datapoints.append(copy.deepcopy(res))
  
    print("** test user: ", test_cnt)

    os.makedirs(f"{dataset}/{split}", exist_ok=True)
    # inference_ddp.py reads data/<dataset>/test/test.json, so the test split keeps a
    # fixed name while the train/valid splits are tagged with the few-shot budget
    filename = "test.json" if split == "test" else f"{split}-{n_sample}.json"
    out_path = f"{dataset}/{split}/{filename}"
    with open(out_path, "w") as f:
        json.dump(datapoints, f, indent=4)
    print(f"** wrote {len(datapoints)} {split} prompts to {out_path}")

def generate_prompt(instruction, input, output):
    # sorry about the formatting disaster gotta move fast
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

if __name__ == "__main__":
    fire.Fire(gen_fewshot)
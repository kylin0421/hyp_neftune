import os
import random
import numpy as np
import torch


def set_seed(seed):
    # Python
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 强制 deterministic（可选，但推荐）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_prompt(example):
    inst = example.get("instruction", "")
    inp = example.get("input", "")
    out = example.get("output", "")

    if inp.strip():
        prompt = f"### Instruction:\n{inst}\n\n### Input:\n{inp}\n\n### Response:\n{out}"
    else:
        prompt = f"### Instruction:\n{inst}\n\n### Response:\n{out}"
    return prompt
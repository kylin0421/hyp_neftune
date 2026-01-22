import json, os, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

BASE = "/root/autodl-tmp/Llama-2-7b-hf"
ADAPTER = "/root/autodl-tmp/llama2-hypnoise-lora-adapter"
OUT = "./autodl-tmp/model_outputs_hyp.json"

#  {
#    "dataset": "vicuna",
#    "instruction": "xxx",
#    "output": "xxx",
#    "generator": "text_davinci_003"
#  },

ds = load_dataset("json",data_files="/root/autodl-tmp/data/alpaca_eval/alpaca_eval.json")["train"]


tok = AutoTokenizer.from_pretrained(BASE, use_fast=False)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"  # 生成更常见 left padding

base = AutoModelForCausalLM.from_pretrained(
    BASE,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()

def generate_one(inst: str, max_new_tokens=2048):
    # AlpacaEval 的 prompt 通常就是 instruction -> response
    # 你如果想完全对齐自己训练时的 build_prompt，也可以把那套 prompt 模板搬来这里。
    prompt = inst.strip() + "\n\n### Response:\n"
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.1,
            repetition_penalty=1.2,
            top_p=1.0,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    text = tok.decode(out[0], skip_special_tokens=True)
    # 只取 Response 后面的部分
    if "### Response:" in text:
        text = text.split("### Response:", 1)[1].strip()
    return text

records = []
for ex in tqdm(ds):
    inst = ex["instruction"]
    out = generate_one(inst)
    records.append({
        "instruction": inst,
        "output": out,
        "generator": "llama2-lora"
    })

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

print("Saved:", OUT, "num:", len(records))

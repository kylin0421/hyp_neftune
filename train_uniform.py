import os
import math
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from utils import build_prompt


def apply_neftune(model, noise_alpha=5.0):
    embed_layer = model.get_input_embeddings()
    orig_embed_forward = embed_layer.forward
    orig_model_forward = model.forward

    # 用 closure 暂存当前 batch 的 attention_mask
    current_attention_mask = None

    def model_forward_with_mask(*args, **kwargs):
        nonlocal current_attention_mask
        current_attention_mask = kwargs.get("attention_mask", None)
        return orig_model_forward(*args, **kwargs)

    def embed_forward_with_neftune(input_ids):
        embeds = orig_embed_forward(input_ids)

        if model.training and current_attention_mask is not None:
            # embeds: [B, L, D]
            B, L, D = embeds.shape
            mask = current_attention_mask  # [B, L]

            # 每个 sample 的真实长度（不含 padding）
            lengths = mask.sum(dim=1)  # [B]
            lengths = lengths.clamp(min=1)  # 防止极端情况

            # scale: [B, 1, 1]
            scale = noise_alpha / torch.sqrt(lengths.float() * D)
            scale = scale.view(B, 1, 1)

            noise = torch.empty_like(embeds).uniform_(-1.0, 1.0)

            # padding token 不加噪声
            noise = noise * mask.unsqueeze(-1)
            embeds = embeds + noise * scale

        return embeds

    # monkey patch
    model.forward = model_forward_with_mask
    embed_layer.forward = embed_forward_with_neftune

    return model


# ========= 1) 配置：模型与数据 =========
model_name_or_path = "/root/autodl-tmp/Llama-2-7b-hf"

ds = load_dataset(
    "json",
    data_files="./autodl-tmp/data/alpaca_data.json",
    split="train",
    keep_in_memory=True
)

# ========= 2) Tokenizer =========
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ========= 3) QLoRA 4-bit 量化加载 =========
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    quantization_config=bnb_config,
)

# 让 k-bit 模型可训练
model = prepare_model_for_kbit_training(model)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False

# ========= 4) LoRA 配置 =========
lora_config = LoraConfig(
    r=64,
    lora_alpha=16,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ========= 4.5) 启用 NEFTune（仅 embedding 加噪） =========
model = apply_neftune(model, noise_alpha=5.0)

# ========= 5) 数据预处理 =========
def tokenize_fn(example):
    text = build_prompt(example)
    return tokenizer(
        text,
        truncation=True,
        max_length=1024,
        padding=False,
    )

tokenized = ds.map(tokenize_fn, remove_columns=ds.column_names)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# ========= 6) TrainingArguments =========
bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
fp16 = torch.cuda.is_available() and (not bf16)

training_args = TrainingArguments(
    output_dir="./autodl-tmp/llama2-uniformnoise-lora-out",
    per_device_train_batch_size=64,
    gradient_accumulation_steps=1,
    learning_rate=1e-4,
    num_train_epochs=1,
    optim="paged_adamw_32bit",
    lr_scheduler_type="constant",
    warmup_ratio=0.03,
    weight_decay=0.0,
    max_grad_norm=0.3,
    gradient_checkpointing=True,
    group_by_length=True,
    logging_steps=10,
    save_steps=200,
    save_total_limit=2,
    bf16=bf16,
    fp16=fp16,
    report_to="none",
)

# ========= 7) Trainer =========
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    data_collator=data_collator,
)

trainer.train()

# ========= 8) 保存 LoRA Adapter =========
model.save_pretrained("./autodl-tmp/llama2-uniformnoise-lora-adapter")
tokenizer.save_pretrained("./autodl-tmp/llama2-uniformnoise-lora-adapter")

print("Done. LoRA adapter saved to ./autodl-tmp/llama2-uniformnoise-lora-out")

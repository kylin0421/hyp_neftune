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


def apply_hyperbolic_neftune(model, noise_alpha=5.0, c=1.0, eps=1e-5):
    embed_layer = model.get_input_embeddings()
    orig_embed_forward = embed_layer.forward
    orig_model_forward = model.forward

    sqrt_c = math.sqrt(c)

    # =========================
    # hyperbolic utilities
    # =========================
    def _artanh(x):
        x = torch.clamp(x, -1 + eps, 1 - eps)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def _project_to_ball(x):
        norm = torch.norm(x, dim=-1, keepdim=True).clamp_min(eps)
        maxnorm = (1.0 - eps) / sqrt_c
        scale = maxnorm / norm
        return torch.where(norm > maxnorm, x * scale, x)

    def _expmap0(v):
        v_norm = torch.norm(v, dim=-1, keepdim=True).clamp_min(eps)
        factor = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
        y = factor * v
        return _project_to_ball(y)

    def _logmap0(y):
        y = _project_to_ball(y)
        y_norm = torch.norm(y, dim=-1, keepdim=True).clamp_min(eps)
        factor = _artanh(sqrt_c * y_norm) / (sqrt_c * y_norm)
        return factor * y

    def _mobius_add(x, y):
        x2 = (x * x).sum(dim=-1, keepdim=True)
        y2 = (y * y).sum(dim=-1, keepdim=True)
        xy = (x * y).sum(dim=-1, keepdim=True)

        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        denom = 1 + 2 * c * xy + (c * c) * x2 * y2
        denom = torch.clamp(denom, min=eps)
        return _project_to_ball(num / denom)
    
    current_attention_mask = None

    def model_forward_with_mask(*args, **kwargs):
        nonlocal current_attention_mask
        current_attention_mask = kwargs.get("attention_mask", None)
        return orig_model_forward(*args, **kwargs)

    def hyperbolic_neftune_forward(input_ids):
        embeds = orig_embed_forward(input_ids)

        if model.training and current_attention_mask is not None:
            # embeds: [B, L, D]
            B, L, D = embeds.shape
            mask = current_attention_mask  # [B, L]

            # per-sample真实长度
            lengths = mask.sum(dim=1).clamp(min=1)  # [B]

            # scale: [B, 1, 1]
            scale = noise_alpha / torch.sqrt(lengths.float() * D)
            scale = scale.view(B, 1, 1)

            dtype = embeds.dtype
            x = embeds.float()

            # map to hyperbolic
            y = _expmap0(x)

            # noise in tangent (origin)
            v = torch.empty_like(x).uniform_(-1.0, 1.0)
            v = v * scale
            v = v * mask.unsqueeze(-1)  # padding 不加噪声

            u = _expmap0(v)

            # Möbius addition
            y_noisy = _mobius_add(y, u)

            # back to Euclidean tangent
            x_noisy = _logmap0(y_noisy)

            embeds = x_noisy.to(dtype)

        return embeds

    # monkey patch
    model.forward = model_forward_with_mask
    embed_layer.forward = hyperbolic_neftune_forward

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

# ========= 4.5) 启用 Hyperbolic-NEFTune（embedding -> 双曲 -> 加噪 -> 回欧式） =========
#model = apply_hyperbolic_neftune(model, noise_alpha=5.0, c=1.0)


model = apply_hyperbolic_neftune(model, noise_alpha=5.0, c=1.0)
print("Setting noise scale to 0 to debug")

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
    output_dir="./autodl-tmp/llama2-hypnoise0scale-lora-out",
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
model.save_pretrained("./autodl-tmp/llama2-hypnoise-lora-adapter")
tokenizer.save_pretrained("./autodl-tmp/llama2-hypnoise-lora-adapter")

print("Done. LoRA adapter saved to ./autodl-tmp/llama2-hypnoise-lora-out")

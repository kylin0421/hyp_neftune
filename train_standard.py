import os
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

# ========= 3) QLoRA 4-bit 量化加载=========
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,      # ✅ QLoRA default
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    quantization_config=bnb_config,
)

# 让 k-bit 模型可训练（开启梯度检查点、cast等）
model = prepare_model_for_kbit_training(model)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False
# ========= 4) LoRA 配置 =========
# LLaMA2 常见 target_modules：q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
lora_config = LoraConfig(
    r=64,
    lora_alpha=16,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ========= 5) 数据预处理：拼接指令/输入/输出 =========
def tokenize_fn(example):
    text = build_prompt(example)
    return tokenizer(
        text,
        truncation=True,
        max_length=1024,
        padding=False,
    )

tokenized = ds.map(tokenize_fn, remove_columns=ds.column_names)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)


bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
fp16 = torch.cuda.is_available() and (not bf16)

training_args = TrainingArguments(
    output_dir="./autodl-tmp/llama2-lora-out",
    per_device_train_batch_size=32,          # ✅ default
    gradient_accumulation_steps=1,         # ✅ default (有效batch≈16)
    learning_rate=2e-4,
    num_train_epochs=1,                      
    optim="paged_adamw_32bit",               # ✅ default
    lr_scheduler_type="constant",            # ✅ default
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
# 只会保存 adapter 权重（很小），不是整模型
model.save_pretrained("./llama2-lora-adapter")
tokenizer.save_pretrained("./llama2-lora-adapter")

print("Done. LoRA adapter saved to ./llama2-lora-adapter")

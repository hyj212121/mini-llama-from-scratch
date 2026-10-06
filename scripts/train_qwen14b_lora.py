import os
import torch
from datasets import Dataset
import json
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

# 1. Environment & Paths
os.environ["MODELSCOPE_CACHE"] = "/root/autodl-tmp/modelscope_cache"
os.environ["HF_HOME"] = "/root/autodl-tmp/hf_cache"

MODEL_ID = "qwen/Qwen2.5-14B-Instruct"
DATA_PATH = "/root/autodl-tmp/my_clone_dataset.jsonl"
OUTPUT_DIR = "/root/autodl-tmp/my_clone_qwen14b_lora"
MAX_LENGTH = 512
BATCH_SIZE = 4
GRAD_ACCUM = 4
EPOCHS = 3
LR = 2e-4

print("=========================================================")
print(f"🚀 开始加载 Qwen2.5-14B-Instruct 超强大脑！")
print(f"数据路径: {DATA_PATH}")
print(f"输出目录: {OUTPUT_DIR}")
print("=========================================================")

# 2. Download from ModelScope
from modelscope import snapshot_download
print("正在从 ModelScope 极速下载 14B 权重（通常仅需几十秒）...")
model_dir = snapshot_download(MODEL_ID, cache_dir="/root/autodl-tmp/modelscope_cache")
print(f"✅ 模型下载就绪，目录: {model_dir}")

# 3. Setup Quantization (QLoRA 4-bit) for robust memory and blistering speed
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

model = prepare_model_for_kbit_training(model)

# 4. Setup LoRA
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
)
model = get_peft_model(model, peft_config)
print("=== 可训练参数统计（数字克隆灵魂层）===")
model.print_trainable_parameters()

# 5. Format Data
SYSTEM_PROMPT = "你是一个真实、随性、爱思考、说话习惯用空格代替标点的大学工科男生。你表达自然真实，不端架子，自带独特的极客幽默与生活洞察。"

def process_func(example):
    instruction = example["instruction"]
    output = example["output"]
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": output}
    ]
    
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    model_inputs = tokenizer(text, max_length=MAX_LENGTH, truncation=True)
    
    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": instruction}
    ]
    prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    prompt_len = len(tokenizer(prompt_text)["input_ids"])
    
    labels = [-100] * prompt_len + model_inputs["input_ids"][prompt_len:]
    labels = labels[:MAX_LENGTH]
    
    if len(labels) < len(model_inputs["input_ids"]):
        labels = labels + [-100] * (len(model_inputs["input_ids"]) - len(labels))
        
    model_inputs["labels"] = labels
    return model_inputs

# Load raw JSONL
raw_data = []
with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        raw_data.append(json.loads(line))

print(f"成功加载原生语料，样本数: {len(raw_data)}")
dataset = Dataset.from_list(raw_data)
tokenized_dataset = dataset.map(process_func, remove_columns=["instruction", "output"])

# 6. Training Arguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    logging_steps=10,
    num_train_epochs=EPOCHS,
    save_steps=100,
    learning_rate=LR,
    save_on_each_node=True,
    gradient_checkpointing=True,
    bf16=True,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
)

print("🔥 开始 14B 模型微调训练！灵魂正在注入...")
trainer.train()

# 7. Save LoRA adapter
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("=========================================================")
print(f"🎉 14B 数字分身训练完成！LoRA 权重已保存至: {OUTPUT_DIR}")
print("=========================================================")

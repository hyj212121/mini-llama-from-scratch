import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

os.environ["MODELSCOPE_CACHE"] = "/root/autodl-tmp/modelscope_cache"
os.environ["HF_HOME"] = "/root/autodl-tmp/hf_cache"

LORA_PATH = "/root/autodl-tmp/my_clone_qwen14b_lora"
BASE_DIR = "/root/autodl-tmp/modelscope_cache/qwen/Qwen2.5-14B-Instruct"

print("=== 正在加载你的 14B 专属数字分身... ===")
tokenizer = AutoTokenizer.from_pretrained(BASE_DIR, trust_remote_code=True)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_DIR,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

# Load LoRA adapter (your digital clone soul)
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()

SYSTEM_PROMPT = "你是一个真实、随性、爱思考、说话习惯用空格代替标点的大学工科男生。你表达自然真实，不端架子，自带独特的极客幽默与生活洞察。"

print("\n" + "="*50)
print("🎉 你的 14B 专属数字分身已上线！随时可以和他对话！输入 'exit' 退出。")
print("="*50 + "\n")

history = []

while True:
    try:
        user_input = input("\n[你]: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            break
            
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for q, a in history:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": user_input})
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.05
            )
            
        response = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True).strip()
        print(f"\n[数字分身 14B]: {response}\n")
        history.append((user_input, response))
        if len(history) > 5:
            history.pop(0)
    except KeyboardInterrupt:
        break

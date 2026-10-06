import json
import re
import sys

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

QQ_MSG_PATH = r"C:\Users\16706\.gemini\antigravity\scratch\my_qq_messages.json"
QZONE_PATH = r"C:\Users\16706\.gemini\antigravity\scratch\qzone_posts.json"
OUTPUT_CHAT_JSONL = r"C:\Users\16706\.gemini\antigravity\scratch\train_chat.jsonl"
OUTPUT_POSTS_JSONL = r"C:\Users\16706\.gemini\antigravity\scratch\train_posts.jsonl"

# Common noise patterns
SYSTEM_PATTERNS = [
    r"我们已成功添加为好友.*",
    r".*拍了拍.*",
    r".*撤回了一条消息.*",
    r"\[动画表情\]",
    r"\[图片\]",
    r"\[语音\]",
    r"\[视频\]",
    r"\[红包\]",
    r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+",
]

EMOJI_PATTERN = re.compile(r"\[em\]e\d+\[/em\]")

def clean_text(text: str) -> str:
    if not text:
        return ""
    # Strip QQ custom emoji code like [em]e120[/em]
    text = EMOJI_PATTERN.sub("", text)
    # Strip extra trailing/leading whitespaces per line, but PRESERVE internal single/double spaces!
    # Normalize multiple consecutive spaces to a single space if it's crazy wide, but keep spaces between clauses.
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text

def is_system_or_noise(text: str) -> bool:
    if not text or len(text.strip()) == 0:
        return True
    for pat in SYSTEM_PATTERNS:
        if re.match(pat, text.strip()):
            return True
    return False

def clean_chat_data():
    with open(QQ_MSG_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    dialogues = data.get("dialogue_pairs", [])
    cleaned_pairs = []
    
    for pair in dialogues:
        prompt = clean_text(pair.get("prompt", ""))
        response = clean_text(pair.get("response", ""))
        
        # Filter conditions
        if not prompt or not response:
            continue
        if is_system_or_noise(prompt) or is_system_or_noise(response):
            continue
        # If response is too short and meaningless (like single punctuation or '1')
        if len(response) <= 1 and response not in ["好", "行", "对", "没"]:
            continue
            
        cleaned_pairs.append({
            "instruction": prompt,
            "output": response
        })
        
    with open(OUTPUT_CHAT_JSONL, "w", encoding="utf-8") as out:
        for item in cleaned_pairs:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    return len(dialogues), len(cleaned_pairs)

def clean_posts_data():
    with open(QZONE_PATH, "r", encoding="utf-8") as f:
        posts = json.load(f)
        
    cleaned_posts = []
    for p in posts:
        content = clean_text(p.get("content", ""))
        if not content:
            continue
        if len(content) < 5:  # Ignore ultra short meaningless posts like '...'
            continue
        if is_system_or_noise(content):
            continue
            
        cleaned_posts.append({
            "instruction": "说说你此时的想法、心情或生活碎碎念",
            "output": content
        })
        
    with open(OUTPUT_POSTS_JSONL, "w", encoding="utf-8") as out:
        for item in cleaned_posts:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    return len(posts), len(cleaned_posts)

if __name__ == "__main__":
    raw_chat_cnt, clean_chat_cnt = clean_chat_data()
    raw_post_cnt, clean_post_cnt = clean_posts_data()
    print(f"Chat: raw {raw_chat_cnt} -> cleaned {clean_chat_cnt}")
    print(f"Posts: raw {raw_post_cnt} -> cleaned {clean_post_cnt}")

#pragma once
#include <string>
#include <vector>
#include <unordered_map>

/**
 * @brief LLaMA BPE 分词器
 * 负责在人类字符串与大模型数字 Token ID 之间进行双向互译 (Encode / Decode)
 */
class Tokenizer {
public:
    int vocab_size;                                   // 词表总容量 (默认 32000)
    int max_token_length;                             // 最长单个 Token 的字符数
    std::vector<std::string> vocab;                   // ID -> 单词文本 (解码专用)
    std::vector<float> vocab_scores;                  // 每个词元的 BPE 优先级打分
    std::unordered_map<std::string, int> token_to_id; // 单词文本 -> ID (编码快速查找专用)

    Tokenizer() : vocab_size(0), max_token_length(0) {}

    // 从二进制 tokenizer.bin 加载词典
    bool load(const std::string& tokenizer_path, int vocab_size = 32000);

    // 将 Token ID 解码为对应的文本字符串
    std::string decode(int token_id) const;

    // 将输入的文本字符串按 BPE 贪心合并规则编码为 Token ID 数组
    std::vector<int> encode(const std::string& text) const;
};

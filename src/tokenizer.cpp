#include "tokenizer.h"
#include <fstream>
#include <iostream>

bool Tokenizer::load(const std::string& tokenizer_path, int vocab_size_) {
    vocab_size = vocab_size_;
    std::ifstream file(tokenizer_path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[错误] 无法打开词表文件: " << tokenizer_path << std::endl;
        return false;
    }

    // 1. 读取最前方的 4 字节：最长 Token 字符长度
    file.read(reinterpret_cast<char*>(&max_token_length), sizeof(int));

    vocab.resize(vocab_size);
    vocab_scores.resize(vocab_size);
    token_to_id.clear();

    // 2. 依次读取 32,000 个词元的 (打分, 长度, 字符串)
    for (int i = 0; i < vocab_size; i++) {
        float score = 0.0f;
        int len = 0;
        file.read(reinterpret_cast<char*>(&score), sizeof(float));
        file.read(reinterpret_cast<char*>(&len), sizeof(int));

        std::string piece(len, '\0');
        file.read(piece.data(), len);

        vocab[i] = piece;
        vocab_scores[i] = score;
        token_to_id[piece] = i; // 构建 O(1) 快速反向哈希表
    }

    std::cout << "[成功] Tokenizer 词典加载完毕，共装载 " << vocab_size << " 个词元！" << std::endl;
    return true;
}

std::string Tokenizer::decode(int token_id) const {
    if (token_id < 0 || token_id >= vocab_size) {
        return "";
    }
    // 特殊字符如 <s> 和 </s> 不需要原样打在屏幕上
    if (token_id == 1 || token_id == 2) {
        return "";
    }
    return vocab[token_id];
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> tokens;
    if (text.empty()) {
        return tokens;
    }

    // 1. 初始阶段：将输入的每个字符先映射为单字 Token
    for (char c : text) {
        std::string s(1, c);
        auto it = token_to_id.find(s);
        if (it != token_to_id.end()) {
            tokens.push_back(it->second);
        } else {
            // 兜底方案：映射为 LLaMA 单字节 Token (<0xXX>)
            unsigned char uc = static_cast<unsigned char>(c);
            tokens.push_back(static_cast<int>(uc) + 3);
        }
    }

    // 2. BPE 贪心合并阶段：反复寻找当前相邻两两配对中合并得分最高的 pair
    while (tokens.size() >= 2) {
        float best_score = -1e10f;
        int best_idx = -1;
        int best_token = -1;

        for (size_t i = 0; i < tokens.size() - 1; i++) {
            std::string pair_str = vocab[tokens[i]] + vocab[tokens[i + 1]];
            auto it = token_to_id.find(pair_str);
            if (it != token_to_id.end()) {
                int tid = it->second;
                if (vocab_scores[tid] > best_score) {
                    best_score = vocab_scores[tid];
                    best_idx = static_cast<int>(i);
                    best_token = tid;
                }
            }
        }

        // 如果找不到任何可以在词表中合并的相邻对，合并结束！
        if (best_idx == -1) {
            break;
        }

        // 贪心合并得分最高的这一对
        tokens[best_idx] = best_token;
        tokens.erase(tokens.begin() + best_idx + 1);
    }

    return tokens;
}

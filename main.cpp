#include "loader.h"
#include "tokenizer.h"
#include <iostream>
#include <chrono>

int main() {
    std::cout << "==================================================" << std::endl;
    std::cout << "      🚀 Mini-LLaMA C++20 自研大模型推理引擎      " << std::endl;
    std::cout << "==================================================" << std::endl;

    // 1. 加载 15.2M 权重模型
    LLaMAModel model;
    if (!load_model("stories15M.bin", model)) {
        return 1;
    }

    // 2. 加载 BPE 分词器
    Tokenizer tokenizer;
    if (!tokenizer.load("tokenizer.bin", model.config.vocab_size)) {
        return 1;
    }

    // 3. 设定我们的起始 Prompt 故事开头
    std::string prompt = "One day, a little dog";
    std::cout << "\n[输入 Prompt]: \"" << prompt << "\"" << std::endl;
    std::cout << "[模型续写输出]: " << std::flush;

    // 将人类输入编码为 Token ID 数组，并在最前面插入 <s> 开头标记 (ID = 1)
    std::vector<int> prompt_tokens = tokenizer.encode(prompt);
    prompt_tokens.insert(prompt_tokens.begin(), 1);

    // 4. 自回归连续生成循环 (Autoregressive Generation Loop)
    int max_gen_len = 80; // 最大生成 Token 数量
    Tensor logits(1, model.config.vocab_size);

    int current_token = prompt_tokens[0];
    auto start_time = std::chrono::high_resolution_clock::now();
    int generated_count = 0;

    for (size_t pos = 0; pos < model.config.seq_len; pos++) {
        // (1) 执行前向传播计算
        forward(model, current_token, pos, logits);

        int next_token = 0;
        if (pos + 1 < prompt_tokens.size()) {
            // 如果还在 Prompt 预填充阶段，下一个 Token 直接从 Prompt 队列取
            next_token = prompt_tokens[pos + 1];
        } else {
            // 进入自主生成阶段：贪心采样 (ArgMax 选取得分最高的最优词)
            float max_score = logits(0, 0);
            for (int i = 1; i < model.config.vocab_size; i++) {
                if (logits(0, i) > max_score) {
                    max_score = logits(0, i);
                    next_token = i;
                }
            }
            generated_count++;
        }

        // 实时打出当前词元文字！
        std::cout << tokenizer.decode(current_token) << std::flush;

        // 遇到 </s> 结束标记 (ID = 2)，模型自主决定讲完故事下播
        if (next_token == 2) {
            break;
        }

        current_token = next_token;

        if (generated_count >= max_gen_len) {
            break;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;

    std::cout << "\n\n==================================================" << std::endl;
    std::cout << "[生成统计] 生成词数: " << generated_count << " tokens" << std::endl;
    std::cout << "[耗时统计] 总耗时: " << elapsed.count() << " 秒" << std::endl;
    std::cout << "[推理速度] " << (generated_count / elapsed.count()) << " tokens/sec" << std::endl;
    std::cout << "==================================================" << std::endl;

    return 0;
}

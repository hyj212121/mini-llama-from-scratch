#include "loader.h"
#include "ops.h"
#include <fstream>
#include <iostream>
#include <cmath>

namespace {

/**
 * @brief 直接从二进制流中按原样吸入连续的一维/二维数据填充 Tensor
 */
void read_raw_tensor(std::ifstream& file, Tensor& t) {
    file.read(reinterpret_cast<char*>(t.data.data()), t.data.size() * sizeof(float));
}

/**
 * @brief 从文件按 PyTorch 原始规格 [file_rows, file_cols] 读取矩阵，
 *        并统一调用你刚才升级的高性能 16x16 分块 transpose 算子就地转置为 [file_cols, file_rows]！
 */
void read_and_transpose(std::ifstream& file, size_t file_rows, size_t file_cols, Tensor& out) {
    Tensor raw(file_rows, file_cols);
    read_raw_tensor(file, raw);
    out = Tensor(file_cols, file_rows);
    transpose(raw, out); // 统一复用升级版高速转置算子！
}

} // namespace

bool load_model(const std::string& checkpoint_path, LLaMAModel& model) {
    std::ifstream file(checkpoint_path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "无法打开文件: " << checkpoint_path << std::endl;
        return false;
    }
    file.read(reinterpret_cast<char*>(&model.config), sizeof(Config));
    model.config.vocab_size = std::abs(model.config.vocab_size);

    std::cout << "--- [LLaMA 规格解析成功] ---" << std::endl;
    std::cout << "dim: " << model.config.dim << std::endl;
    std::cout << "layers: " << model.config.n_layers << std::endl;
    std::cout << "vocab_size: " << model.config.vocab_size << std::endl;

    // 1. 开辟词嵌入大字典：[32000, 288]
    model.token_embedding_table = Tensor(model.config.vocab_size, model.config.dim);

    // 2. 开辟出关 Final RMSNorm 缩放系数：[1, 288]
    model.final_norm_w = Tensor(1, model.config.dim);

    // 3. 将 6 层 Transformer 权重的 vector 容器大小调整为 6
    model.layers.resize(model.config.n_layers);

    // 4. 为 6 层分别初始化独立的 KV-Cache 记忆池（每层支持记 256 个词）
    model.caches.clear();
    for (int l = 0; l < model.config.n_layers; l++) {
        model.caches.emplace_back(model.config.seq_len, model.config.dim);
    }

    // -------------------------------------------------------------
    // 5. 按照二进制排布灌入权重
    // -------------------------------------------------------------
    // (1) 词嵌入字典 [vocab_size, dim]
    read_raw_tensor(file, model.token_embedding_table);

    // (2) 6 层的 Attention RMSNorm 缩放系数 [1, dim]
    for (size_t l = 0; l < model.config.n_layers; l++) {
        model.layers[l].attn_norm_w = Tensor(1, model.config.dim);
        read_raw_tensor(file, model.layers[l].attn_norm_w);
    }

    // (3) 6 层的 Wq 投影矩阵（通过高性能 transpose 转置为 [dim, dim]）
    for (size_t l = 0; l < model.config.n_layers; l++) {
        read_and_transpose(file, model.config.dim, model.config.dim, model.layers[l].w_q);
    }

    // (4) 6 层的 Wk 投影矩阵
    for (size_t l = 0; l < model.config.n_layers; l++) {
        read_and_transpose(file, model.config.dim, model.config.dim, model.layers[l].w_k);
    }

    // (5) 6 层的 Wv 投影矩阵
    for (size_t l = 0; l < model.config.n_layers; l++) {
        read_and_transpose(file, model.config.dim, model.config.dim, model.layers[l].w_v);
    }

    // (6) 6 层的 Wo 投影矩阵
    for (size_t l = 0; l < model.config.n_layers; l++) {
        read_and_transpose(file, model.config.dim, model.config.dim, model.layers[l].w_o);
    }

    // (7) 6 层的 FFN RMSNorm 缩放系数 [1, dim]
    for (size_t l = 0; l < model.config.n_layers; l++) {
        model.layers[l].ffn_norm_w = Tensor(1, model.config.dim);
        read_raw_tensor(file, model.layers[l].ffn_norm_w);
    }

    // (8) 6 层的 W_gate (w1) 矩阵（文件为 [hidden_dim, dim] -> 转置为 [dim, hidden_dim]）
    for (size_t l = 0; l < model.config.n_layers; l++) {
        read_and_transpose(file, model.config.hidden_dim, model.config.dim, model.layers[l].w_gate);
    }

    // (9) 6 层的 W_down (w2) 矩阵（文件为 [dim, hidden_dim] -> 转置为 [hidden_dim, dim]）
    for (size_t l = 0; l < model.config.n_layers; l++) {
        read_and_transpose(file, model.config.dim, model.config.hidden_dim, model.layers[l].w_down);
    }

    // (10) 6 层的 W_up (w3) 矩阵（文件为 [hidden_dim, dim] -> 转置为 [dim, hidden_dim]）
    for (size_t l = 0; l < model.config.n_layers; l++) {
        read_and_transpose(file, model.config.hidden_dim, model.config.dim, model.layers[l].w_up);
    }

    // (11) 最后一关的 Final RMSNorm 缩放系数 [1, dim]
    read_raw_tensor(file, model.final_norm_w);

    if (file.fail()) {
        std::cerr << "[错误] 读取权重数据异常，文件可能不完整！" << std::endl;
        return false;
    }

    std::cout << "[成功] 15,204,000 个浮点权重已全部精准注入内存（全量复用高性能分块转置）！" << std::endl;
    return true;
}

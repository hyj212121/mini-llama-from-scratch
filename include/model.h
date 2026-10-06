#pragma once
#include "tensor.h"
#include <cstddef>

/**
 * @brief 单层 Transformer Block 所需的全部 9 组静态权重集合
 */
struct TransformerBlockWeights {
    // 1. Attention (多头自注意力) 分支的权重
    Tensor attn_norm_w; // Attention 输入归一化缩放系数 [1, d]
    Tensor w_q;         // Query 提问投影矩阵 [d, d]
    Tensor w_k;         // Key 键特征投影矩阵 [d, d]
    Tensor w_v;         // Value 内容投影矩阵 [d, d]
    Tensor w_o;         // Output 多头汇聚融合矩阵 [d, d]

    // 2. FFN (SwiGLU 门控前馈网络) 分支的权重
    Tensor ffn_norm_w;  // FFN 输入归一化缩放系数 [1, d]
    Tensor w_gate;      // 门控升维矩阵 [d, d_ffn]
    Tensor w_up;        // 内容升维矩阵 [d, d_ffn]
    Tensor w_down;      // 降维压缩矩阵 [d_ffn, d]
};

/**
 * @brief 键值缓存区 (KV-Cache)
 * 
 * 物理意义：
 * - 避免在自回归（逐字解码）生成阶段对历史 Token 重复进行矩阵投影运算
 * - 预先在堆内存中开辟最大上下文窗口大小 [max_seq_len, dim] 的固定缓冲区
 * - 每一轮生成只需计算当前 1 个新词的 K 和 V，追加写入对应行即可
 */
struct KVCache {
    Tensor key_cache;   // 历史 Key 缓存矩阵，形状为 [max_seq_len, dim]
    Tensor value_cache; // 历史 Value 缓存矩阵，形状为 [max_seq_len, dim]

    // 构造函数：初始化指定容量的连续内存缓冲区
    KVCache(size_t max_seq_len, size_t dim)
        : key_cache(max_seq_len, dim), value_cache(max_seq_len, dim) {}
};

/**
 * @brief LLaMA 模型出厂规格配置说明书 (对应 stories15M.bin 最前面的 28 字节)
 * 
 * 物理内存对齐：7 个 32位整型 (int32_t)，共 7 * 4 = 28 字节
 * 直接通过二进制文件流读取即可瞬间完美反序列化
 */
struct Config {
    int dim;        // 288:   隐藏层特征维度（每个单词在模型内用 288 个 float 向量表示）
    int hidden_dim; // 768:   FFN (SwiGLU) 升维特征维度（中间临时升维到 768 提取特征）
    int n_layers;   // 6:     Transformer Block 堆叠层数（整台大模型共有 6 层）
    int n_heads;    // 6:     Query 注意力头数量（每个头平分 288 / 6 = 48 维）
    int n_kv_heads; // 6:     Key/Value 注意力头数量（为 6 说明采用标准多头注意力 MHA）
    int vocab_size; // 32000: 词表总容量（包含 32,000 个常用英文单词与词元编号）
    int seq_len;    // 256:   最大上下文序列长度（单次对话最多支持记忆 256 个连续 Token）
};

/**
 * @brief 完整 6 层 LLaMA 大模型物理内存容器
 */
struct LLaMAModel {
    Config config;                               // 1. 出厂铭牌参数卡（记录层数、维度、头数等规格）
    Tensor token_embedding_table;                // 2. 词嵌入大字典 [vocab_size, dim]：把单词 ID 查表变成 288 维初始向量
    std::vector<TransformerBlockWeights> layers; // 3. 6 层 Transformer Block 的全部静态权重（每层 9 个独立矩阵）
    Tensor final_norm_w;                         // 4. 预测前最后一关的 Final RMSNorm 归一化权重 [1, dim]
    std::vector<KVCache> caches;                 // 5. 6 层配套的独立 KV-Cache 记忆池（每层维护一块专属长短期记忆）
};


/**
 * @brief 执行单层完整 Transformer 块计算
 * 
 * @param x         输入/输出张量 [seq_len, dim]，原地计算并更新
 * @param pos       当前输入批次在整个对话序列中的起始全局绝对时间步 (0-indexed)
 * @param w         当前层的只读权重集合
 * @param cache     当前层的可变键值缓存对象 (KVCache&)
 * @param n_heads   多头注意力的头数 (默认为 2)
 */
void transformer_block(Tensor& x, size_t pos, const TransformerBlockWeights& w, KVCache& cache, size_t n_heads = 2);

void forward(LLaMAModel& model, int token_id, size_t pos, Tensor& logits);
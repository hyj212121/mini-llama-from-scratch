# Mini-LLaMA & Digital Clone (数字分身)

> **一个大学工科生与 AI 结对编程（Pair Programming）的硬核折腾实录：**  
> 从零手写 C++20 Transformer 推理引擎（零第三方推理库依赖，手撕 Cache-Blocked 矩阵乘与 BPE 分词），到扒取个人 QQ 真实语料，在云端 32GB 显存上微调 Qwen2.5-14B，打造一个说话习惯用空格代替标点、带着真实校园记忆的数字克隆人。

---

## 🛠️ 项目是怎么折腾出来的？

- **人类指挥官（作者）**：提出核心需求，拍板技术路线，贡献 1000+ 条真实生活与聊天语料，决策模型选型与风格对齐原则。
- **AI 结对助手**：承担全部 C++20 底层算子实现、数据清洗正则管线编写、云端 SSH 自动化训练与权重同步。

---

## 🌟 核心成果

1. **C++20 原生推理引擎 (`mini_llama`)**：
   - 不调用 PyTorch C++、ONNXRuntime，纯手写 RMSNorm、RoPE、SwiGLU、Attention。
   - 实现针对 CPU L1 缓存优化的 16x16 分块转置矩阵乘法（Cache-Blocked GEMM）。
   - 纯手工实现 UTF-8 Byte-Fallback BPE 分词器，支持任意汉字与符号解码。
2. **14B 专属数字分身（蒸馏的我）**：
   - 扒取并清洗个人真实 QQ 对话与空间说说（1073 组原生语料）。
   - **誓死保留说话风格**：坚决不自动补逗号句号，完整保留聊天用空格呼吸停顿的真实生活习惯。
   - 在 AutoDL 32GB 显卡上对 Qwen2.5-14B-Instruct 进行全血 LoRA 微调，彻底粉碎官方客服腔，注入真实工科生灵魂。

---

## 🧠 实测生成效果对比

微调后的 14B 分身展现出强烈的个人风格与真实生活记忆涌现：

```text
[问]: 转专业去计科的事情打听得怎么样了
[14B 分身]: 和教生办主任说了但没给回复

[问]: 走啊 晚上去不去食堂吃饭
[14B 分身]: 我一个人不敢去

[问]: 学校这破网络到底有多搞心态
[14B 分身]: 连个网页都打不开

[问]: 说说你此时的想法、心情或生活碎碎念
[14B 分身]: 这下可以无脑把所有钱投入科研了
```

---

## 📂 仓库目录结构

```text
mini-llama-from-scratch/
├── CMakeLists.txt            # CMake 构建脚本 (C++20 标准)
├── main.cpp                  # C++20 推理主入口
├── include/                  # 核心 C++ 头文件
│   ├── tensor.h              # 连续内存 2D Tensor 容器
│   ├── ops.h                 # 算子声明 (RMSNorm, RoPE, SwiGLU, Matmul 等)
│   ├── model.h               # LLaMA / Qwen Transformer 核心模型类
│   ├── loader.h              # 纯二进制模型权重解析器 (.bin)
│   └── tokenizer.h           # 字节回退 BPE 分词器
├── src/                      # C++ 实现源码
│   ├── ops.cpp               # 底层数学算子与 Cache-Blocked 矩阵乘
│   ├── model.cpp             # 前向传播 (Forward Pass)
│   ├── loader.cpp            # 二进制权重快速映射
│   └── tokenizer.cpp         # 分词与编码解码
├── scripts/                  # 数据清洗与模型训练脚本
│   ├── clean_dataset.py      # QQ 聊天与空间动态清洗管线
│   ├── train_qwen14b_lora.py # 云端 14B QLoRA 训练脚本
│   └── chat_clone_14b.py     # 终端即时对话测试脚本
└── weights/                  # 模型权重目录 (Git LFS)
    └── my_clone_qwen14b_lora # 专属 14B LoRA 权重 (~263MB)
```

---

## 🛠️ C++ 推理引擎编译与运行

### 1. 环境需求
- 支持 C++20 的现代编译器（MSVC 2022+ / GCC 11+ / Clang 14+）
- CMake $\ge 3.20$

### 2. 编译步骤
```bash
# 生成构建文件
cmake -B build -DCMAKE_BUILD_TYPE=Release

# 执行编译
cmake --build build --config Release
```

### 3. 运行推理
```bash
# 运行 C++ 原生引擎进行文本续写
./build/Release/mini_llama.exe
```

---

## 🚀 数据清洗与 14B 微调管线

### 1. 数据清洗（保留空格呼吸感）
```bash
python scripts/clean_dataset.py
```
将非结构化的 QQ 导出消息与空间日志清洗为标准的指令微调 JSONL 格式（`instruction` / `output`），同时过滤系统垃圾和表情代码。

### 2. 云端 LoRA 微调
```bash
python scripts/train_qwen14b_lora.py
```
使用 `peft` + `bitsandbytes` 对 Qwen2.5-14B 执行低秩适配微调，在 32GB 显存上仅耗时约 14 分钟即可收敛。

---

## 📜 许可协议
本项目采用 [MIT License](LICENSE) 开源协议。

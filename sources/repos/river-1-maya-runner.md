# River-1 专用 CPU runner 与 Project Maya

- **官方入口：** https://github.com/AtomicBot-ai/llama.cpp/tree/3b92a537b1f8a2fbc4fa476bbc07a5f72a884606/tools/river1
- **计时使用的旧 runner：** https://github.com/AtomicBot-ai/llama.cpp/tree/ebfd31e441465f0eba3e6d604d24f2d9ddfa92c1/tools/river1
- **依赖：** https://github.com/mw00/project-maya/tree/58ad9406b09306780e809c23f8ec70463f398b73
- **核对日期：** 2027-01-02。逐段通读专用 runner README、CMakeLists.txt、generate.py、pack.py、main.cpp、test-pack.py；重点核读 model.cpp 的 layer/impl、storage.h 的 dense/bank/table/transfer 路径及 Maya README 的运行、资源、许可说明。未全量审查第三方 Maya、ggml 内核或 PyTorch 原始实现。
- **通读：** 已完成（专用 runner 的上述公开文档和入口；不代表审计所有依赖）

## 代码契约及主线

- generate.py 使用原 tokenizer 和显式 BOS；C++ main 读取 JSON token id，验证范围和生成长度，逐 token 消费、greedy argmax、EOS 停止，repeat 时 reset。无通用 chat template/API。
- model.cpp 的 impl 构建 62 block 与可增长 KV，reader.start(paths,4)；step 提前提交 layer 1/30 两个 Engram 表各 24 行，attention 后先打分、再在 MLP 中 b.submit(tx,r)，同时计算 latent down 与两个 shared expert，分别等待 transfer，最终 readout 出 FP32 logits。异常 reset 文档缓存。storage.h 验证 1,536 专家顺序，按路由只读取当次 16 个 gate/up/down 切片；dense 模块按条带加载并保留。没有 CUDA 入口。
- 130 个组件不是普通分片 GGUF concat；pack.py 验证固定 recipe SHA、input SHA，按分片头偏移复制量化 tensor payload，不重做量化；支持按 15 或 4 文件重排及断点续传；四文件总量接近原始，15 文件集作者报告 673,669,498,688 B。
- 本机只执行原始 test-pack.py 的 4 个小文件测试（completed、numbered_source、resume、partial_corruption），4/4 通过，均为合成数据而非 River 推理。未下载模型、构建 C++ runner、运行 CUDA 或复现质量及速度。
- 参考测试 README 特别说明 62-block 窄 BF16 合成 fixture 的累计相对 logit L2 超 5% 严格阈值；逐块一致性与全模型累计偏差不可混同。全尺寸短测试见 [模型卡](../models/river-1-base-gguf.md)。

[知识节点](../../wiki/entities/river-1-base-gguf.md)

# AtomicChat River-1-Base-GGUF 官方模型卡与公开测量

- **模型：** https://huggingface.co/AtomicChat/River-1-Base-GGUF/tree/5ff663a96e5b8597e5dbd810aa9b374e1f34bc6d
- **原始模型：** https://huggingface.co/riverai-org/River-1-Base/tree/89ec1a28776df17cd27a4289a83b4ff00e93e298
- **发布者：** River AI Inc.（原始权重）；AtomicChat（独立转换）。Project Maya 由 Peasant Smith（@mw00）主导，不能等同于 River 原始训练团队。
- **核对日期：** 2027-01-02。完整通读上述两个固定版本 README、原始 config.json、转换版 LICENSE、逐窗口质量与速度公开 JSON、components.json 和 SHA256SUMS；源码另见 [归档](../repos/river-1-maya-runner.md)。
- **通读：** 已完成
- **许可：** [River Open Model License Agreement](https://huggingface.co/AtomicChat/River-1-Base-GGUF/blob/5ff663a96e5b8597e5dbd810aa9b374e1f34bc6d/LICENSE)，非 MIT/Apache-2.0；§10 对外发布基于该模型改进的 AI 模型名称应包含 River，§11 使用政策及 §4 再分发条件同时适用。

## 核对结果

- 2,661,500,656,025 参数，原始 BF16 约 5.32 TB；原模型卡称每 token 52.8B active non-embedding matmul 参数。转换版 130 个 GGUF：62 路由专家文件（IQ1_S，部分 down 投影 IQ2_XXS）、4 个 Engram IQ4_NL、64 个嵌入/稠密块/readout BF16/FP32。HF 文件列表实加 673,669,849,280 B（627.4 GiB），非 24 GB 显存全装载。components.json 的 original_revision 389e9223c2ad8c3585e9de647a9e0a282e9240f6 指转换仓原始文件名版本，与 River AI 原始模型 revision 89ec1a... 是不同仓库。SHA 清单 135 条，130 个组件均有对应记录；未下载巨型权重所以未重算权重 SHA。
- [速度 JSON](https://huggingface.co/AtomicChat/River-1-Base-GGUF/blob/5ff663a96e5b8597e5dbd810aa9b374e1f34bc6d/measurements/maya-speed.json)：单 Linux Xeon Platinum 8480+、12 计算线程、4 读取线程、221 GiB 可见内存，全部 CPU 推理。6 个短提示，每个生成 16 token（15 个后续解码步参与统计），90 步 / 147.07147 s = 0.611947 token/s；首输入 token 含延迟加载 70.4 s，median/p95 1.614/2.045 s，process peak RSS 54.8 GiB（不含全部 OS page cache）。平均物理读 2.04 GB/生成步，逻辑专家数据请求约 5.01 GB/token；不是裸盘速度或 GPU 吞吐。
- [质量 JSON](https://huggingface.co/AtomicChat/River-1-Base-GGUF/blob/5ff663a96e5b8597e5dbd810aa9b374e1f34bc6d/measurements/maya-quality.json)：H100 逐层 BF16 参考和 CPU Maya 输入相同 token，24×(64−8)=1,344 个位置；逐窗重算 top1 相同 1,256/1,344 = 93.45%（窗口 bootstrap 95% CI 91.59–95.16%）。多语言 611/672、代码/标记 645/672，KL 0.06674145，NLL 0.905→0.956，logit cosine 0.9994。短窗口 teacher-forcing 不能代表指令、事实、机器人或长上下文任务准确率。
- 证据边界：用户转发截图的单 A10 24 GB + 222 GiB RAM 未在上述转换版实测中确认；作者明确此 runner 无 CUDA 计算路径。4 次完整前向的不同布局逐字节一致为作者报告，未实际加载权重。没有独立复现全模型、吞吐、任务性能或真实部署。

## 对应节点

- [River-1-Base GGUF](../../wiki/entities/river-1-base-gguf.md)

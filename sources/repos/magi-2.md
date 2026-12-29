# MAGI-2 — SandAI 音视频生成推理实现

- **类型：** repo
- **链接：** <https://github.com/SandAI-org/MAGI-2>
- **固定版本：** [7d76568c](https://github.com/SandAI-org/MAGI-2/tree/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c)
- **技术博客：** <https://sand.ai/blog/magi-2>
- **权重：** [MAGI-2](https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c) · [TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED/tree/e71461270f40d2d3f0105961213ba959e06d668b)
- **核对范围：** 官方 README 全文、配置、LICENSE 与第三方许可说明、entry/pipeline/data_proxy/parallel/transformer 核心实现、HF 模型卡和仓库文件清单；官方发布博客全文（2026-11-24）。尚未找到 482B 基础模型独立完整技术报告；本文记录已发布软件与官网明示能力，不推断未公开训练细节。
- **通读：** 已完成
- **核对日期：** 2026-12-29

## 主要材料

推理路径是 torchrun 启动多卡进程，rank0 负责文本/参考媒体编码与最终解码；全体 rank 共同执行共享音视频 token 的 16 步 Euler 去噪，输出音视频文件。代码发布的是推理，而非 4T 数据、训练系统或 1080p 上采样器。配置 40 层、隐藏维 6144、36 MoE 层、16 个专家头，每头 256 专家激活 8 个；总参数 482B，约 27B active。41 个 safetensors 分片元数据之和 965,086,216,176 bytes；独立的 Qwen、视频 VAE、音频 VAE 和蒸馏解码器另取。README 原生 BF16 参考硬件 8×240GB GPU，每卡约 146 GB 权重、最长示例峰值约 233 GB；不是消费卡实测。23 个 Python 源文件 AST 解析，直接提取官方 latent_lengths、tail_frames、_snap 进行 4 组 CPU 断言，包含两种帧率/30s 与非法时长；没有运行模型。

## 许可边界

[完整许可](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/LICENSE)：自定义 MAGI Model Community License v1.0（2026-12-29）。第 I.6 与 III 节将营利机构内部试用/研发纳入商业用途，需要另行书面许可；第 V.2 禁止未经书面授权用模型、中间结果或输出（含合成数据）训练、微调或蒸馏其他模型。非商用 MAGI 自身衍生模型例外；其他组件保留各自许可。公开权重不可等同于 OSI 开源，尤其不能默认用于机器人训练数据生产。

对应 [wiki 实体](../../wiki/entities/magi-2.md)、[官方博客归档](../blogs/magi-2-scaling.md)。

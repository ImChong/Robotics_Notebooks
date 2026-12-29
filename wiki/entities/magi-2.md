---
type: entity
project_id: sandai-magi-2
project: https://sand.ai/blog/magi-2
code: https://github.com/SandAI-org/MAGI-2
weights: https://huggingface.co/sand-ai/MAGI-2
tags: [video-generation, diffusion, mixture-of-experts, non-commercial, sand-ai]
status: complete
updated: 2026-12-29
summary: "Sand.ai 开放 482B 总参数、约 27B 激活的统一音视频模型基础权重与推理代码；需要大规模显存，自定义许可限制商业使用和利用输出训练其他模型。"
original:
  - ../../sources/repos/magi-2.md
  - ../../sources/blogs/magi-2-scaling.md
sources:
  - ../../sources/repos/magi-2.md
  - ../../sources/blogs/magi-2-scaling.md
related:
  - ../methods/generative-world-models.md
  - ../comparisons/video-generation-workflow-vs-interactive-world-models.md
  - ../methods/video-generation-workflow.md
  - ../concepts/video-as-simulation.md
  - ../../roadmap/depth-wam.md
---

# MAGI-2：Sand.ai 482B 多模态音视频生成模型

## 一句话定义

用同一大型稀疏扩散 Transformer 在共享时间坐标中联合建模文本、视频和音频潜变量，直接生成带声音的视频；本次公开的是基础模型和推理实现。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| MoE | Mixture of Experts | 稀疏激活多个专家 |
| T2V | Text-to-Video | 文本生成视频 |
| I2V | Image-to-Video | 首帧条件生成 |
| R2V | Reference-to-Video | 多模态参考条件生成 |
| VAE | Variational Autoencoder | 潜变量编码解码 |
| CFG | Classifier-Free Guidance | 本次推理无需 CFG |

## 为什么重要

作为视频基础模型研究中的规模与显存案例：每 token 激活参数只影响部分计算量，不意味着其余权重不用驻留。对机器人团队而言，最大的选型限制还来自许可，不能直接把所生成的轨迹视频作为训练集。

| 版本 | 总参数 | 激活 | 输出能力 |
| --- | ---: | ---: | --- |
| 2026-08 Preview | 约 114B | 约 6B | 另一个发布版本 |
| 2026-11 旗舰发布博客 | 480B | 约 28B | 1080p 包含单独上采样 |
| 本次 12 月公开基础模型 | 482B | 约 27B | 原生保存 540p、720p，25 或 12.5 fps |

## 核心原理

官方配置为 40 层、隐藏宽 6144、前后各两层 dense、中间 36 个 MoE 层；16 个专家头，每头 256 专家，top-k 8。文、音、视频共用序列与时间轴。官方博客强调按 head 分片再局部选专家，推理实现的进程组同时承担 context parallel 和 expert parallel，dense 权重复用副本。

```mermaid
flowchart LR
    A["文本与可选首帧/参考素材"] --> B["文本编码与 VAE"]
    B --> C["共享序列与时间位置"]
    D["音视频潜空间噪声"] --> C
    C --> E["多头 MoE Transformer"]
    E --> F["16 步联合去噪"]
    F --> G["视频与音频解码"]
    G --> H["同步音视频文件"]
```

## 工程实践

公开代码基于 PyTorch 与 FlashAttention，`configs/magi2.json` 设 VAE stride 为 4×16×16、视频通道 48、音频通道 64、16 步 Euler 去噪。十秒例子在 25 fps 有 63 视频 latent 帧（解码 249 帧，加终帧复制保存250帧）；12.5 fps 为32 latent 帧、125保存帧。两者音频均 431 latent 步。代码可选原始/蒸馏视频解码，未包含官网独立 1080p 上采样。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as scripts/run_demo.sh
    participant Entry as entry.py
    participant R0 as Magi2Pipeline rank0
    participant R as 所有GPU rank
    CLI->>Entry: torchrun
    Entry->>R: 加载配置与Transformer权重
    Entry->>R0: 读取请求与参考素材
    R0->>R: 编码条件并broadcast
    loop 16 steps
        R->>R: Sequence.forward和Magi2Transformer
        R->>R: Euler更新音视频潜变量
    end
    R-->>R0: 去噪结果
    R0->>R0: TurboVAED/Wan和AudioVAE解码
    R0-->>Entry: save_video写入MP4
```

## 评测与资源

- 官方发布博客报告 4T 预训练 tokens；四任务 Video Arena 平均 Elo 998.5→1150.3，属于 11 月发布配置的作者报告，不外推为此次权重的独立评测。
- 41 个基础权重分片合计 965,086,216,176 bytes（约 965 GB / 899 GiB）；还需要文本编码器和多个 VAE。
- 官方 BF16 实现参考 8 张约 240 GB 显存 GPU，每张约 146 GB 权重，典型峰值约195 GB、30秒720p长片可达233 GB。量化/分层卸载的 vLLM-Omni 和 SGLang 是另外的部署方案，未验证消费级显卡。
- 23 个 Python 文件 AST 通过；隔离提取原文件的时长换算函数，四组 CPU 检查通过（10秒两帧率、30秒、非法时长）。没有下载大模型或运行 GPU 推理。

## 局限与风险

**公开不等于自由开源。** 官方自定义许可第 I.6/III 节规定营利机构的内部评估和商业用途需要书面授权；第 V.2 禁止未经明确授权将本模型及输出（含合成数据、特征和中间结果）用于其他模型的训练、微调或蒸馏。非商业 MAGI 自身衍生例外。第三方编码器、VAE各按其许可。训练数据、完整训练实现、此次基础模型独立技术报告以及旗舰1080p上采样器未见公开。无具身动作接口或真机验证，不是机器人控制世界模型；视频帧率也不等于生成速率。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：对照动作条件未来推演与通用音视频生成的接口和证据区别；不得默认用该模型输出训练其他模型。

- [视频生成与交互世界模型对照](../comparisons/video-generation-workflow-vs-interactive-world-models.md)
- [视频生成工作流](../methods/video-generation-workflow.md)
- [Video-as-Simulation](../concepts/video-as-simulation.md)
- [世界动作模型纵深](../../roadmap/depth-wam.md)

## 参考来源

- [官方推理代码、权重、许可核对](../../sources/repos/magi-2.md)
- [11 月官方旗舰发布博客](../../sources/blogs/magi-2-scaling.md)

## 推荐继续阅读

- [MAGI-2 官方 README 与许可](https://github.com/SandAI-org/MAGI-2)
- [官方技术博客](https://sand.ai/blog/magi-2)

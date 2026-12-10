---
type: entity
project_id: meme-wam
tags: [paper, world-action-model, memory, tsinghua, spirit-ai, ustc, sjtu, university-of-manchester]
status: complete
updated: 2026-12-10
arxiv: "2612.03426"
project: "https://thu-wangmx.github.io/MemE-WAM/"
summary: "按远近为视觉历史分配不同的时空分辨率，训练时用过去与未来的潜在转移监督整形历史表达，推理不运行该预测分支。"
original: ../../sources/papers/meme_wam_arxiv_2612_03426.md
sources:
  - ../../sources/papers/meme_wam_arxiv_2612_03426.md
related:
  - ../methods/generative-world-models.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
  - ./paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md
---

# MemE-WAM：多尺度历史与潜在转移监督 | Memory-Efficient World Action Models with Multiscale Context and Latent Transition Supervision

## 一句话定义

按远近压缩历史视觉上下文，用过去重建和未来预测约束压缩表示保留动作所需的信息，同时不在部署时运行辅助预测器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| WAM | World Action Model | 联合建模视觉世界变化和机器人动作 |
| LT | Latent Transition | 相邻帧的潜在转移，只作为训练目标 |
| VAE | Variational Autoencoder | 把连续视觉观测编码成时间序列的潜变量 |
| MoT | Mixture-of-Transformers | 对视频、动作、潜在转移设置独立专家 |

## 为什么重要

遮挡、计数或依提示复现动作要求模型保留完整历史中的关键变化；全量缓存昂贵，直接稀疏采样又可能错过短事件。该方法在有限上下文内分配精度，而非假设所有历史同等重要。

| 项目 | 信息 |
| --- | --- |
| 机构 | 清华大学、Spirit AI、中国科学技术大学、上海交通大学、曼彻斯特大学（University of Manchester） |
| 初始化 | 视频专家基于 Wan2.2-TI2V-5B；冻结视频 VAE、文本编码器与 DreamDojo 潜在动作编码器 |

## 核心机制

用因果 VAE 编码观测并保留固定锚、粗粒度长历史、两枚最近历史 latent 与当前 latent。冻结的 DreamDojo 编码器每个视角从相邻 RGB 提取 32 维目标，沿时序组成转移块。训练的掩码让动作专家只读已观测历史，不读取未来视频或潜在动作 token；辅助专家的损失仍经由共享视觉特征更新历史压缩。推理移除未来视频预测与潜在动作专家，保留历史编码；论文设置是 5 步流匹配生成 32 步动作，执行前 16 步再规划。

```mermaid
flowchart LR
    O["历史 RGB"] --> V["因果 VAE 与多尺度压缩"]
    V --> A["动作专家输出动作段"]
    O --> D["冻结编码器：相邻帧转移目标"]
    V --> L["仅训练：过去转移与未来转移"]
    D --> L
    L --> V
    V --> F["仅训练：未来视频预测"]
```

## 工程实践与局限

在相同视觉 token 预算下比较均匀抽帧和多尺度压缩，再通过短时显著提示与较长遮挡的消融判断保留了哪些信息。分别记录压缩历史长度、动作段推理时延及实际发动作节拍。

**源码运行时序图：不适用。** 官方页面的 Code 与 Model 均待发布，现有视频和论文图不能替代源码或运行验证。

### 源码运行时序图

**不适用**：官方入口 https://github.com/Thu-WangMX/MemE-WAM 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 评测与对比

- RMBench 9 项，每项 100 次，平均 **87.0%**；RoboMME 16 项、每项 50 个固定留出测试，平均 **69.5%**。RoboMME 同长历史配置加 LT 从 **59.25%** 到 **69.50%**；同 token 预算的均匀采样加 LT 为 66.88%。
- Franka Panda 的三项记忆操作，每项 20 次，逐项为 **65%、90%、75%**，平均 **76.7%**，对照 LingBot-VA 为 60.0%；只是使用预定义初始化的有限测试。
- 论文在 RTX 4090D 上对 RMBench 的 32 步动作段测 30 次，默认 **244 ms** vs LingBot-VA 687 ms；同用编译和速度缓存 **127 ms** vs 511 ms。加速设置下 MemE-WAM 成功率为 **86.7%**，不是默认 87.0%。比值是动作段推理，不是机械臂闭环频率。
- RoboMME 中 75 个 VAE latent 的长历史从 576 tokens 压至 72 tokens，延迟从 281 降至 241 ms，但成功率由 69.5% 到 46.4%；压缩不是无损。

## 结论

收益主要来自保留长历史、提高单位 token 的信息量及训练期塑形，并非推理阶段额外 rollout。

- 测短事件、计数与遮挡，确保压缩未丢掉决定性证据。
- 同时比较成功率和时延，报告编译及缓存状态。
- 没有公开权重和代码，先以论文的方法与指标口径做参考。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md) · [动作分块](../methods/action-chunking.md)
- [操作任务](../tasks/manipulation.md) · [LingBot-VA](paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md)

## 参考来源

- [论文与项目归档](../../sources/papers/meme_wam_arxiv_2612_03426.md)

## 推荐继续阅读

- [官方项目页](https://thu-wangmx.github.io/MemE-WAM/)

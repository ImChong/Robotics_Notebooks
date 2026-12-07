---
type: entity
project_id: diffusionpond
arxiv: "2612.03900"
project: https://zhenglin-cheng.com/diffusion_pond/
code: https://github.com/Tencent-TEXCH/DiffusionPOND
tags: [paper, zju, tencent, diffusion, reinforcement-learning, video-generation]
status: complete
updated: 2026-12-07
summary: "在部署用的少步扩散生成器上直接进行在线强化学习，以自采样的高低分分布为目标，减少 rollout 求值次数并避免强化后再蒸馏的收益损失。"
sources:
  - ../../sources/papers/diffusionpond-arxiv-2612-03900.md
  - ../../sources/repos/tencent-texch-diffusionpond.md
original:
  - ../../sources/papers/diffusionpond-arxiv-2612-03900.md
related:
  - ../methods/video-generation-workflow.md
  - ../methods/reinforcement-learning.md
---

# DiffusionPOND：少步扩散模型的可扩展在线强化学习 / DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step Diffusion Models

## 一句话定义

先用少步生成器自己出候选，再用黑盒奖励给候选排位；用更新中的高分、低分分布训练同一个少步生成器，而不是先把慢模型强化一遍再压成快模型。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的含义 |
|---|---|---|
| NFE | Number of Function Evaluations | 生成样本时调用模型的次数，不能直接换算成端到端延迟 |
| EMA | Exponential Moving Average | 在线生成器的指数滑动平均，用作采样参考 |
| DMD | Distribution Matching Distillation | 相关的分布匹配估计方式；此处目标随参考策略变化 |
| LoRA | Low-Rank Adaptation | 图像与 Wan2.1 实验中训练和分发的低秩适配器 |

## 核心信息

- Zhenglin Cheng 等，浙江大学、上海创智学院、西湖大学、腾讯与 MBZUAI，2026-12-02 arXiv v1。
- 论文覆盖图像、双向视频、视听联合生成、自回归视频，不评测机器人动作或世界模型是否遵循物理约束。
- 代码公开；模型卡提供图像与两款 Wan2.1 的 LoRA，不是完整基础权重。

## 为什么重要

如果部署只允许 4 次模型求值，让 RL 用几十步出样，再把已经强化的生成器蒸馏回 4 步，既提高采样成本又可能丢掉奖励。DiffusionPOND 对已有少步初始化直接优化，能使用不可微奖励；**不需要固定教师并不等于不需要少步初始化**。

## 核心原理

1. EMA 参考按同一提示生成一组候选，经黑盒打分后分为 top-k 与 bottom-k 两组。奖励只参与排序，不对奖励模型反传。
2. 用加噪样本训练两个流匹配 critic，分别估计正、负样本分布在各噪声时刻的分数。它们估计分布，而非拟合奖励数值。
3. 用一项反向 KL 的分布匹配代理，让在线分布与负分布的混合接近正分布；在在线样本的梯度中体现吸引与对比。生成器不需要计算显式策略似然。
4. 更新生成器，再把其参数以 EMA 软更新给参考策略；下一轮排名基于新的参考生成样本。可选择较短 rollout 或缓存重放以降低成本，不应把两者和最终评测 NFE 混为一谈。

```mermaid
flowchart LR
    P["少步生成器"] --> E["EMA 参考出候选"]
    E --> R["黑盒奖励按提示排序"]
    R --> S["高分候选与低分候选"]
    S --> C["训练正负分布 critic"]
    C --> M["分布匹配更新生成器"]
    P --> M
    M --> P
```

## 工程实践

- 先固定提示、种子、推理分辨率和 NFE，与同一 rCM 起点对照；奖励之外单独比较动作连贯性、语义匹配和人工偏好。不要用推理 NFE 推算完整流水线耗时。
- 1.3B 官方 README 提供单机 8 GPU 入口和论文 4×8 配置；14B 对照用 32 GPU、480×480 两步 rollout 训练，随后 1280×720 四步生成做评测。
- 官方权重是适配器。复用时区分基础 Wan2.1、少步 rCM 初始化、POND 适配器，以及各自的许可。这里仅核验源码和模型卡，未复训或推理。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Entry as visual_rl.train
    participant Trainer as POND runner 与 loop
    participant Wan as Wan T2V backend
    participant Judge as VideoReward
    participant Update as flow matching 与生成器更新
    Entry->>Trainer: 解析配置并初始化训练组件
    Trainer->>Wan: 采样 EMA 候选和在线样本
    Wan->>Judge: 对候选视频打分
    Judge-->>Trainer: 返回奖励供组内排序
    Trainer->>Update: 更新高低分 critic 并匹配生成分布
    Update-->>Trainer: 更新参数并软更新 EMA 参考
```

## 实验与评测

| 原文 | 对照与结果 | 读法 |
|---|---|---|
| 表 3 | Wan2.1-T2V 1.3B，4 NFE：rCM 83.70 → DiffusionPOND 84.25 | VBench 总分 +0.55；并非各项指标都第一 |
| 表 5 | Wan2.1-T2V 14B：对 4-NFE rCM 的四维评分均值约 2.895 → 3.478，相对 +20.1%；对 50-step 基础模型约 +10.9% | 100 个 VidProM 提示和两个呈现顺序，Gemini 3.8 Flash 的相对评分，不是胜率或绝对百分点 |
| 表 2 | SD3.5 文生图：40 NFE Flow-GRPO 再用 DMD2 蒸到 4 NFE，ImageReward 1.422 → 1.293（−9.1%）；先蒸馏再强化为 0.526 → 1.346 | 是指定图像指标和蒸馏配置的对照，不是所有视频蒸馏都掉 9.1% |

论文也报告 33B MiniMax-H3 的 6-NFE 音画实验，以及 Wan2.1 的自回归实验；两者的评测协议与上表不同，不能将其并成一项通用分数。

## 局限

排名依赖打分信号。论文的 GenEval 实验中，不少候选并列，组内区分度下降；模型仍可能优化打分器偏好。1.3B 的 764 GPU 小时低于数个本文基线，但并非最低；14B 的自动裁判评测不代替人评，也不能说明机器人闭环成功率。

## 结论

更稳妥的结论是：在本文的少步初始化和自动评测下，直接优化部署版本可保留后训练收益，并让 rollout 使用更少模型调用；是否值得复用，应在自己的提示、裁判和推理预算下验证。

## 关联页面

- [视频生成与编辑流程](../methods/video-generation-workflow.md)：区分画面质量、时序一致性和动作可用性。
- [强化学习](../methods/reinforcement-learning.md)：对照按回报更新策略与按排名构造目标分布。

## 参考来源

- [论文 HTML、PDF 与证据索引](../../sources/papers/diffusionpond-arxiv-2612-03900.md)
- [官方代码、固定版本和权重清单](../../sources/repos/tencent-texch-diffusionpond.md)
- [作者项目主页与成对示例](https://zhenglin-cheng.com/diffusion_pond/)

## 推荐继续阅读

- [论文 §3 和附录 D](https://arxiv.org/html/2612.03900v1)：从正负混合目标读到实际更新代理。
- [官方版本配置](https://github.com/Tencent-TEXCH/DiffusionPOND/tree/d642f14d4477bfd5932b7709262ac1b7b0c94e6a/configs/pond)：对照训练 rollout、最终采样与发布权重。

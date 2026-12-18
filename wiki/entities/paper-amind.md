---
type: entity
project_id: amind
arxiv: "2612.24836"
project: https://artificer-ai-lab.github.io/AMiND/
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-18
original:
  - ../../sources/papers/amind-arxiv-2612-24836.md
sources:
  - ../../sources/papers/amind-arxiv-2612-24836.md
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-agent-harness.md
summary: "把过去看见的关键图像细节交给动作专家，而不只在提示词里描述。"
---

# AMiND：用智能体为世界动作模型管理 KV 记忆 | Mind the Cache: Agentic KV Memory Control for World Action Models

## 一句话定义

把过去看见的关键图像细节交给动作专家，而不只在提示词里描述。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| WAM | World Action Model | 世界动作模型 |
| VLM | Vision–Language Model | 管理任务记忆的视觉语言模型 |
| KV | Key–Value | 注意力的键和值 |

## 为什么重要

当物体被遮住或被移动，当前帧不再保留原始姿态；纯文本描述也可能丢掉抓取所需的细节。

## 核心机制

智能体用外部文本记忆维护阶段、按观察校验前一步是否成功；每个动作块前把文本进度、历史关键帧的视觉 KV 和当前画面的区域标记写进工作记忆，动作专家通过原生注意力读取。

真机验证另计：ARX 双臂 Press 20/20、Cover 18/20，对照 Fast-WAM 分别为 0/20、2/20。附录 D 中，WAM 部分相对 165 ms 基线多 22 ms，但计入智能体等待后，仿真平均额外开销为每动作块 220 ms；这两种数字不等同于真机端到端时延。工作记忆最多保留三个关键帧。

```mermaid
flowchart LR
    A["当前图像与长程文本记忆"] --> B["验证阶段，选择关键帧"] --> C["写入进度、关键帧和区域 KV"] --> D["动作专家生成动作块"]
```

## 实验与评测

作者报告 RMBench 平均成功率 95.8%，RoboTwin-MeM 为 92.1%。这两个分数分别对应各自的记忆任务基准。

## 与其他工作对比

在 RMBench（Table 1，9 项记忆依赖操作任务）中，AMiND（95.8%）相对其底座 Fast-WAM（5.9%，仅看当前帧）提升显著，也高于其他记忆增强世界动作模型（MaP-WAM 83.3%、MemoryWAM 83.0%、LingBot-VA 78.2%、DiM-WAM 69.8%）、记忆增强 VLA（SimpleMemVLA 94.0%、EvoMem-VLA 80.7%、EventVLA 67.9%、MemoryVLA 41.8%）以及传统智能体管线（RoboHarness 77.2%、Orchestra 68.2%、AR-WAM 67.8%）。与通过文本/框选向策略发指令的智能体基线不同，AMiND 由 VLM 智能体维护阶段并把进度、关键帧与区域标记直接写入动作专家的原生 KV 缓存；与端到端记忆 WAM 相比，它将记忆选择逻辑解耦给外部 VLM。

## 工程实践

保留关键帧对应的时间戳、任务阶段与所用相机，单独对照当前帧、只传文本和完整工作记忆。

## 局限与风险

不能把基准分数当真机验收；记忆更新错误或关键帧选错可能将过期信息带入后续动作。

## 结论

把过去看见的关键图像细节交给动作专家，而不只在提示词里描述。 选型时以论文给定的任务、协议与证据范围为准。

## 关联页面

- [generative-world-models](../methods/generative-world-models.md)
- [robot-agent-harness](../methods/robot-agent-harness.md)

## 参考来源

- [原文与核查记录](../../sources/papers/amind-arxiv-2612-24836.md)
- [arXiv v1](https://arxiv.org/abs/2612.24836v1) · [PDF](https://arxiv.org/pdf/2612.24836v1) · [作者项目页](https://artificer-ai-lab.github.io/AMiND/)

## 推荐继续阅读

- [generative-world-models](../methods/generative-world-models.md)：对照如何设计或选择实验。
- [robot-agent-harness](../methods/robot-agent-harness.md)：对照方法的邻近技术。

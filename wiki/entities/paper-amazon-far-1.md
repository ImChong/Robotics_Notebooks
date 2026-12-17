---
type: entity
project_id: amazon-far-1
title: "FAR-1: a robotics-native omni-model | 面向机器人的原生多模态底座"
project: https://far.amazon/blog/far-1-base/
venue: "Amazon FAR Technical Report"
tags: [paper, amazon, robot-perception, world-model, multimodal, moe]
status: complete
updated: 2026-12-06
summary: "Amazon FAR 的 62B 机器人多模态底座，以快速视觉路径和离散 MoE 推理兼顾感知、语言理解与世界模型预测。"
original:
  - ../../sources/papers/far_1_amazon_technical_report_2026_12_04.md
sources:
  - ../../sources/papers/far_1_amazon_technical_report_2026_12_04.md
  - ../../sources/blogs/amazon_far_1_base.md
  - ../../sources/repos/far-1-cleaned-benchmarks.md
related:
  - ../methods/robot-visual-perception.md
  - ../methods/generative-world-models.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/vla.md
  - ./painode-294-amazonrobotics.md
  - ../queries/robot-perception-stack-selection-loop.md
---

# FAR-1: a robotics-native omni-model | 面向机器人的原生多模态底座

## 一句话定义

FAR-1 用共享视觉编码器和多任务解码器提供低延迟感知，再用离散自回归 Transformer 支持更复杂的多模态推理和预测。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| FAR | Frontier AI & Robotics | 亚马逊团队 |
| MoE | Mixture of Experts | 核心稀疏专家模型 |
| MBM | Masked Bit Modeling | 对高比特 RGB 表示做掩码比特预测，不展开巨大的 softmax |
| VLM | Vision-Language Model | 视觉语言底座，不等同于完整机器人策略 |
| VLA | Vision-Language-Action Model | 基于视觉、语言生成动作的策略 |
| ERQA | Embodied Reasoning Question Answering | 具身推理问答基准 |

## 为什么重要

FAR-1 的关键不是给感知、问答和视频预测各配一个大型模型，而是按工况分配计算：便宜的路径直接产出掩码或几何结果，复杂请求才调用大模型。全套参数约 62B，其中主干 60B、视觉编码器约 1B、解码器合计约 1B；这些数不能当每 token 激活参数或边缘设备内存预算。

## 核心机制

1. 视觉编码器接受单图、多视角或视频，按任务使用全局、帧因果或逐帧注意力。视觉解码器可直接利用连续编码特征，生成分割、深度／法线／相机参数或轻量文本。
2. 自回归主干使用分模态离散 token；RGB codebook 最多 64 bit，以掩码比特预测避免直接分类整个词表。报告还给出 14 bit 掩码、15 bit 深度码本。
3. 报告区分快速视觉、直接生成与思考生成，思考路径可调用内部视觉解码器。评测中的多阶段 harness 另有工具与调用预算，不等于基本思考模式。
4. 训练先建立编解码表示，再进行约 10T token 主干预训练；后续可强化不同用途。未来帧结果使用提高机器人视频权重的独立中训分支，不应自动解释成发布博客所有能力来自同一个可下载检查点。

```mermaid
flowchart LR
    A["图像、视频或多视角输入"] --> B["共享视觉编码器"]
    B --> C["快速路径：视觉解码器"]
    B --> D["离散模态 token 与文本条件"]
    D --> E["60B 自回归 MoE"]
    E --> F["直接回答、思考或条件预测"]
    E --> G["按任务调用视觉解码器"]
    C --> H["分割、几何或轻量文本"]
    G --> F
```

## 评测与对比

- §4.3 表 7 在复核版 ERQA 上，不思考／思考为 55.1%／69.9%；RefSpatial 为 69.5%／83.5%。对照的是其他策略的视觉语言骨干，未开启工具调用，**不是动作任务成功率**。附录 C.3 另给原始版本结果。
- §4.4 用 ABC-130k 双臂场景展示条件式多视角未来帧生成。是世界模型能力展示，不能推出闭环操作或导航成功率。
- 官方博客称约 500 台生产机器人使用 FAR-1，并给出新图像至 34-token 回答 <200 ms 的演示口径。未公布这批机器人的统一任务成功率；模型响应延迟也不是感知到执行器的端到端延迟。

## 源码运行时序图

**待核对（暂无可运行的模型代码实现）**：已核查 [`amazon-far/far-1-cleaned-benchmarks`](https://github.com/amazon-far/far-1-cleaned-benchmarks)（提交 `f99189d`）及 [官方博客](https://far.amazon/blog/far-1-base/)：当前公开仓库仅包含 ERQA、RefSpatial、Where2Place、EgoPlan-Bench2 四套基准的疑似问题标签 JSONL 列表与说明文档，不包含 FAR-1 权重、推理服务、训练或可执行评测代码，因此无法绘制可复现源码运行时序图。

## 工程实践

验收时先分开测掩码或几何误差、问答与定位、动作闭环结果。对视觉路径和推理路径分别记推理模式、硬件、精度、输入分辨率、P50/P95 延迟和工具预算。公开复核仓只能按标记排除原题，不能直接还原报告中的更正答案或重画掩码。

## 局限与风险

目前确认公开的是报告、博客及四套基准的人工复核标签；未确认 FAR-1 官方权重、训练／部署源码、公开推理服务或可复跑的模型管线。上图为报告架构，不声称源码时序已验证。报告里的算力或成本对比受硬件、工具预算和成本估算口径约束；生产部署数量不等于机器人通用控制能力验证。

## 结论

FAR-1 把高速感知和较慢的多模态推理放在同一底座里，是有工业部署背景的设计参考；此发布主要证明感知及理解，实际闭环控制需另看后续任务与数据。

## 关联页面

- [FAR-1 Manipulation](amazon-far-1-manipulation.md)：独立操作策略及 Scan Anything 工位评测。

- [机器人视觉感知](../methods/robot-visual-perception.md) · [生成式世界模型](../methods/generative-world-models.md)
- [视觉三维重建](../methods/visual-3d-reconstruction.md) · [VLA](../methods/vla.md) · [Amazon Robotics](./painode-294-amazonrobotics.md)
- [机器人视觉感知栈选型闭环知识链](../queries/robot-perception-stack-selection-loop.md)：对照快速视觉分割/几何解码路径与高延迟推理路径的分层选型。

## 参考来源

- [61 页官方报告归档](../../sources/papers/far_1_amazon_technical_report_2026_12_04.md)
- [发布博客](../../sources/blogs/amazon_far_1_base.md) · [公开评测标签仓](../../sources/repos/far-1-cleaned-benchmarks.md)

## 推荐继续阅读

- [官方报告：§2.3 双路径、§4 与附录 D 评测口径](https://far.amazon/FAR_1_tech_report.pdf)

---
type: entity
project_id: loopdrive-selectively-looped-transformers
title_en: "LoopDrive: Compact End-to-End Autonomous Driving with Selectively Looped Transformers"
tags: [paper, autonomous-driving, transformer, model-compression, afari, polyu, sjtu, tongji, bit, tsinghua]
status: complete
updated: 2026-12-17
arxiv: "2612.06316"
project: https://victorvv-1024.github.io/LoopDrive/
code: https://github.com/AFARI-Research/LoopDrive
original:
  - ../../sources/papers/loopdrive-arxiv-2612-06316.md
  - ../../sources/repos/loopdrive.md
sources:
  - ../../sources/papers/loopdrive-arxiv-2612-06316.md
  - ../../sources/repos/loopdrive.md
related:
  - ../methods/ai-model-compression.md
  - ../methods/robot-navigation-workflow.md
  - ../methods/trajectory-optimization.md
  - ./paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md
summary: "LoopDrive 选择性共享感知与轨迹生成权重，保留独立评分层；模型参数几乎减半，但同硬件前向延迟只小幅下降。"
---

# LoopDrive：通过选择性循环 Transformer 压缩端到端驾驶规划器

*LoopDrive: Compact End-to-End Autonomous Driving with Selectively Looped Transformers*

## 一句话定义

在同一帧规划里，让感知编码器和轨迹解码器重复使用共享块，同时保留不同权重的轨迹评分层。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ViT | Vision Transformer | DINOv2 ViT-S 是图像蒸馏教师 |
| LoRA | Low-Rank Adaptation | 冻结蒸馏骨干后用于驾驶适配 |
| PDMS | PDM Score | NAVSIM-v1 规划评测指标 |
| EPDMS | Extended PDM Score | NAVSIM-v2 扩展规划评测指标 |
| PPU | Parallel Processing Unit | 论文效率表使用的硬件，不是 RTX 3070 测速 |

## 为什么重要

参数少意味着模型更小，但复用同一个块反复计算未必同等幅度降低延迟。LoopDrive 把这个取舍拆到模块级：逐步修正场景表示、候选轨迹和对候选打分，不必采用相同的共享结构。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Haodi Weng、Bohan Li、Tong Zhao、Dongcheng Luo、Zhenxin Diao、Xiwu Chen、Feiyang Tan、Hangning Zhou、Hao Zhao |
| 机构 | 香港理工大学、上海交通大学、同济大学、中国传媒大学、北京理工大学、Afari Intelligent Drive、清华大学 |
| 论文 | [arXiv:2612.06316v1](https://arxiv.org/abs/2612.06316v1)，2026-12-03 提交 |
| 发布 | [项目页](https://victorvv-1024.github.io/LoopDrive/) · [Apache-2.0 代码](https://github.com/AFARI-Research/LoopDrive) · [检查点](https://huggingface.co/AFARI-Research/LoopDrive) |

## 核心机制

- **感知编码**：输入前、前左、前右、后四路相机图像和驾驶规划所需自车状态。编码器五段，首尾只跑一次，中间三段重复；常用分配为 1+2+4+2+1。这里的循环是一次规划内部的共享块求值，不是相机帧率或自车控制周期。
- **轨迹生成与排序**：用自车状态和候选查询，通过同一个解码块逐步修正候选，默认执行 8 次。层间用归一化区间条件区分迭代位置；最终保留 DrivoR 的独立评分层，从候选中选取一条轨迹。
- **两阶段训练**：先在 ImageNet 蒸馏 DINOv2，再冻结基础图像块、用秩 32 的 LoRA 适配驾驶。训练时采样循环次数，让一个模型能在部署评测时选择不同计算预算，但超出训练范围不保证继续变好。

```mermaid
flowchart LR
  D["DINOv2 图像教师"] -->|先蒸馏| E["五段共享感知编码器"]
  I["四路相机图像"] --> E
  E -->|驾驶 LoRA 适配| T["场景特征"]
  S["自车状态与轨迹查询"] --> C["共享轨迹解码块反复更新"]
  T --> C
  C --> R["未共享的评分层比较候选"]
  R --> O["输出最高分轨迹"]
```

## 源码运行时序图

固定在 [2626255](https://github.com/AFARI-Research/LoopDrive/tree/2626255371cb87053c79132b44a6f7cb38551e4d) 的 NAVSIM 评测路径。模型内部排序和外部指标评分是两件事：

```mermaid
sequenceDiagram
  autonumber
  participant S as evaluate_loopdrive.py
  participant L as NAVSIM SceneLoader
  participant A as LoopDriveAgent
  participant M as LoopDriveModel
  participant V as 官方 NAVSIM 评分进程
  S->>A: 严格载入检查点，设循环数并合并适配器
  loop 每个场景 token
    S->>L: 读取对应场景的传感器与状态输入
    L-->>S: AgentInput
    S->>A: compute_trajectory
    A->>M: DrivoR 特征构造后的 FP32 batch
    M->>M: 编码、生成候选、独立评分并取最大分
    M-->>A: 被选中的轨迹
    A-->>S: 按 token 存轨迹
  end
  S->>V: 提交预测及该划分的指标缓存
  V-->>S: 官方分数，检查是否完整及有限值
```

## 实验与评测

| 原文设置 | LoopDrive vs DrivoR／消融 | 怎么读 |
|---|---|---|
| 表 4，FP32、批量 1、单 PPU，NAVSIM-v1 trainval | 21M vs 41M；292 vs 350 GFLOPs；112.5 vs 117.8 ms；403 vs 480 MiB；PDMS 93.8 vs 93.7 | 参数少约 48%，前向仅快约 4.5%；不是端到端控制时延 |
| 表 5，navval 配对消融 | 仅循环编码器或解码器 91.0，两者都循环 91.5；也循环评分层后 90.9 | 没有证据支持把共享层一律套到评分器 |
| 表 3，NAVSIM-v2 navhard-two-stage | 无额外数据 48.6 vs 48.3；加 134k SimScale 54.0 vs 54.6 | 比较必须固定训练集；不是所有配置都赢 |
| 表 2，HUGSIM 闭环仿真，NAVSIM-v1 trainval 权重零样本 | 平均 HD-Score 37.3 vs 35.7；Extreme 30.4 vs 32.5 | 平均提高不等同于每类场景改善，更不是真车路测 |

## 与其他工作对比

- **对比基线 DrivoR**：在单 PPU FP32 batch 1 条件下，LoopDrive 参数量从 41M 降至 21M（减少约 48%），计算量从 350 GFLOPs 降至 292 GFLOPs，NAVSIM-v1 PDMS 保持 93.8 vs 93.7，但前向延迟仅从 117.8 ms 降至 112.5 ms（约 4.5%）。
- **对比全共享循环变体**：表 5 配对消融表明，仅循环感知编码器或轨迹解码器为 91.0，两者均循环为 91.5，而连同评分层一起循环后降至 90.9，说明独立评分层对候选轨迹排序仍有必要。

## 结论

这项工作的可迁移结论是按模块测试共享权重，而不是把「循环」当作通用提速开关。

- 先报告参数量、计算量、实测延迟和质量，再决定该压哪一段。
- 评估循环次数时固定数据划分、权重和报告硬件；加次数可能在训练区间内就已趋饱和。
- 用官方外部评分协议比较，不把模型内部候选分数当作道路安全指标。

## 工程实践

- 可从 `navtest-trainval-best.ckpt` 与官方 `eval_navtest.sh` 入手。需先取得对应 NAVSIM 日志和传感器数据、DINO 资产，使用固定版开发包和匹配的指标缓存。
- **已有开源代码、公开权重入口。** 本次检查源码、配置与权重文件清单，未下载模型或运行 NAVSIM/HUGSIM。代码 Apache-2.0 不自动覆盖权重与数据条款。

## 局限与风险

- 支撑结论的是 DrivoR 上的消融和仿真/代理仿真。没有这里所述的真车安全、实时闭环或跨架构保证。
- 模型效率表属于单 PPU、FP32、batch 1，不能外推到 Jetson、RTX 3070 或实际车端时钟。
- 每个评测协议要配套使用相应数据、缓存与权重。特别是 navhard 使用双阶段指标；不要和 navtest 的 PDMS 横比。

## 关联页面

- [AI 模型压缩](../methods/ai-model-compression.md)
- [机器人导航工作流](../methods/robot-navigation-workflow.md)
- [轨迹优化](../methods/trajectory-optimization.md)
- [NAVSIM 原论文](./paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md)

## 参考来源

- [arXiv v1 论文归档](../../sources/papers/loopdrive-arxiv-2612-06316.md)
- [固定版源码、项目页与模型权重归档](../../sources/repos/loopdrive.md)

## 推荐继续阅读

- [官方项目页：方法图和同场景对照](https://victorvv-1024.github.io/LoopDrive/)

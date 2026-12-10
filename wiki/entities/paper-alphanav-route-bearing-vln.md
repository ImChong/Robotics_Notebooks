---
type: entity
project_id: alphanav-route-bearing-vln
arxiv: "2611.34561"
tags: [paper, vln, navigation, imitation-learning, dagger, qwen]
status: complete
updated: 2026-12-10
summary: "AlphaNav 以 Qwen3-VL-2B 和 LoRA 预测机体系路线方位，结合 DAgger 重标注偏航或离开专家路线的状态。R2R-CE 未见建筑三种子 53.3% 成功；验证限于仿真。"
original: ../../sources/papers/alphanav_arxiv_2611_34561.md
sources:
  - ../../sources/papers/alphanav_arxiv_2611_34561.md
related:
  - ../tasks/vision-language-navigation.md
  - ../methods/robot-navigation-workflow.md
  - ../methods/dagger.md
  - ../entities/habitat-sim.md
---

# AlphaNav：基于在策略校正与路线方位的轻量连续视觉语言导航 / Compact Vision-Language Navigation in Continuous Environments via On-Policy Training and Route-Bearing Output

## 一句话定义

小模型在同一次前向里读指令、八帧记忆和当前图像：路线在画面里就跟像素路点，路线不在画面里就按相对机身的方位转身，再重新观察。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLN-CE | Vision-and-Language Navigation in Continuous Environments | 连续场景中的语言导航，本文执行离散运动原语 |
| LoRA | Low-Rank Adaptation | 只调整视觉塔、语言解码器的低秩分支及新增模块 |
| DAgger | Dataset Aggregation | 给当前策略访问的状态重标专家标签 |
| SPL | Success weighted by Path Length | 按行驶路径长度加权的成功度，与成功率分开看 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Reshad Ul Karim、Syeda Maliha Tabassum、Md. Khalilur Rhaman、Md Rashad Al Hasan Rony |
| 机构 | BRAC 大学（BRAC University）、德国电信人工智能能力中心（AI Competence Center, Deutsche Telekom AG） |
| 原文 | [arXiv:2611.34561v1](https://arxiv.org/html/2611.34561v1)，2026-11-25 |
| 平台 | Habitat-Sim 连续导航；单目 RGB 是唯一环境感知传感输入，里程计仍用于维护记忆 |

## 为什么重要

路线被遮挡或者落在视场背后时，画面上没有可标注的目标像素，但相对机身的方向仍有定义。输出坐标系因此同时影响转向方式和训练能覆盖的失败状态，不只是换一个预测头。

## 核心原理

1. **双读出互补。** Qwen3-VL-2B-Instruct 用一个序列读 8 张历史图（每张 16 token）、当前图（64 token）和指令；用相机和机身参数 FiLM 调制当前图特征。输出可见性、停止、像素热图及 24 桶机体系方位。方位按峰值桶与相邻两桶作圆均值，避免正负 180° 的线性平均错误。
2. **仿真在策略校正。** 先在训练建筑用 R2R-CE、英语 RxR-CE、EnvDrop 专家路线模仿，再在 R2R-CE 用三轮每轮 1,500 次 rollout 汇集访问状态。专家从当前位姿沿参考路线重标，在偏离时引回指定路线，而不是找一条可能与指令无关的最短路。
3. **决策与动作分开。** 停止头超过阈值时停止；路点可见且方位在前方锥内时，转向并前进 1 m（四个 0.25 m 原语）；否则按方位重定向。如果已朝向不可见路线，则小步前进后再观测。里程计达到 0.5 m 间隔才新增记忆，否则替换最新帧。

```mermaid
flowchart LR
  A["训练路线与当前策略 rollout"] --> B["逐状态重标像素与机体系方位"]
  B --> C["训练 Qwen3-VL-2B LoRA 与导航头"]
  O["指令、RGB 记忆、当前图和标定参数"] --> C
  C --> Q{"停止或路线可见？"}
  Q -->|停止| S["结束"]
  Q -->|前方可见| P["跟像素路点执行短动作段"]
  Q -->|其他| R["按机体系方位重定向"]
  P --> O
  R --> O
```

## 实验与评测

| 口径 | 作者报告 | 怎么读 |
|---|---|---|
| R2R-CE Val-Unseen | SR 53.3 ± 1.4%，SPL 49.3 ± 1.7% | 三训练种子；成功为停止在目标 3 m 内 |
| 英语 RxR-CE Val-Unseen | SR 40.8 ± 1.4%，SPL 36.4% | 3,669 条英语指令；英语训练数据已用于模仿，不是零样本新数据集 |
| 种子 42 同权重，对照扫描 | 39.7%→53.6% SR | 更换输出读法及转向规则，保持权重不变 |
| 种子 42 同推理设置，对照纯模仿 | 43.9%→49.3% SR | 独立训练对照；不要与同权重读出差值相加 |
| RTX 5070 12 GB，batch 1 | 模型中位 65 ms，峰值 4.3 GiB；闭环平均 85.7 ms/决策 | 窗口长度、模拟器开销和每次执行原语数都影响闭环；训练 30.6 GPU 小时，标签渲染另计 11.2 |

## 与其他工作对比

- 论文对照 [StreamVLN](paper-rcl-2507-05240-streamvln-streaming-vision-and-language-navigati.md) 与 [NaVILA](paper-notebook-navila-legged-robot-vision-language-action-model.md)：分别报告 52.8% 和 54.0% R2R-CE SR，AlphaNav 使用更小的骨干达到相近成功率；不同论文训练数据及测时硬件不可视为同机对照。
- 输出机体系方向的作用不同于仅生成图像平面目标像素：同权重扫描对照直接测了改变转向规则的效果，没有证明每种方位模型都优于图像路点。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

先独立验收方位、转身恢复、里程计误差和停止，不只测终点。真机还应测动作时间、碰撞约束和现场可见度，不能把仿真闭环毫秒数当作移动速度。**源码运行时序图不适用**：截至 2026-11-29 未核实作者可运行实现或适配权重，流程图依据论文。

## 局限与风险

只比较两个仿真基准及一个基座，RxR 仅英语。模型有提前停止且未接近目标、到达附近却未停止等不同失效。使用 oracle 方位与停止的 99.7% 是诊断上限；只替换停止头能让种子 42 从 53.6% 到 72.5%，不代表阈值一调可复现。试验没有证明真实碰撞安全。

## 结论

轻量策略的核心不是少用几帧，而是让机体系输出和在策略训练覆盖同一类视野外状态。

- 保留图像路点做细定位，让机体系方位解决画面外的恢复。
- 按 SR、SPL 和闭环时间独立验收，不把单次前向的时间当总执行时间。
- 优先记录提前停止与从未到过目标附近的差异，定位感知、导航和停止各自问题。

## 关联页面

- [视觉语言导航](../tasks/vision-language-navigation.md) · [导航工作流](../methods/robot-navigation-workflow.md) · [导航纵深路线](../../roadmap/depth-navigation.md)
- [DAgger](../methods/dagger.md) · [Habitat-Sim](habitat-sim.md)

## 参考来源

- [AlphaNav 原文归档](../../sources/papers/alphanav_arxiv_2611_34561.md)

## 推荐继续阅读

- [VLN-CE 原始论文](https://arxiv.org/abs/2004.02857)

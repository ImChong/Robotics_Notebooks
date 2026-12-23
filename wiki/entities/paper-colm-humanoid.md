---
type: entity
title: "CoLM：文本与空间约束驱动的人形移动操作 / CoLM: Controllable Generation for Text-Driven Humanoid Loco-Manipulation"
project_id: paper-colm-humanoid
arxiv: "2612.35354"
project: https://colm-humanoid.github.io/
venue: "ICLR 2027（作者仓库标注）"
status: complete
updated: 2026-12-23
summary: "CoLM 将人体物体交互数据经接触引导重定向，以三流扩散联合生成G1身体、物体和交互场，配合每条参考单独训练的PPO跟踪器执行。"
tags: [paper, humanoid, loco-manipulation, motion-retargeting, diffusion]
original:
  - ../../sources/papers/colm_arxiv_2612_35354.md
sources:
  - ../../sources/papers/colm_arxiv_2612_35354.md
  - ../../sources/sites/colm-humanoid-project.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./paper-hrl-stack-03-omniretarget.md
---

# CoLM：文本与空间约束驱动的人形移动操作

[论文](https://arxiv.org/abs/2612.35354) · [项目主页](https://colm-humanoid.github.io/) · [仓库（发布预告）](https://github.com/CoLM-Humanoid/CoLM)

| 项目 | 信息 |
|---|---|
| 作者 | Han Jiang、Siheng Zhao、Ting-Hsuan Chen、Yue Wang |
| 机构 | University of Southern California（南加州大学）PSI Lab |
| 版本 | arXiv v1，2026-12-21 |

## 一句话定义

CoLM 联合生成身体和物体轨迹及交互场，既能用文字指定行为，又能对物体的终点、途经点或全轨迹施加约束。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| HOI | Human–Object Interaction | 人体物体交互数据 |
| IF | Interaction Field | 对象坐标系中联系机器人关键点和物体表面的稠密空间表示 |
| PPO | Proximal Policy Optimization | 参考追踪策略训练 |
| DDIM | Denoising Diffusion Implicit Models | 生成采样器 |

## 为什么重要

身体动作可执行并不保证能保持接触，也不保证物体到指定地点。CoLM 在目标物体与机器人相对关系上提供生成和跟踪共用的监督，适合拆开比较参考质量与实际执行。

## 核心原理

- 六个公共HOI数据源（10,412段，30fps，去除43条短片）。先GMR重定向，再对齐物体位置及修复手足接触、时间平滑和足底稳定，优化允许带惩罚的非穿透松弛。
- 生成器三流Transformer分别读写身体369维、物体18维、交互场117维，共504维/帧。交互场来自15个身体点+24个物体锚点，近邻逆距加权；与正运动学重算的交互关系共同监督。训练约73.05M参数；50步DDIM采样。
- 每帧的对象姿态9维可按二值掩码在去噪前后覆盖为指定清洁值；完全约束第一帧；末端生成参考的零误差不是闭环执行误差。
- 每参考单独训练一个非对称actor-critic PPO跟踪器；actor取未来参考（1、2、8、16、32步）、相位、关节及IMU历史、起始物体位姿，输出29关节偏移。仿真200Hz物理，50Hz控制。

## 流程总览

```mermaid
flowchart LR
  A["人体与物体同步轨迹"] --> B["GMR和接触引导重定向"]
  B --> C["机器人、物体和交互场训练"]
  D["文字、物体几何、起始状态与掩码"] --> E["三流扩散生成"]
  C --> E
  E --> F["身体与物体参考"]
  F --> G["每参考训练PPO跟踪器"]
  G --> H["G1执行"]
  H -->|本体反馈| G
```

## 评测与指标

| 协议 | 作者报告 | 限制 |
|---|---|---|
| 9,130条共同可行重定向轨迹 | F1 82.5%，OmniRetarget 43.1%，GMR 28.8% | 接触标签一致性，不是真机成功率 |
| 597个留出生成片段 | Contact F1 71.2% | 生成参考 |
| 100条参考，每条1024环境 | 跟踪89.9%，HDMI 82.7%，OmniRetarget 46.0% | 每条分别训练策略，成功需完整且均值物体误差≤20cm |
| G1 六设置各20次 | 111/120（92.5%） | 每个选定参考单训跟踪器，非一个通用策略零样本 |
| HiPHI 20条跨数据集参考 | 69.7% 跟踪成功 | 原测试集89.9%，跨域仍退化 |

真机 ONNX 50Hz、HDMI栈状态/命令200Hz；仅起始时FoundationPose估计物体，未持续更新物体或根部全局定位，不用实机结果推导PD固件频率。

## 与其他工作对比

与 [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) 同样关注身体与物体空间关系，但 CoLM 用交互场同时指导扩散生成和追踪奖励。与下面 SIMON 的可编辑程序及验证器方向不同，CoLM 的生成来自学习后的联合分布。

## 工程实践与局限

先验证生成参考中手-物接触、位置误差，再验证闭环是否稳定完成。作者明确生成器主要在熟悉类别泛化，物体未被可靠抓住时跟踪器难以纠正；尚不支持精细手指灵巧操作。

### 源码运行时序图

**不适用**：仓库只有说明与素材，计划2027年1月公开检查点、数据与实现。未执行仿真或真机。

## 结论

CoLM 的价值在于同一个训练分布内的受约束参考生成，而非统一的即时通用控制器。明确区分运动学目标满足、单参考策略训练、真实执行成功三个证据层。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [动作重定向流程](../methods/robot-motion-retargeting-workflow.md)
- [OmniRetarget](./paper-hrl-stack-03-omniretarget.md)
- [移动操作纵深](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/colm_arxiv_2612_35354.md)
- [项目核对](../../sources/sites/colm-humanoid-project.md)

## 推荐继续阅读

阅读附录B表7的504维表示和附录C/D的每参考训练与真实部署条件。

---
type: method
tags: [data-generation, data-engine, simulation, mujoco, humanoid, unitree-g1, language-alignment]
status: complete
updated: 2026-12-10
related:
  - ./imitation-learning.md
  - ../concepts/motion-retargeting.md
  - ../concepts/foundation-policy.md
  - ../tasks/loco-manipulation.md
  - ./auto-labeling-pipelines.md
sources:
  - ../../sources/blogs/claw_unitree_g1_language_annotated_motion_data.md
original:
  - ../../sources/blogs/claw_unitree_g1_language_annotated_motion_data.md
summary: "CLAW (Composable Language-Annotated Whole-Body Motion Data Generation) 是一种面向人形机器人的网页交互式数据生成流水线，利用 MuJoCo 仿真和底层规划器自动生成带语言标签且符合物理约束的全身运动数据。"
---

# CLAW (宇树 G1 全身动作数据生成管线)

**CLAW** (Composable Language-Annotated Whole-Body Motion Data Generation) 是一种面向人形机器人的模块化数据生成方案。它通过将复杂的全身运动拆解为可组合的原子动作，并利用底层物理引擎 (MuJoCo) 进行轨迹生成，从而绕过了传统动捕影棚的高昂成本和重定向带来的滑步/穿模问题。

## 一句话定义

**CLAW** 将人形全身运动拆解为物理受限原子基元，通过网页时间轴组合调度并在 MuJoCo 中进行轨迹规划合成与确定性自动语言标注，产出无重定向滑步的 `(Instruction, Image, Action)` 训练数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| Retargeting | Motion Retargeting | 将人体/动物动作映射到目标机器人骨架 |

## 核心原理与主要技术路线

CLAW 的核心在于以物理受限原子基元替代跨本体动作重定向，避免人体/机器人形态差异引入的滑步与非物理抖动。

## 主要技术路线

CLAW 的工作流程可以概括为以下三个核心阶段：

```mermaid
flowchart LR
  P["1. 预定义物理约束原子动作基元<br/>(适配 Unitree G1 关节极限)"] --> S["2. 网页交互式组合调度<br/>MuJoCo 物理仿真合成全身轨迹"]
  S --> A["3. 确定性自动标注引擎<br/>生成对齐语言指令与图像动作对"]
  A --> D["VLA / 全身模仿学习训练数据"]
```

1. **动作基元定义（Atomic Motion Primitives）**：通过分析机器人（如 G1）的物理极限，预定义一组基础运动单元。
2. **交互式合成（Interactive Synthesis）**：用户通过网页界面实时调度基元，并在 MuJoCo 仿真中生成符合物理规律的全身轨迹。
3. **自动标注引擎（Auto-annotation Engine）**：基于动作状态的确定性，自动生成与轨迹对齐的语言描述，产出高质量的 (Instruction, Image, Action) 数据对。

## 工程实践与为什么重要

### 为什么重要

在具身基础策略（Foundation Policies）的训练中，**“动作轨迹 + 精准语言标签”** 的配对数据是极度稀缺的。CLAW 提供了以下价值：
- **消除重定向误差**：由于直接在机器人原生资产上生成动作，完全避免了从人类骨骼到机器人骨骼重定向带来的误差。
- **高质量标注**：自动生成的语言标签比人工后期标注更准确、粒度更细，特别适合训练视觉-语言-动作 (VLA) 模型。
- **极佳的可扩展性**：通过增加原子动作库，可以无限扩充数据的多样性（Long-tail Distribution）。

## 在本项目中的角色

CLAW 代表了“数据引擎（Data Engine）”的最新趋势，即利用**合成数据**来解决真实世界数据获取困难的问题。它特别适合为 [Unitree G1](../entities/unitree-g1.md) 平台提供大规模的高质量预训练数据。

## 局限与风险

- 模板化语言描述依赖预定义原子基元库，开放长尾复杂语义仍需结合自由形式语言改写或 LLM 扩展；当前真机复杂地形与接触力交互依赖底层控制器及仿真物理保真度。

## 关联页面
- [模仿学习 (Imitation Learning)](./imitation-learning.md)
- [动作重定向 (Motion Retargeting)](../concepts/motion-retargeting.md)
- [基础策略模型 (Foundation Policy)](../concepts/foundation-policy.md)
- [自动化标注流水线 (Auto-labeling Pipelines)](./auto-labeling-pipelines.md)
- [骨架动作识别 (Skeleton Action Recognition)](./skeleton-action-recognition.md)
- [Unitree G1](../entities/unitree-g1.md)

## 参考来源
- [sources/blogs/claw_unitree_g1_language_annotated_motion_data.md](../../sources/blogs/claw_unitree_g1_language_annotated_motion_data.md)
- [CLAW 项目与原文 (arXiv:2604.11251)](https://arxiv.org/abs/2604.11251)

## 推荐继续阅读

- [arXiv:2604.11251 PDF](https://arxiv.org/pdf/2604.11251)
- [Unitree G1 平台实体](../entities/unitree-g1.md)

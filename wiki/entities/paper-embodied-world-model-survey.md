---
type: entity
tags: ["paper", "survey", "world-model", "embodied-ai", "hmi-papers"]
status: complete
updated: 2026-12-12
arxiv: "2510.16732"
venue: "arXiv · 2026 v3"
original: ../../sources/papers/li-embodied-world-model-survey-arxiv-2510-16732v3.md
summary: "Embodied World Model Survey（HMI P072）：综合整理具身世界模型的表示、训练目标、规划/策略用法与评测，帮助区分「会预测画面」与「能支撑决策」。"
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ./paper-dreamer-latent-imagination.md
  - ./worldarena.md
  - ../entities/humanoid-motion-intelligence.md
sources:
  - ../../sources/papers/li-embodied-world-model-survey-arxiv-2510-16732v3.md
  - ../../sources/papers/hmi_p072_embodied-world-model-survey.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# Embodied World Model Survey（HMI P072）

**Embodied World Model Survey**（*A Comprehensive Survey on World Models for Embodied AI*，2025，[arXiv:2510.16732](https://arxiv.org/abs/2510.16732)）收录于具身智能研究室 [论文与项目总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md) **P072**，主分类为 **世界模型、VLA与Agent**。本页按作者 v3 归纳；HMI 仅作查找入口。

## 一句话定义

综合整理具身世界模型的表示、训练目标、规划/策略用法与评测，帮助区分「会预测画面」与「能支撑决策」。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 世界模型 |
| WAM | World-Action Model | 联合建模世界与动作 |
| MBRL | Model-Based RL | 基于模型的强化学习 |
| VLA | Vision-Language-Action | 常与世界模型级联的上层 |

## 为什么重要

- Decision-coupled模型紧贴某个环境、奖励或策略，目标是为规划、价值估计或策略学习产生足够准确的可操作预测，PlaNet和Dreamer是典型例子。General-purpose模型强调跨场景、跨任务的高保真未来生成，可以是数据引擎、互动模拟器或下游agent的环境。前者可以画面不漂亮但控制有用，后者可以视频逼真但尚不保证动作-物理因果准确。评估时不能拿FVD代替任务成功率，也不能只用单任务回报宣称通用世界模型。
- 在 HMI 六条技术路线中属于 **世界模型、VLA与Agent**，补齐「总索引有条目、本库无下钻页」的缺口。
- 与相邻方法对照时，优先看问题设定与接口，而不是只记算法名。

## 核心信息

| 字段 | 内容 |
|------|------|
| HMI ID | P072 |
| 年份 | 2025 |
| 分组 | 世界模型、VLA与Agent |
| 开源状态 | 综述 |
| 原文 | https://arxiv.org/abs/2510.16732 |

## 核心原理

“世界模型”已同时指向Dreamer式任务潜动力学、自动驾驶占据预测、视频生成模型和通用互动模拟器。这篇综述用三条互相独立的轴重新组织它们：是否与具体决策任务耦合，未来是逐步递推还是全局差分预测，世界状态又用什么空间表示。这比按“扩散/Transformer”列模型更能反映它们能否接入机器人闭环。

### 分类与验证顺序

```mermaid
flowchart TD
    S["定义输入、预测目标与使用者"] --> A["功能：决策耦合或通用"]
    S --> B["时序：顺序滚动或全局差分"]
    S --> C["空间：向量、序列、网格或分解渲染"]
    A --> E["对照各自预测指标、物理一致性与任务表现"]
    B --> E
    C --> E
```

三个分支是互补的描述维度，不是运行步骤；同一模型可按三个维度分别定位。

## 工程实践

Sequential simulation/inference从当前状态生成下一状态，再将预测喂回继续展开；它天然适合MPC和任意时域，但每步偏差会累积。Global difference prediction直接从初始状态与时间/动作条件预测远期差分或多个未来，可并行、减少自回归漂移，但对任意长度及中间过程的表达弱。这两类选择与控制时域、计算预算和是否需要中间接触细节直接相关。

| 检查项 | 建议 |
|--------|------|
| 一手来源 | 回 arXiv / DOI / 项目页核对数值与声明 |
| 开源边界 | 综述 |
| 本库定位 | 详情编译页；深入公式与实验表读原文 |

## 源码运行时序图

**不适用。** [作者书目](https://github.com/Li-Zn-H/AwesomeWorldModels) 用于追踪后续工作，不是本文统一训练或评测的代码库。

## 实验与评测读法

- 表 VI 的 DMC 回报受训练步数、任务子集与奖励影响，且部分值自曲线近似读取；不同列的平均值只能粗对照。
- 表 VII 的 RLBench 为模拟 Franka 操作，按回合是否在步数限制内完成计成功；不同方法的模拟设定、分辨率、模态与任务覆盖不尽相同，不构成真机能力排名。
- 表 VIII 中 nuScenes 是**开环** 2 秒历史预测 3 秒路点。UniAD+DriveWorld 用多项辅助监督取得 0.69 m 平均 L2；SSR 无辅助监督，平均 L2 为 0.75 m，列出的平均碰撞率 0.15% 低于前者 0.19%。不可用该表替代实车闭环安全验证。

## 结论

用三轴定位模型，再按用途选指标：像素保真度、状态理解和任务结果是三类证据。作者表格整理的是既有研究，并未在统一设备或预算下重跑全部模型。

## 局限与风险

- Global latent vector最紧凑，适合快速想象，但容易丢几何和多物体结构；token feature sequence保留更丰富的对象/局部信息，可复用Transformer，计算随token数增长；spatial latent grid把2D/3D空间先验放进表示，更适合占据、遮挡和几何规划；decomposed rendering representation用物体、高斯、神经场等可渲染元素分解场景，提供明确3D结构，但建模与更新成本更高。对loco-manip，只有全局视觉向量往往不足以表示接触点、物体位姿与可通行空间。
- 勿把 HMI 解读中的工程判断直接写成论文作者承诺。
- 经典控制论文与现代 RL/VLA 论文的「可复现」标准不同，选型时分开评估。

## 与其他工作对比

| 维度 | 本工作（EWM 综述） | [Dreamer](./paper-dreamer-latent-imagination.md) | [WorldArena](./worldarena.md) | [world-action-models](../concepts/world-action-models.md) | [generative-world-models](../methods/generative-world-models.md) |
|------|--------------------|--------------------------------------------------|-------------------------------|-----------------------------------------------------------|------------------------------------------------------------------|
| 内容类型 | 综述（表示/目标/用法/评测纵览） | 具体方法（潜想象 MBRL） | 世界模型评测基准/竞技场 | 世界与动作联合建模概念 | 生成式世界模型方法族 |
| 关注点 | 三轴分类：是否耦合决策、递推 vs 全局差分、状态表示 | 潜动力学 + 想象规划 | 统一评测协议 | WAM 建模范式 | 高保真未来生成 |
| 定位 | Decision-coupled 与 general-purpose 两类都覆盖 | 典型 decision-coupled 例子 | 评测视角 | 决策耦合的一支 | 偏 general-purpose 一支 |
| 关键提醒 | 别拿 FVD 代替任务成功率，也别用单任务回报宣称通用 | 画面不必逼真但控制有用 | 提供任务级度量 | 强调动作-世界联合 | 视频逼真不等于物理因果准确 |
| 关系/取舍 | 给出组织框架，把这些方法/基准放到同一坐标系 | 综述所归类的代表方法 | 与综述评测缺口呼应 | 综述整理的一类范式 | 综述整理的一类方法族 |

## 关联页面

- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [world-action-models](../concepts/world-action-models.md)
- [generative-world-models](../methods/generative-world-models.md)
- [基于模型的强化学习](../methods/model-based-rl.md)：潜动力学怎样用于闭环控制。
- [paper-dreamer-latent-imagination](./paper-dreamer-latent-imagination.md)
- [worldarena](./worldarena.md)

## 参考来源

- [v3 原文核对](../../sources/papers/li-embodied-world-model-survey-arxiv-2510-16732v3.md)

- [sources/papers/hmi_p072_embodied-world-model-survey.md](../../sources/papers/hmi_p072_embodied-world-model-survey.md)
- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)

## 推荐继续阅读

- [arXiv:2510.16732](https://arxiv.org/abs/2510.16732)
- [HMI 逐篇解读 P072](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P072.md)

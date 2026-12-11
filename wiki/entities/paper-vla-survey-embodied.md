---
type: entity
tags: ["paper", "survey", "vla", "embodied-ai", "hmi-papers"]
status: complete
updated: 2026-12-12
arxiv: "2405.14093"
venue: "IEEE TNNLS Early Access · 2026"
original: ../../sources/papers/ma-vla-survey-arxiv-2405-14093v8.md
summary: "VLA Survey（HMI P071）：系统梳理具身 VLA 的数据、架构、训练与评测维度，便于把「通才策略」主张拆成可比较的技术选择。"
related:
  - ../methods/vla.md
  - ../overview/vla-open-source-repro-landscape-2025.md
  - ./paper-openvla.md
  - ../methods/pi0-policy.md
  - ../entities/humanoid-motion-intelligence.md
sources:
  - ../../sources/papers/ma-vla-survey-arxiv-2405-14093v8.md
  - ../../sources/papers/hmi_p071_vla-survey-embodied.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# VLA Survey（HMI P071）

**VLA Survey**（*A Survey on Vision-Language-Action Models for Embodied AI*，[arXiv:2405.14093v8](https://arxiv.org/abs/2405.14093v8)，2024 首发、2026 修订）收录于具身智能研究室 [论文与项目总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md) **P071**，主分类为 **世界模型、VLA与Agent**。本页按作者 v8 归纳，HMI 为策展入口。

## 一句话定义

系统梳理具身 VLA 的数据、架构、训练与评测维度，便于把「通才策略」主张拆成可比较的技术选择。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| VLM | Vision-Language Model | 常见初始化主干 |
| IL | Imitation Learning | 主训练范式之一 |
| OXE | Open X-Embodiment | 常用跨本体数据底座 |

## 为什么重要

- 视觉基础表示可以来自CLIP、DINO等预训练，语言编码与多模态对齐给出语义条件；动力学学习、世界模型和RL可以为数据生成、策略预训练或在线规划提供信号；推理和policy steering可以约束动作或生成中间目标。有的方法训练时用世界模型，部署时只保留策略；有的方法每个控制步都用模型规划。因此分类时应标清组件位于训练链还是在线执行链，不能只列模块名字。
- 在 HMI 六条技术路线中属于 **世界模型、VLA与Agent**，补齐「总索引有条目、本库无下钻页」的缺口。
- 与相邻方法对照时，优先看问题设定与接口，而不是只记算法名。

## 核心信息

| 字段 | 内容 |
|------|------|
| HMI ID | P071 |
| 年份 | 2024 |
| 分组 | 世界模型、VLA与Agent |
| 开源状态 | 综述 |
| 原文 | https://arxiv.org/abs/2405.14093 |

## 核心原理

只要系统同时出现视觉、语言和机器人，就容易被统称为VLA。这篇综述的最大作用是把研究分成三条线：支撑VLA的组件，直接预测低层动作的control policy，以及把长指令拆成子任务的task planner。一个系统可以同时包含后两者，但评估指标、数据和实时性要求完全不同。

### 三条研究线与执行关系

```mermaid
flowchart LR
    R["VLA 研究分类"] --> C["组件：视觉、语言、动力学等"]
    R --> L["低层策略：预测身体动作"]
    R --> H["高层规划：生成可执行子任务"]
    H -->|层级系统中给条件| L
    C -->|支持| L
    C -->|支持| H
```

§III 把动作策略和支持它的组件分开；§IV 将规划器分为整体式与模块式，后者再区分语言与代码接口。分类不是强制每个系统都串接两套模型。

## 工程实践

低层VLA可用非Transformer、自回归Transformer或扩散/flow matching生成动作，也可接入3D感知、点位动作或独立action expert。真正需要对齐的是：输出是末端、关节还是技能token；是单步还是action chunk；闭环更新频率和端到端延迟是多少；低层控制器承担了哪些跟踪与安全功能；评测时是否换物体、场景、任务和本体。不指明动作接口的“成功率更高”无法说明身体控制层的优势。

| 检查项 | 建议 |
|--------|------|
| 一手来源 | 回 arXiv / DOI / 项目页核对数值与声明 |
| 开源边界 | 综述 |
| 本库定位 | 详情编译页；深入公式与实验表读原文 |

## 源码运行时序图

**不适用。** [作者索引](https://github.com/yueen-ma/Awesome-VLA) 是参考资料，不是本文的统一策略或基准执行器。

## 实验与评测读法

- §V 分开归类真机数据与基准、仿真数据与评测、自动采集、人类数据、规划基准与具身问答。不能把数据规模或对话正确率直接读成机器人任务成功率。
- 例如表 VII 的 EmbodiedQA 要求主动探索，在候选答案上算准确率；OpenEQA 的表项使用开放答案及大模型评分。在这个表中是否探索、反馈来源与评分函数并不统一，数字不直接可比。
- 仿真回合可以定位失败阶段，但还需分别在实际机体上验证动作跟踪、控制周期和异常恢复；综述并未统一重跑引用工作。

## 结论

先分清楚报告的是低层动作、可验证子任务，还是支撑模型的组件，再读相应数据与评测；「同属 VLA」不足以推出输出接口和使用条件相同。

## 局限与风险

- 高层规划可以端到端产生子任务，也可用模块化语言/代码规划器调技能库。语言模型给出语义上正确的步骤，不代表当前机器人能从所在状态完成它。可行的规划器必须读环境状态、技能前置/后置条件和失败反馈，并在技能执行后重新观测。对人形机器人，还需要一层明确的身体接口，把“拿起箱子”变成低层可跟踪、可中止、可恢复的条件，而不是让LLM直接跳到电机。
- 勿把 HMI 解读中的工程判断直接写成论文作者承诺。
- 经典控制论文与现代 RL/VLA 论文的「可复现」标准不同，选型时分开评估。

## 与其他工作对比

| 维度 | 本工作（VLA Survey） | [VLA（方法页）](../methods/vla.md) | [VLA 开源复现全景](../overview/vla-open-source-repro-landscape-2025.md) | [OpenVLA](paper-openvla.md) |
|------|----------------------|------------------------------------|-----------------------------------------------------------------------|-----------------------|
| 类型 | 综述 / 分类框架 | 概念-方法定义页 | 开源复现生态盘点 | 单个具体 VLA 模型 |
| 主要作用 | 拆成组件 / control policy / task planner 三线 | 给出 VLA 范式与动作接口 | 汇总可复现实现、许可与门槛 | 提供开源基线 |
| 关注点 | 数据/架构/训练/评测维度对齐 | 输入输出与动作接口 | 落地复现难度 | 权重 + 微调路径 |
| 关系/取舍 | 引用列表非选型排名；须标清组件在训练链还是执行链 | Survey 抽象的对象之一 | Survey 的工程落地补充 | Survey 收录的实例 |

## 关联页面

- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [vla](../methods/vla.md)
- [vla-open-source-repro-landscape-2025](../overview/vla-open-source-repro-landscape-2025.md)
- [openvla](paper-openvla.md)
- [π0-policy](../methods/pi0-policy.md)

## 参考来源

- [v8 原文核对与版本说明](../../sources/papers/ma-vla-survey-arxiv-2405-14093v8.md)

- [sources/papers/hmi_p071_vla-survey-embodied.md](../../sources/papers/hmi_p071_vla-survey-embodied.md)
- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)

## 推荐继续阅读

- [arXiv:2405.14093](https://arxiv.org/abs/2405.14093)
- [HMI 逐篇解读 P071](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P071.md)

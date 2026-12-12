---
type: entity
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-10-07
project_id: imp-act
arxiv: "2609.31225"
related:
  - ../overview/humanoid-motion-intelligence-day5-world-models-decision.md
  - ../methods/generative-world-models.md
sources:
  - ../../sources/blogs/humanoid_motion_intelligence_day5_world_models_decision_2026_10_06.md
summary: "Imp-ACT从示范同时学习动作块和接触柔顺度。"
original:
  - ../../sources/papers/last500-20261212-rank-352.md
---

# Imp-ACT: Adaptive Impedance Control and Action Chunking with Transformers

Imp-ACT从示范同时学习动作块和接触柔顺度。

## 一句话定义

策略将动作序列与可调阻抗共同学习，验证时分别观察目标位置误差与接触操作结果。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉与指令条件化的机器人动作策略。 |
| WM | World Model | 预测行动后的环境变化。 |
| WAM | World Action Model | 联合建模未来视觉和动作。 |

## 为什么重要

Imp-ACT从示范同时学习动作块和接触柔顺度。 评读时应将问题、观测条件与执行接口一并记录，避免从单个演示或指标外推能力。

## 流程总览

```mermaid
flowchart TD
    subgraph 演示阶段
        A["操作员经 VR 界面<br/>只给期望末端位姿 + 夹爪指令"] --> B["自调节笛卡尔阻抗控制器<br/>沿运动方向高刚度、正交方向 kmin"]
        B --> C["按跟踪误差与外力下降率<br/>在线更新 kst (kmin ≤ kst ≤ kmax)"]
        C --> D["刚度 kst 同步记录进动作向量<br/>(LeRobot 格式)"]
    end
    D --> E["训练 Imp-ACT<br/>观测：双相机 RGB + 18 维状态(含力/力矩 wrench)"]
    E --> F["输出 50 步动作块<br/>11 维动作 = 位姿 + 夹爪 + k̃st"]
    subgraph 部署阶段
        F --> G["时间集成平滑(权重 0.1)"]
        G --> H["k̃st 经式(4)-(8)<br/>映射为平移刚度与阻尼"]
        H --> I["低层笛卡尔阻抗控制器执行"]
    end
```

图依据：论文 §III-A 至 §III-D / Fig.2、Alg.1

## 方法栈

操作者给出末端位姿示范，阻抗控制记录接触力及方向相关刚度，Transformer策略由观察生成动作与刚度。

## 实验与评测

文章报告Franka擦拭成功率100%（高刚度基线也为100%），插头插入76%，高/低刚度基线72%/60%。

## 与其他工作对比

相较只输出位姿的策略，它额外预测阻抗；成功率、振动、插入力需分别读取。

## 工程实践

当前归档仅核实到arXiv入口，未核实可运行官方代码。

## 源码运行时序图

**不适用**：当前没有核实到该论文的可运行官方训练、推理或部署入口。

## 结论

**一句话总判：** Imp-ACT从示范同时学习动作块和接触柔顺度。

1. 核对方法实际改变的是数据、表征、规划、控制还是评测。
2. 只把论文覆盖的任务、平台与扰动范围当作证据。
3. 复现前确认代码、权重、数据许可和硬件依赖状态。

## 局限与风险

相较只输出位姿的策略，它额外预测阻抗；成功率、振动、插入力需分别读取。 当前导读以用户提供的文章和预印本题录为索引；详细配置与结果应核对论文全文。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，理解示范数据如何用于策略训练。
- [Day 5 导读](../overview/humanoid-motion-intelligence-day5-world-models-decision.md)
- [生成式世界模型](../methods/generative-world-models.md)

## 参考来源

- [Day 5 原文归档](../../sources/blogs/humanoid_motion_intelligence_day5_world_models_decision_2026_10_06.md)
- [arXiv:2609.31225](https://arxiv.org/abs/2609.31225)
- [arXiv PDF](https://arxiv.org/pdf/2609.31225)：已通读方法部分（实验与附录以略读为准）：§III Methodology（A 至 D）及引言中的框架概述

## 推荐继续阅读

- [Day 5 导读](../overview/humanoid-motion-intelligence-day5-world-models-decision.md)


## 一手证据核对：阻抗动作块、示范和接触试验

策略将动作序列与可调阻抗共同学习，验证时分别观察目标位置误差与接触操作结果。

成功完成接触任务不代表力限与抖振都安全；复测应按任务锁定执行条件与硬件。

- [原文核对归档](../../sources/papers/last500-20261212-rank-352.md)。

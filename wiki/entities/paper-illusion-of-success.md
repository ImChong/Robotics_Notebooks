---
type: entity
project_id: illusion-of-success
arxiv: "2612.10781"
status: complete
updated: 2026-12-09
tags: [paper, imitation-learning, manipulation, data-curation, tsinghua, scut]
summary: "分析满足任务终局的示范为何仍会让闭环视觉运动策略冻结或丢失目标，并针对连续停顿、相机裁切与执行时卡住分别提出干预。"
original:
  - ../../sources/papers/illusion-of-success-arxiv-2612-10781.md
sources:
  - ../../sources/papers/illusion-of-success-arxiv-2612-10781.md
related:
  - ../methods/action-chunking.md
  - ../methods/robot-learning-data-pipelines.md
---

# 成功的错觉：为什么有效示范会破坏视觉运动策略？ | The Illusion of Success: Why Valid Demonstrations Break Visuomotor Policies

## 一句话定义

论文说明示范的终局成功不会保证闭环观察可靠：连续停顿可能让策略重复预测静止动作，大幅换视角又可能令关键目标出画。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 将视觉、语言映射为机器人动作的模型 |
| WAM | World Action Model | 将世界演化预测与动作生成结合的模型 |
| OSC | Operational Space Control | 文中模拟操作与速度阈值使用的操作空间接口 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 清华大学、华南理工大学 |
| 原文 | arXiv:2612.10781v1 |
| 方法 | 同步裁剪长停顿、视野约束重渲染、部署时动作块采样 |
| 验证 | LIBERO／LIBERO-Plus、RoboCasa365、Franka FR3 |

## 为什么重要

预处理不能只问最终有没有放对物体。对使用 [动作分块](../methods/action-chunking.md) 的策略，训练数据还要教会模型何时开始动，以及新视角下是否仍看得见操作区域。它补充 [机器人学习数据管线](../methods/robot-learning-data-pipelines.md) 的回放验收：同一条物理轨迹在不同观测条件下可以有不同的训练价值。

## 核心机制与流程

预测窗口与实际执行窗口不是一回事。如果连续停顿达到实际执行窗口，静止画面会对应一个完全不动的执行前缀；再次观测时画面不变，策略可能又输出静止前缀。论文同步剪去过长的静止片段并保留接触缓冲；从已有 MuJoCo 状态重渲染时用关键点深度和画面边界筛掉裁切视角。部署时同一次视觉编码可配多个动作头噪声样本，默认前缀接近不动时再改选；若各样本都静止，不能靠重采样补回缺失能力。

```mermaid
flowchart LR
    A["终局通过的示范"] --> B["按实际执行窗口裁剪过长的连续停顿"]
    B --> C["关键点仍可见的三维重渲染"]
    C --> D["用筛选后的数据更新策略"]
    D --> E["部署：视觉编码共享的动作块采样"]
    E --> F["执行选定前缀并重新观测"]
    F --> E
```

## 实验与评测

- 表 I 的 LIBERO-Goal Std500、π₀.₅：同为 2 倍慢，平滑减速成功率 **46.2%**、冻结 **0.3%**；插入停顿为 **4.4%**、冻结 **74.1%**。裁剪后 **57.8%**、冻结 **0.9%**。这些数字不是完整组合的成绩。
- π₀.₅ 的 LIBERO-Plus LP2591，原始训练 **29.5%**，3D 重渲染叠加 2D 增强 **51.9%**；在文中弱化腕部视角的实验设置中，较大视角变化时几何重渲染相对强 2D 增强更有帮助。
- Franka FR3 用 GR00T N1.7，表 III 两项任务各 20 次：只做停顿裁剪，叠碗从 **0/20** 到 **4/20**，跟踪方块从 **7/20** 到 **12/20**，合计 **7/40 → 16/40**。真机结果不包括整套视角增强和部署采样的联合验证。

## 工程实践

对同一成功示范分别统计连续静止长度、整段执行时间和画面内关键点覆盖，别把缓慢靠近和冻结当成同类失败。真机剪辑先确认夹爪和接触状态，不能只看末端位移；必要的等待应保留并单独建模。重采样需要同时量化冻结率、动作效果与推理延迟，速度不等于任务正确性。

## 局限与风险

停顿阈值和视角结论取决于数据、相机与动作接口；历史条件、事件等待及上层安全约束尚未充分验证。论文称工具包将开源，截至本次核对未找到可运行的官方实现或权重，因此仅绘制论文流程图，不编造源码时序。

## 对比与选型

表 I 的平滑减速对照保持慢速但不插入长停顿，能把动作节奏变化与动作块冻结分开。FR3 数据只比较有无停顿裁剪，没有同条件验证完整方案。

## 结论

比起丢掉所有慢示范，先识别会造成闭环零动作自锁的连续停顿，更直接对应失败原因。

## 推荐继续阅读

对照 [动作分块](../methods/action-chunking.md) 理解预测与执行窗口，再把连续停顿和可见性检查纳入 [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)。

## 关联页面

- [动作分块](../methods/action-chunking.md)
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)

## 参考来源

- [原文与表图核对归档](../../sources/papers/illusion-of-success-arxiv-2612-10781.md)

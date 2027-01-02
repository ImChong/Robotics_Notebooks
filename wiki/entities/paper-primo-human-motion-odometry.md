---
type: entity
tags:
  - paper
  - humanoid
  - state-estimation
status: complete
updated: 2027-01-02
arxiv: "2609.23610"
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
  - ../concepts/sim2real.md
  - ../overview/embodied-station-2026-10-18-26-papers-technology-map.md
original: ../../sources/papers/primo-human-motion-odometry_arxiv_2609_23610.md
sources:
  - ../../sources/papers/primo-human-motion-odometry_arxiv_2609_23610.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md
  - ../../sources/blogs/wechat_embodied_station_26_papers_embodiedswe_2026-10-18.md
summary: "PRIMO（arXiv:2609.23610）：跟踪大量重定向人体动作扩分布；物理与对称先验约束速度/旋转预测。"
authors:
  - "Xu Han"
  - "Angsong Li"
  - "Shaopeng Zhang"
  - "Enyu Li"
  - "Peiwen Lin"
  - "Chuang Wang"
  - "Yuan Zhuang"
  - "Haiyu Lan"
---

# PRIMO（arXiv:2609.23610）

**PRIMO**（*PRIMO: Prior-Informed Odometry from Human-Motion Tracking for Humanoid Robots*，[arXiv:2609.23610](https://arxiv.org/abs/2609.23610)）来自 [senlanke 具身运控lab 周更盘点](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)（2026-09-21–25）。

> 署名核对（2027-01-02）：[arXiv:2609.23610v1 作者元数据](https://arxiv.org/abs/2609.23610v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**跟踪大量重定向人体动作扩分布；物理与对称先验约束速度/旋转预测。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |
| MPC | Model Predictive Control | 模型预测控制 |

## 为什么重要

- 单策略里程计过拟合；无约束网络 Sim2Real 不合理。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["大量人体动作"]
    N1["机器人重定向"]
    N2["动作跟踪数据"]
    N3["物理与对称先验"]
    N4["速度旋转预测"]
    N5["里程计误差评测"]
    N0 --> N1
    N1 --> N2
    N2 --> N4
    N3 --> N4
    N4 --> N5
```

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.23610](https://arxiv.org/abs/2609.23610) |
| **开源** | **待发布**（步骤 2.5，2026-09-28） |
| **方法摘要** | Human-motion tracking data + physics/symmetry priors on odometry. |

## 源码运行时序图

**不适用**（截至 2026-09-28 未发布可运行官方代码或待核实）。

## 实验与评测

- 武大/智元 G1 里程计（以 PDF 为准）。
- 读法：先对齐任务设定、传感器与成功定义，再解读 headline 数字。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见对应 [周更盘点](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md) 映射表，勿跨任务直接比 SR |
| **开源状态** | **待发布** — 部署前以项目页/arXiv 为准 |

## 结论

**PRIMO 用人体跟踪先验拓宽里程计训练分布。**

1. 开源：**待发布**；勿凭公众号摘要臆断可复现性。
2. 指标须连同实验条件解读（仿真/真机、平台、成功阈值）。
3. 关注 arXiv 版本更新与代码发布。

## 工程实践

回放不只读取 BVH，而是冻结跟踪器驱动模拟机器生成关节和 IMU 流。按策略 A/B 与动态动作分组，并在相同参考、初始化与对齐下比里程计。

## 局限与风险

证据来自 AgiBot A3 Ultra；动态真机角速度尾部可超出训练集，不能直接推断另一机器人无须再采集/校准，也不等于有回环的全局 SLAM。

### 原文证据核对

表 I 的 Real-Walk 为 22 条真机轨迹，Real-Dynamic 为 10 条；PRIMO 的 1 m 相对位移误差为 0.058 m 和 0.131 m，绝对误差另列，真机只用于测试。

## 关联页面

- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [sim2real](../concepts/sim2real.md)

## 参考来源

- [primo-human-motion-odometry_arxiv_2609_23610.md](../../sources/papers/primo-human-motion-odometry_arxiv_2609_23610.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)
- [arXiv:2609.23610](https://arxiv.org/abs/2609.23610)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.23610)

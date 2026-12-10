---
type: entity
tags: [paper, humanoid, locomotion]
status: complete
updated: 2026-12-10
arxiv: "2609.24552"
summary: "DeCap 平滑约束（arXiv:2609.24552）：DeCap：上下半身分别设物理运动约束，有界屏障惩罚接近边界前介入；可跨地形迁移。"
original: ../../sources/papers/smoothness-constraint-locomotion_arxiv_2609_24552.md
sources:
  - ../../sources/papers/smoothness-constraint-locomotion_arxiv_2609_24552.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md
  - ../../sources/blogs/wechat_embodied_station_26_papers_embodiedswe_2026-10-18.md
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
  - ../concepts/sim2real.md
  - ../overview/embodied-station-2026-10-18-26-papers-technology-map.md
---

# DeCap 平滑约束（arXiv:2609.24552）

**DeCap 平滑约束**（*Smoothness as a Constraint for Stable Humanoid Locomotion*，[arXiv:2609.24552](https://arxiv.org/abs/2609.24552)）来自 [senlanke 具身运控lab 周更盘点](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)（2026-09-21–25）。

## 一句话定义

**DeCap：上下半身分别设物理运动约束，有界屏障惩罚接近边界前介入；可跨地形迁移。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |
| MPC | Model Predictive Control | 模型预测控制 |

## 为什么重要

- 平滑奖励与速度跟踪竞争；统一全身约束致迟缓。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["上半身运动约束"]
    N1["下半身运动约束"]
    N2["有界屏障惩罚"]
    N3["任务奖励"]
    N4["约束 RL 训练"]
    N5["平滑行走策略"]
    N6["跨地形评测"]
    N0 --> N2
    N1 --> N2
    N2 --> N4
    N3 --> N4
    N4 --> N5
    N5 --> N6
```

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.24552](https://arxiv.org/abs/2609.24552) |
| **开源** | **待发布**（步骤 2.5，2026-09-28） |
| **方法摘要** | DeCap constrained RL with upper/lower body separate smoothness barriers. |

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 实验与评测

- 多地形迁移无需重调平滑奖励（瑞典 Örebro，以 PDF 为准）。
- 读法：先对齐任务设定、传感器与成功定义，再解读 headline 数字。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见对应 [周更盘点](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md) 映射表，勿跨任务直接比 SR |
| **开源状态** | **待发布** — 部署前以项目页/arXiv 为准 |

## 结论

**DeCap 把平滑性从 reward 竞争改为分半身硬约束。**

1. 开源：**待发布**；勿凭公众号摘要臆断可复现性。
2. 指标须连同实验条件解读（仿真/真机、平台、成功阈值）。
3. 关注 arXiv 版本更新与代码发布。


## 源码运行时序图

**不适用**（截至 2026-09-28 未发布可运行官方代码或待核实）。
## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [sim2real](../concepts/sim2real.md)

## 参考来源

- [smoothness-constraint-locomotion_arxiv_2609_24552.md](../../sources/papers/smoothness-constraint-locomotion_arxiv_2609_24552.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)
- [arXiv:2609.24552](https://arxiv.org/abs/2609.24552)
- [wechat_embodied_station_26_papers_embodiedswe_2026-10-18](../../sources/blogs/wechat_embodied_station_26_papers_embodiedswe_2026-10-18.md)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.24552)

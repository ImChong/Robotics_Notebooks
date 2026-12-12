---
type: entity
tags:
  - paper
  - humanoid
  - loco-manipulation
  - imitation-learning
status: complete
updated: 2026-12-12
project_id: whole-body-umi-realtime-motion
arxiv: "2609.22829"
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
  - ../concepts/sim2real.md
original: ../../sources/papers/whole-body-umi-realtime-motion_arxiv_2609_22829.md
sources:
  - ../../sources/papers/whole-body-umi-realtime-motion_arxiv_2609_22829.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md
summary: "Whole-Body UMI（arXiv:2609.22829）：扩散策略预测 UMI 末端轨迹；独立实时全身生成器转参考；G1 异步层级闭环。"
---

# Whole-Body UMI（arXiv:2609.22829）

**Whole-Body UMI**（*Whole-Body UMI: Transferring UMI Manipulation Skills to Humanoid Whole-Body Manipulation via Real-Time Motion Generation*，[arXiv:2609.22829](https://arxiv.org/abs/2609.22829)）来自 [senlanke 具身运控lab 周更盘点](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)（2026-09-21–25）。

## 一句话定义

**扩散策略预测 UMI 末端轨迹；独立实时全身生成器转参考；G1 异步层级闭环。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |
| MPC | Model Predictive Control | 模型预测控制 |

## 为什么重要

- UMI 末端轨迹无法唯一确定全身协调。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["UMI 示范与任务观测"]
    N1["扩散策略"]
    N2["末端轨迹"]
    N3["实时全身运动生成器"]
    N4["全身参考"]
    N5["G1 跟踪执行"]
    N6["本体反馈"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N6
    N6 --> N3
```

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.22829](https://arxiv.org/abs/2609.22829) |
| **开源** | **待发布**（步骤 2.5，2026-09-28） |
| **方法摘要** | Decouple task diffusion on EE + real-time whole-body motion generator. |

## 源码运行时序图

**不适用**（截至 2026-09-28 未发布可运行官方代码或待核实）。

## 实验与评测

**原文口径：** 仿真表 VI 按方法对同一条搁板抓放轨迹重复 100 次，不是 100 条独立示范。真机仅测试所提层级，每项用 200 条 UMI 任务示范训练末端策略；关抽屉 9/10、分层搁板抓放 8/10、投球 3/10、走动抓放 4/10。4090 上 64/104 ms 是两级平均推理时延，不能合成机械臂端到端闭环时延。



## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见对应 [周更盘点](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md) 映射表，勿跨任务直接比 SR |
| **开源状态** | **待发布** — 部署前以项目页/arXiv 为准 |

## 工程实践

原文列出的独立组件不等于发布完整方法；未确认可运行的官方 WB-UMI 实现。

## 结论

**Whole-Body UMI 解耦语义学习与全身协调生成。**

1. 开源：**待发布**；勿凭公众号摘要臆断可复现性。
2. 指标须连同实验条件解读（仿真/真机、平台、成功阈值）。
3. 关注 arXiv 版本更新与代码发布。

## 局限与风险

仿真表 VI 按方法对同一条搁板抓放轨迹重复 100 次，不是 100 条独立示范。真机仅测试所提层级，每项用 200 条 UMI 任务示范训练末端策略；关抽屉 9/10、分层搁板抓放 8/10、投球 3/10、走动抓放 4/10。4090 上 64/104 ms 是两级平均推理时延，不能合成机械臂端到端闭环时延。

## 关联页面

- [动作重定向流程](../methods/robot-motion-retargeting-workflow.md)
- [对应任务：移动操作](../tasks/loco-manipulation.md)

- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [sim2real](../concepts/sim2real.md)

## 参考来源

- [whole-body-umi-realtime-motion_arxiv_2609_22829.md](../../sources/papers/whole-body-umi-realtime-motion_arxiv_2609_22829.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)
- [arXiv:2609.22829](https://arxiv.org/abs/2609.22829)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.22829)

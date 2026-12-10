---
type: entity
project_id: vla-hil
tags: [paper, robot-learning]
status: complete
updated: 2026-12-10
arxiv: "2612.13613"
original:
  - ../../sources/papers/vla-hil.md
sources:
  - ../../sources/papers/vla-hil.md
related:
  - ../methods/vla.md
  - ../methods/robot-simulation-integration.md
summary: "§II 与 §IV–V 用真实 Jetson Orin NX 执行策略，闭环执行对象是 Isaac Sim 内的仿真机器人；延迟、成功率、能耗、完成时间与 jerk 可配对记录，任务与初始化种子保持一致时再对照平台。"
---

# 面向嵌入式 VLA 的硬件感知闭环评测 / VLA-HIL: Hardware-Aware Closed-Loop Evaluation of VLA Policies on Embedded Platforms

## 一句话定义

§II 与 §IV–V 用真实 Jetson Orin NX 执行策略，闭环执行对象是 Isaac Sim 内的仿真机器人；延迟、成功率、能耗、完成时间与 jerk 可配对记录，任务与初始化种子保持一致时再对照平台。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DVFS | Dynamic Voltage and Frequency Scaling | 改变处理器运行频率 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 图尔库大学 |
| 论文 | arXiv:2612.13613v1 |

## 核心原理

§II 与 §IV–V 用真实 Jetson Orin NX 执行策略，闭环执行对象是 Isaac Sim 内的仿真机器人；延迟、成功率、能耗、完成时间与 jerk 可配对记录，任务与初始化种子保持一致时再对照平台。

```mermaid
flowchart LR
  N0["Isaac Sim 输出当前观测"] --> N1
  N1["真实板卡运行 SmolVLA"] --> N2
  N2["仿真机器人执行关节目标"] --> N3
  N3["采集延迟能耗和任务结果"] --> N4
  N4["按负载频率与调度对照"]
```

## 源码运行时序图

**不适用。** 论文所列匿名源码入口返回 HTTP 401，无法静态核对。

## 工程实践

论文所列匿名源码入口返回 HTTP 401，无法静态核对。

## 评测

表 I，同一策略每平台每任务 100 次：RTX 5090 与 Orin NX 分别抓取 67% 与 47%、推动 45% 与 10%，抓取平均推理由 177.03 ms 升至 858.34 ms。DVFS 对推动表现不单调。这里是真计算硬件，不是真机械臂部署。

## 对比与消融

在板卡上优化时保留固定测试集与相同权重，以真实入队和执行时间对齐控制。LiteVA 的动作块时延和本文不同硬件及闭环口径，不能直接比较优劣。

## 局限与风险

结果只覆盖原文的机器、任务与评测条件；本次收录不构成独立复验。

## 结论

复现时先对齐 **Isaac Sim 输出当前观测** 的输入条件，再对照原文结果。

- 单独记录 **采集延迟能耗和任务结果** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)

## 参考来源

- [vla-hil · papers](../../sources/papers/vla-hil.md)

## 推荐继续阅读

- [VLA-HIL: Hardware-Aware Closed-Loop Evaluation of VLA Policies on Embedded Platforms](https://arxiv.org/abs/2612.13613v1)

---
type: entity
status: complete
updated: 2026-12-19
project_id: paper-robocoevo
arxiv: "2611.19081"
tags: [paper, robot-use-agent, vla, recovery, policy-post-training]
summary: "RoboCoEvo 让智能体为反复出现的失败编写检测与恢复程序，生成纠错轨迹来后训练 VLA；新策略的失败再驱动程序更新。"
original: ../../sources/papers/robocoevo_preprint_2026.md
sources:
  - ../../sources/papers/robocoevo_preprint_2026.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/imitation-learning.md
  - ./paper-robo-harness.md
---

# RoboCoEvo：机器人智能体与策略的协同演化 / RoboCoEvo: Expanding Robot Capabilities through Agent–Policy Co-Evolution

## 一句话定义

让上层智能体把机器人经常犯的错写成可复用的检测和恢复程序，再把验证通过的纠错轨迹教回 VLA，使下一版策略能在不调用智能体的情况下减少这些错误。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision–Language–Action | 将视觉和语言转成动作的控制策略 |
| FM | Failure Mode | 同一失败子任务及其可观察的时序模式 |
| IK | Inverse Kinematics | 将末端目标转换为控制目标 |

## 为什么重要

部署时加一个外部智能体能帮忙救场，但不一定让策略本身进步。RoboCoEvo 把恢复成功的尝试转为后训练数据，再用下一版策略的新失败检验原来的检测和恢复程序是否还合适。

## 方法与核心原理

1. **记录策略的失败。** 在仿真跑当前 VLA，将同一失败子任务、具有共同时序迹象的事件组织为失败模式。记录失败前可预防的状态和失败刚出现时的状态。
2. **写程序并验证。** 代码智能体按失败模式生成有限状态检测和恢复程序，通过重置开发状态迭代；在留出的状态中至少 70% 完成失败子任务才满足论文的筛选门槛。随后扰动机器人及物体初值、保持失败模式，保留验证成功的纠错轨迹。
3. **把经验教回策略。** 按 1:1 抽取原示范和累积纠错数据，微调当前策略；自主评测不调用恢复智能体。新一轮执行暴露的新失败再用于更新程序。原 VLA 的失败轨迹用来诊断，不直接作为动作监督目标。

```mermaid
flowchart LR
    P["当前 VLA 在仿真执行"] --> F["按失败子任务和时序迹象分组"]
    F --> R["智能体写检测和恢复程序"]
    R --> V["重置、验证并筛选纠错轨迹"]
    V --> T["原示范与纠错数据混合后训练"]
    T --> P
```

## 评测与对比

| 仿真基准 | 策略进化前 → 第一轮 → 第二轮 | 口径 |
|---|---|---|
| BEHAVIOR-1K | 成功率 23%→29%→34%；Q 0.40→0.49→0.56 | 前六项任务；Q 是目标谓词达成比例，不是整任务完成 |
| RoboTwin 2.0 | 79%→90%→93% | π0.5，50 项任务 |
| RoboCasa | 79%→88%→91% | XR-1，选定 10 项任务 |

任务级结果并不都单调：罐装肉的早期子目标改善，整任务成功仍为 0；捕鼠夹成功率在第二轮回落。表 3 在固定同一批第一轮策略的失败上比较旧和新程序，BEHAVIOR-1K 的检测比例从 0.54 到 0.96，检测后恢复口径所报比例从 0.27 到 0.78；这不等于第二轮 VLA 本体成功率。

## 工程实践

用相同失败状态对照修复程序，在从未用于开发的状态上验收。表 4/6 的垃圾收集任务里，作者在标称相同的 9.06 小时纠错数据量下报告收集计算 147→36 GPU 小时；不包含开发、验证或策略微调，不能作为端到端成本。部署验收还需单测旧任务回归，不能只比较新失败的检出率。

## 局限

生成纠错数据时依赖可重置仿真、特权状态及经典运动规划；作者未报告真机重复评测。本次未核验到作者公开的实现或权重，不提供源码运行时序，也不把 HiPhys-RSI 或 RoboHarness 当成此论文实现。

## 关联

- [RoboHarness](./paper-robo-harness.md)：同团队相关工作；这篇额外把纠错经验教回 VLA，并根据新策略的失败更新程序。
- [智能体操作策略](../methods/agentic-manipulation-policies.md) · [模仿学习](../methods/imitation-learning.md)。

## 结论

有价值的是纠错经验能改变下一版策略，而不是部署时多一次自动重试。当前证据只支持给定仿真协议下的平均改进。

## 参考来源与继续阅读

- [arXiv v1 PDF](https://arxiv.org/pdf/2611.19081v1) · [全文核对记录](../../sources/papers/robocoevo_preprint_2026.md)。

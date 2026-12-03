---
type: overview
status: complete
updated: 2026-12-03
tags: [simulation, sim2real, robot-learning, evaluation]
summary: "从自动建场、物理建模、交互评测和训练系统四层，理解仿真如何从提供素材转为提供可反复交互的反馈。"
original:
  - ../../sources/blogs/embodied-epoch-simulation-comeback-2026.md
sources:
  - ../../sources/blogs/embodied-epoch-simulation-comeback-2026.md
related:
  - ../concepts/sim2real.md
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/engineering-simulation-workflow.md
---

# 仿真为何重新成为机器人训练场 | Why Simulation Is Making a Comeback

## 一句话定义

具身纪元的这篇行业访谈与综述讨论：当智能体能够搭建和调试仿真时，仿真更容易被用来提供反复交互的训练反馈；建场容易并不意味着接触、形变或传感结果自然就可信。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 从交互反馈优化控制策略 |
| RUA | Robot-Use Agent | 在运行时直接操作机器人或选择动作的智能体 |
| SDF | Signed Distance Field | 可用于表达碰撞表面的有符号距离场 |
| VLA | Vision-Language-Action | 将视觉与语言条件映射到机器人动作的策略 |

## 为什么重要

生成一个好看的场景、让仿真能可靠反馈接触、让策略高吞吐地试错，是三项不同的工程任务。原文把仿真的价值放在可重复运行的环境和评价反馈，不只是在合成素材数量。

## 核心机制与流程

```mermaid
flowchart LR
    A["真实任务与观测"] --> B["搭建场景与交互资产"]
    B --> C["校准必要的物性、接触与传感"]
    C --> D["可交互环境与成功判据"]
    D --> E["评测、技能开发或策略后训练"]
    E --> F["保留布局与真机验收"]
    F -->|"失败反馈定位到模型、评分或策略"| C
```

- **建场与物理分开验收。** 凸包可以高效近似，却可能填平杯把开口。静态图像也无法唯一确定摩擦、刚度和阻尼。先问动作对哪一项误差敏感，再决定补几何、做真机辨识还是换物理模型。
- **区分终局判定和训练信号。** 对擦拭任务，看终局水渍可帮助判断是否完成，却不能代替学习施力时需要的过程反馈。可以用视觉辅助判定，但应在保留样本上检查误判与取巧行为。
- **区分仿真器与训练系统的吞吐量。** 性能分析要分开测量物理步进、观测渲染、设备传输、模型推理和更新；只报物理 FPS，难以推断策略迭代速度。

## 工程实践

| 需求 | 可以对照的现有节点 | 不要混用的口径 |
|---|---|---|
| 自动搭建环境并训练实时技能 | [Cléo](../entities/cleo-robot-dev-agent.md) 与 [Real2Worlds2Real](../entities/paper-real2worlds2real.md) | 教师和数据的开发成本 vs. 学生真机推理时延 |
| 将仿真用作策略后训练 | [Kyle Vedder 的研究议程](../entities/article-vedder-end-of-robot-learning.md) 与 [RLinf-VLA](../entities/paper-rlinf-vla.md) | 训练框架的采样速度 vs. 在相同任务和预算下的成功率 |
| 选择模拟动力学或渲染实现 | [SuperMimic](../entities/paper-supermimic.md) 与 [GS-Playground](../entities/gs-playground.md) | 学习代理动力学的训练收益 vs. 所有并行环境的渲染总吞吐 |

[RLinf 官方优化报告](https://www.rlinf.org/en/blog/behavior-system-optimization/) 的 1028.7 → 41.2 毫秒/步是 BEHAVIOR 特定配置下端到端 rollout 的对照，不是通用求解器加速倍数，也不是策略成功率提升 25 倍。训练系统应再报告更新耗时与最终真机指标。

## 局限与风险

行业访谈有助于定位问题，但各团队的演示和数字并不是统一基准。环境市场和产业分工的段落是作者推演。本文也不把「可微」视为全场景通用性承诺：接触切换、求解器支持和梯度可用性都应在具体任务中验证。

## 结论

仿真的价值在于生成足够可信、可验证的交互反馈。先定义要学的能力和怎么验收，再决定哪些环节需要物理保真，哪些环节可以简化。

## 关联页面

- [Sim2Real 与开发计算分工](../concepts/sim2real.md)
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [工程仿真工作流](../methods/engineering-simulation-workflow.md)

## 参考来源

- [具身纪元全文及来源归档](../../sources/blogs/embodied-epoch-simulation-comeback-2026.md)

## 推荐继续阅读

- [Cléo 官方技术报告](https://cleo.blog/)
- [RLinf：BEHAVIOR 系统优化](https://www.rlinf.org/en/blog/behavior-system-optimization/)

---
type: entity
project_id: paper-arise-stage-structured-skill-tree
arxiv: "2612.24235"
project: https://robbyant-research.github.io/ARISE/
status: complete
updated: 2026-12-20
tags: [robot-learning, manipulation]
summary: "执行前让 VLM 审一遍末端工具中心点（TCP）轨迹。失败经验写回阶段技能，而不是更新底层 VLA 权重。"
original: ../../sources/papers/arise-stage-structured-skill-tree-arxiv-2612-24235.md
sources:
  - ../../sources/papers/arise-stage-structured-skill-tree-arxiv-2612-24235.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-agent-harness.md
---

# ARISE：用可演化的分阶段技能树预演机器人动作 / ARISE: Rehearsing Robot Actions with a Self-Evolving Stage-Structured Skill Tree

## 一句话定义

执行前让 VLM 审一遍末端工具中心点（TCP）轨迹。失败经验写回阶段技能，而不是更新底层 VLA 权重。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| TCP | Tool Center Point | 末端工具中心点 |
| VLM | Vision–Language Model | 视觉语言模型 |
| RSI | Recursive Self-Improvement | 递归自改进 |

## 为什么重要

传统失败恢复是在动作做错之后才补救，而放手、碰倒等动作可能难以恢复。这里把检查移到执行前。

## 方法与核心原理

冻结策略提出轨迹，VLM 可以用画面与按需的 3D 查询核验接触、放置或阶段完成条件，再批准或改写。离线用失败记录定位对应阶段，把反复出现的修正提炼成共享模块，并在验证后保留修改。

```mermaid
flowchart LR
  A["策略提出末端轨迹"] --> B["读取当前阶段约束"] --> C["视觉与按需三维核验"] --> D["批准或修订"] --> E["执行并记录"] --> F["离线验证技能树更新"]
```

## 评测与对比

技能树进行三轮评测（第一轮初始化、后续迭代修改）后，RoboTwin 2.0 Hard 上冻结 π₀.₅ 达 94.2%（+17.4 个百分点）。实物双臂 Franka FR3 用 GPT-6.2 Astra 提出轨迹，直接执行 3/10，加入预演 10/10；图 3 对应挂杯与叠衣两项任务；真机使用 LingBot-Depth 补全深度，仿真用真值深度。

## 结论

ARISE 把轨迹纠偏放进执行前检查。

- 记录提议和修改的轨迹。
- 检查哪些阶段规则能跨策略复用。
- 将真机小样本和仿真大基准分别解读。

## 工程实践

评估时把预演后的轨迹与真实执行分开记，并报告发起额外视角查询、改写或重试带来的额外决策时间。

## 局限

真机试验少；推理期间场景若变化，预审结论可能失效，论文将当前适用范围限于准静态操作。官方仓库 README 说计划开放实现，不应将仓库链接等同于可复现代码。

## 关联

- [纵深路线](../../roadmap/depth-agentic-robotics.md)

- [相关方法](../methods/agentic-manipulation-policies.md)
- [对照方法](../methods/robot-agent-harness.md)

## 参考来源与继续阅读

- [arXiv v1 全文](https://arxiv.org/html/2612.24235v1) · [作者项目页](https://robbyant-research.github.io/ARISE/) · [作者仓库](https://github.com/Wrioste/ARISE) · [原文核对记录](../../sources/papers/arise-stage-structured-skill-tree-arxiv-2612-24235.md)。

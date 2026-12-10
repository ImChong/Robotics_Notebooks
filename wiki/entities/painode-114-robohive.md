---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, eval]
status: complete
updated: 2026-12-10
code: https://github.com/vikashplus/robohive
summary: "Benchmarking suite with standardized tasks and scoring across manipulation and locomotion."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_eval_114_robohive.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_eval_114_robohive.md
---

# RoboHive

**RoboHive** 收录于 awesome-physical-ai（natnew）**第 114/384** 条，分组 **Evaluation Methodology**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Benchmarking suite with standardized tasks and scoring across manipulation and locomotion.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| RL | Reinforcement Learning | 评测统计口径常用于 RL |
| VLA | Vision-Language-Action | 通才策略评测对象 |

## 为什么重要

- Benchmarking suite with standardized tasks and scoring across manipulation and locomotion.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 114/384 |
| 分组 | Evaluation Methodology |
| 来源清单 | natnew |
| 主链接 | <https://github.com/vikashplus/robohive> |
| 代码/仓库 | <https://github.com/vikashplus/robohive> |

## 核心原理

Benchmarking suite with standardized tasks and scoring across manipulation and locomotion.

该条目在 Physical AI 清单中的角色是 **eval**，分组 **Evaluation Methodology**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/vikashplus/robohive> |
| 代码/仓库 | <https://github.com/vikashplus/robohive> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

依据 `vikashplus/robohive` `robohive/utils/examine_env.py`（官方 quickstart `python -m robohive.utils.examine_env -e FrankaReachRandom-v0`），展示 MuJoCo Gym 环境初始化、策略 rollout 与轨迹保存流程。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "robohive/utils/examine_env.py"
  participant Gym as "robohive.utils.gym.make(env_name)"
  participant MJ as "MuJoCo 物理仿真"
  participant Pol as "Policy (rand_policy / .pickle)"
  participant Out as "paths.pickle & 2D 曲线"
  CLI->>Gym: 解析 --env_name 与 --policy_path 并创建环境
  loop 逐个 Episode 与步长
    Gym->>Pol: 传入观测 obs 计算动作 action
    Pol->>MJ: gym.step(action) 并推进物理状态
  end
  CLI-->>Out: 通过 paths_utils.plot 保存轨迹 pickle 与可视曲线
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (natnew 114/384)"] --> GRP["Evaluation Methodology (eval)"]
    GRP --> ENT["RoboHive 基准套件"]
    ENT --> TASK["标准化任务 (Standardized Tasks)"]
    ENT --> SCORE["统一评分机制 (Scoring)"]
    TASK --> DOM1["操作任务 (Manipulation)"]
    TASK --> DOM2["运动任务 (Locomotion)"]
    SCORE --> EVAL["策略评测 (RL / VLA / Sim2Real)"]
    ENT -.->|"核对文档与版本"| REPO["GitHub 官方仓 (vikashplus/robohive)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [机器人操作](../tasks/manipulation.md)：了解操作基准任务。
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：对照任务与评分协议。

## 参考来源

- [`sources/repos/pai_awesome_eval_114_robohive.md`](../../sources/repos/pai_awesome_eval_114_robohive.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/vikashplus/robohive>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/vikashplus/robohive)

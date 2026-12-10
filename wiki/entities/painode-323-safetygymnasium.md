---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-09-20
code: https://github.com/pku-alignment/safety-gymnasium
summary: "Modern safe-RL benchmark suite extending Safety Gym with richer constraints and tasks."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/vla.md
sources:
  - ../../sources/repos/pai_awesome_resource_323_safety-gymnasium.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_323_safety-gymnasium.md
---

# Safety-Gymnasium

**Safety-Gymnasium** 收录于 awesome-physical-ai（natnew）**第 323/384** 条，分组 **Safety & Robustness**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Modern safe-RL benchmark suite extending Safety Gym with richer constraints and tasks.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Modern safe-RL benchmark suite extending Safety Gym with richer constraints and tasks.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 323/384 |
| 分组 | Safety & Robustness |
| 来源清单 | natnew |
| 主链接 | <https://github.com/PKU-Alignment/safety-gymnasium> |
| 代码/仓库 | <https://github.com/pku-alignment/safety-gymnasium> |

## 核心原理

Modern safe-RL benchmark suite extending Safety Gym with richer constraints and tasks.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Safety & Robustness**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/PKU-Alignment/safety-gymnasium> |
| 代码/仓库 | <https://github.com/pku-alignment/safety-gymnasium> |
| 开源核查 | 已检出 `pku-alignment/safety-gymnasium @ ae966e5`（Apache-2.0），基于 Gymnasium 与 MuJoCo 提供安全约束强化学习基准环境 |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

以下对齐 `pku-alignment/safety-gymnasium @ ae966e5` 中 `safety_gymnasium/__init__.py`（`gymnasium_make` / `wrappers`）的标准安全 RL 交互步循环：

```mermaid
sequenceDiagram
    autonumber
    participant Agent as RL 策略 / Safe-RL 算法
    participant Make as safety_gymnasium.make
    participant Wrap as wrappers / SafetyEnv
    participant Task as BaseTask (MuJoCo)

    Agent->>Make: safety_gymnasium.make(env_id)
    Make->>Task: 实例化对应安全约束任务与 MuJoCo 场景
    Make-->>Agent: 返回封装后的 env
    Agent->>Wrap: obs, info = env.reset()
    loop 回合交互循环
        Agent->>Wrap: action = policy(obs)
        Wrap->>Task: step(action) 计算物理步与碰撞/安全代价
        Task-->>Wrap: obs, reward, cost, terminated, truncated, info
        Wrap-->>Agent: 返回双信号 (reward 与安全 cost)
    end
```

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew #323/384)"] --> GRP["分组: Safety & Robustness (resource)"]
    GRP --> ENT["Safety-Gymnasium (现代 Safe-RL 基准套件)"]
    ENT --> EXT["扩展能力 (基于 Safety Gym 扩展更丰富的约束与任务)"]
    ENT --> REPO["官方仓库 (PKU-Alignment/safety-gymnasium)"]
    ENT --> MAP["站内关联 (Physical AI 技术地图 / Sim2Real / VLA)"]
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [强化学习](../methods/reinforcement-learning.md)：了解奖励驱动的策略学习。
- [策略优化](../methods/policy-optimization.md)：了解策略更新的目标与方法。

## 参考来源

- [`sources/repos/pai_awesome_resource_323_safety-gymnasium.md`](../../sources/repos/pai_awesome_resource_323_safety-gymnasium.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/PKU-Alignment/safety-gymnasium>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/PKU-Alignment/safety-gymnasium)

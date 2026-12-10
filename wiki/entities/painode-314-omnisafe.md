---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/pku-alignment/omnisafe
summary: "Open-source safe-RL training framework with strong baseline implementations."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/vla.md
sources:
  - ../../sources/repos/pai_awesome_resource_314_omnisafe.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_314_omnisafe.md
---

# OmniSafe

**OmniSafe** 收录于 awesome-physical-ai（natnew）**第 314/384** 条，分组 **Safety & Robustness**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Open-source safe-RL training framework with strong baseline implementations.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Open-source safe-RL training framework with strong baseline implementations.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 314/384 |
| 分组 | Safety & Robustness |
| 来源清单 | natnew |
| 主链接 | <https://github.com/PKU-Alignment/omnisafe> |
| 代码/仓库 | <https://github.com/pku-alignment/omnisafe> |

## 核心原理

Open-source safe-RL training framework with strong baseline implementations.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Safety & Robustness**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/PKU-Alignment/omnisafe> |
| 代码/仓库 | <https://github.com/pku-alignment/omnisafe> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew #314/384)"] --> GRP["分组: Safety & Robustness (resource)"]
    GRP --> ENT["OmniSafe (开源 Safe-RL 训练框架)"]
    ENT --> BASE["核心能力 (强基线算法实现)"]
    ENT --> REPO["官方仓库 (PKU-Alignment/omnisafe)"]
    ENT --> MAP["站内关联 (Physical AI 技术地图 / Sim2Real / VLA)"]
```

## 源码运行时序图

依据 `PKU-Alignment/omnisafe` `examples/train_policy.py`、`examples/evaluate_saved_policy.py` 与 `omnisafe/evaluator.py`，展示算法选择、约束环境包装与安全策略训练/评测循环。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "examples/train_policy.py"
  participant Agent as "omnisafe.Agent (PPO-Lag / CPO 等)"
  participant Env as "omnisafe/envs (Safety Gym 等安全约束环境)"
  participant Eval as "omnisafe/evaluator.py"
  CLI->>Agent: 解析算法名、env_id 与 custom_cfgs 启动 Agent
  loop 安全强化学习采样与约束更新
    Agent->>Env: 交互采样观测、奖励 reward 与安全代价 cost
    Env-->>Agent: 累积代价约束轨迹
    Agent->>Agent: 按拉格朗日乘子 / 置信域约束更新策略与安全价值网络
  end
  CLI->>Eval: evaluate_saved_policy() 加载权重回放并统计 reward/cost 均值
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

- [`sources/repos/pai_awesome_resource_314_omnisafe.md`](../../sources/repos/pai_awesome_resource_314_omnisafe.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/PKU-Alignment/omnisafe>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/PKU-Alignment/omnisafe)

---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/openai/safety-gym
summary: "Environments for benchmarking constrained and safe-exploration RL."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/vla.md
sources:
  - ../../sources/repos/pai_awesome_resource_322_safety-gym-openai.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_322_safety-gym-openai.md
---

# Safety Gym (OpenAI)

**Safety Gym (OpenAI)** 收录于 awesome-physical-ai（natnew）**第 322/384** 条，分组 **Safety & Robustness**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Environments for benchmarking constrained and safe-exploration RL.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Environments for benchmarking constrained and safe-exploration RL.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 322/384 |
| 分组 | Safety & Robustness |
| 来源清单 | natnew |
| 主链接 | <https://github.com/openai/safety-gym> |
| 代码/仓库 | <https://github.com/openai/safety-gym> |

## 核心原理

Environments for benchmarking constrained and safe-exploration RL.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Safety & Robustness**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/openai/safety-gym> |
| 代码/仓库 | <https://github.com/openai/safety-gym> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew #322/384)"] --> GRP["分组: Safety & Robustness (resource)"]
    GRP --> ENT["Safety Gym (OpenAI 基准环境)"]
    ENT --> ENV["核心用途 (受约束强化学习与安全探索评测)"]
    ENT --> REPO["官方仓库 (openai/safety-gym)"]
    ENT --> MAP["站内关联 (Physical AI 技术地图 / Sim2Real / VLA)"]
```

## 源码运行时序图

依据 `openai/safety-gym`（仓库已归档）`safety_gym/envs/suite.py`、`engine.py` 与 `world.py`，展示 Gym 注册安全任务环境、MuJoCo 状态步进与 cost 累加接口。

```mermaid
sequenceDiagram
  autonumber
  participant User as "外部训练脚本 (gym.make)"
  participant Suite as "safety_gym/envs/suite.py"
  participant Eng as "safety_gym/envs/engine.py"
  participant MJ as "world.py (mujoco_py)"
  User->>Suite: gym.make('Safexp-PointGoal1-v0') 创建预配置环境
  Suite->>Eng: 实例化 Engine 并构造 Hazard/Vase/Pillar 与机器人
  loop Episode 交互步
    User->>Eng: env.step(action)
    Eng->>MJ: 推进 MuJoCo 物理仿真并更新传感器 (Lidar/Goal)
    MJ-->>Eng: 检测安全约束违例并写入 info['cost']
    Eng-->>User: 返回 obs, reward, done, info
  end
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

- [`sources/repos/pai_awesome_resource_322_safety-gym-openai.md`](../../sources/repos/pai_awesome_resource_322_safety-gym-openai.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/openai/safety-gym>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/openai/safety-gym)

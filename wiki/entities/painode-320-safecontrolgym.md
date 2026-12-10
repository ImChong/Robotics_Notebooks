---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/utiasdsl/safe-control-gym
summary: "Benchmark suite for safe learning-based control with constraints and disturbances."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/vla.md
sources:
  - ../../sources/repos/pai_awesome_resource_320_safe-control-gym.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_320_safe-control-gym.md
---

# Safe Control Gym

**Safe Control Gym** 收录于 awesome-physical-ai（natnew）**第 320/384** 条，分组 **Safety & Robustness**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Benchmark suite for safe learning-based control with constraints and disturbances.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Benchmark suite for safe learning-based control with constraints and disturbances.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 320/384 |
| 分组 | Safety & Robustness |
| 来源清单 | natnew |
| 主链接 | <https://github.com/utiasDSL/safe-control-gym> |
| 代码/仓库 | <https://github.com/utiasdsl/safe-control-gym> |

## 核心原理

Benchmark suite for safe learning-based control with constraints and disturbances.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Safety & Robustness**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/utiasDSL/safe-control-gym> |
| 代码/仓库 | <https://github.com/utiasdsl/safe-control-gym> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew #320/384)"] --> GRP["分组: Safety & Robustness (resource)"]
    GRP --> ENT["Safe Control Gym (基准测试套件)"]
    ENT --> BENCH["测试维度 (带约束与扰动的安全学习控制)"]
    ENT --> REPO["官方仓库 (utiasDSL/safe-control-gym)"]
    ENT --> MAP["站内关联 (Physical AI 技术地图 / Sim2Real / VLA)"]
```

## 源码运行时序图

依据 `utiasdsl/safe-control-gym` `safe_control_gym/experiments/train_rl_controller.py` 与 `safe_control_gym/envs/constraints.py`，展示配置合成、约束注入与 PyBullet/CasADi 闭环训练或 MPSC/MPC 验证流程。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "train_rl_controller.py (ConfigFactory)"
  participant Env as "PyBullet CartPole/Quadrotor + constraints.py"
  participant Dyn as "CasADi 符号先验动力学"
  participant Ctrl as "RL / LQR / MPC / MPSC 控制器"
  CLI->>Env: ConfigFactory.merge() 注入扰动与状态/输入符号安全约束
  loop 仿真控制步长
    Env-->>Ctrl: 返回当前观测与安全约束集合
    Ctrl->>Dyn: (可选模型/MPSC路径) 检查先验模型或安全过滤器修正输入
    Ctrl->>Env: 执行步进并记录越界/扰动指标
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

- [安全强化学习](../methods/safe-rl.md)：了解策略训练中的约束。
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：了解测试任务、协议与指标。

## 参考来源

- [`sources/repos/pai_awesome_resource_320_safe-control-gym.md`](../../sources/repos/pai_awesome_resource_320_safe-control-gym.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/utiasDSL/safe-control-gym>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/utiasDSL/safe-control-gym)

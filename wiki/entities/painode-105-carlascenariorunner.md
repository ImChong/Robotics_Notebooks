---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, eval]
status: complete
updated: 2026-12-10
code: https://github.com/carla-simulator/scenario_runner
summary: "Scenario-based closed-loop evaluation harness for safety-critical driving behaviors."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_eval_105_carla-scenariorunner.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_eval_105_carla-scenariorunner.md
---

# CARLA ScenarioRunner

**CARLA ScenarioRunner** 收录于 awesome-physical-ai（natnew）**第 105/384** 条，分组 **Evaluation Methodology**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Scenario-based closed-loop evaluation harness for safety-critical driving behaviors.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| RL | Reinforcement Learning | 评测统计口径常用于 RL |
| VLA | Vision-Language-Action | 通才策略评测对象 |

## 为什么重要

- Scenario-based closed-loop evaluation harness for safety-critical driving behaviors.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 105/384 |
| 分组 | Evaluation Methodology |
| 来源清单 | natnew |
| 主链接 | <https://github.com/carla-simulator/scenario_runner> |
| 代码/仓库 | <https://github.com/carla-simulator/scenario_runner> |

## 核心原理

Scenario-based closed-loop evaluation harness for safety-critical driving behaviors.

该条目在 Physical AI 清单中的角色是 **eval**，分组 **Evaluation Methodology**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/carla-simulator/scenario_runner> |
| 代码/仓库 | <https://github.com/carla-simulator/scenario_runner> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    A["安全关键驾驶行为场景定义"] --> B["CARLA ScenarioRunner (natnew 105/384)"]
    B --> C["官方仓库 (github.com/carla-simulator/scenario_runner)"]
    B --> D["基于场景的闭环仿真评测"]
    D --> E["关联方向: RL / VLA 与 Sim2Real"]
```

## 源码运行时序图

依据 `carla-simulator/scenario_runner` `scenario_runner.py` 与 `srunner/`，展示连接 CARLA 服务器、加载 OpenSCENARIO/Python 场景及执行被测自主智能体的时序。

```mermaid
sequenceDiagram
  autonumber
  participant Entry as "scenario_runner.py"
  participant Client as "CARLA World / Client"
  participant Mgr as "ScenarioManager (srunner/)"
  participant Agent as "AutonomousAgent (agent_wrapper.py)"
  Entry->>Client: get_carla_version() 检查并连接运行中的 CARLA 服务端
  Entry->>Mgr: 解析 XML / OpenSCENARIO (.xosc) 构建场景行为树
  Mgr->>Agent: 绑定传感器与载体并初始化 AgentWrapper
  loop 仿真 Tick 循环
    Client-->>Agent: 传入传感器观测 Tick 数据
    Agent-->>Client: 返回油门/转向/刹车控制命令
    Mgr->>Mgr: 评估碰撞、越界、超时与场景完成判据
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

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：了解测试任务、协议与指标。
- [工程仿真建模与验证](../methods/engineering-simulation-workflow.md)：对照模型设置、求解与验证。

## 参考来源

- [`sources/repos/pai_awesome_eval_105_carla-scenariorunner.md`](../../sources/repos/pai_awesome_eval_105_carla-scenariorunner.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/carla-simulator/scenario_runner>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/carla-simulator/scenario_runner)

---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-09-20
code: https://github.com/robotecai/rai
summary: "Vendor-agnostic agentic framework for ROS 2."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_129_rai.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_129_rai.md
---

# RAI

**RAI** 收录于 awesome-physical-ai（aichr）**第 129/384** 条，分组 **Frameworks & Libraries**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Vendor-agnostic agentic framework for ROS 2.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Vendor-agnostic agentic framework for ROS 2.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 129/384 |
| 分组 | Frameworks & Libraries |
| 来源清单 | aichr |
| 主链接 | <https://github.com/RobotecAI/rai> |
| 代码/仓库 | <https://github.com/robotecai/rai> |

## 核心原理

Vendor-agnostic agentic framework for ROS 2.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Frameworks & Libraries**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/RobotecAI/rai> |
| 代码/仓库 | <https://github.com/robotecai/rai> |
| 开源核查 | 已检出 `robotecai/rai @ 0b19ba9`（Apache-2.0），包含 `rai_core`、`rai_sim`、`rai_bench`、`rai_perception` 等 ROS 2 具身智能体包 |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

以下对齐 `robotecai/rai @ 0b19ba9`（`src/rai_core/rai/__init__.py` 与 `README.md`）的多模态 Agent 运行与工具执行链路：

```mermaid
sequenceDiagram
    autonumber
    participant User as 操作员 / ROS 任务消息
    participant Init as rai.initialization
    participant Agent as AgentRunner / ReActAgent
    participant Tools as rai_perception / ROS 2 Tools
    participant Sim as rai_sim / ROS 2 机器人接口

    User->>Init: 加载配置 (get_llm_model / get_embeddings_model)
    Init-->>Agent: 注入 LLM 客户端与 Tracing 回调
    User->>Agent: 提交自然语言任务指令
    loop ReAct 推理-执行步
        Agent->>Tools: 调用视觉感知 (Grounded SAM 2) 或 ROS 状态查询工具
        Tools-->>Agent: 返回结构化感知观测与本体状态
        Agent->>Sim: 下发动作工具调用 (导航 / 机械臂控制)
        Sim-->>Agent: 返回执行回执与新观测
    end
    Agent-->>User: 返回任务结果与轨迹状态
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (aichr 129/384)"] --> GRP["Frameworks & Libraries (resource)"]
    GRP --> ENT["RAI"]
    ENT --> AG["厂商无关智能体框架 (Vendor-agnostic Agentic Framework)"]
    AG --> ROS2["ROS 2 生态集成"]
    ROS2 --> APP["具身策略与部署 (VLA / Sim2Real)"]
    ENT -.->|"核对官方仓与文档"| REPO["GitHub 官方仓 (RobotecAI/rai)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [机器人智能体执行框架](../methods/robot-agent-harness.md)：对照规划、执行接口与反馈机制。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与模块接入。

## 参考来源

- [`sources/repos/pai_awesome_resource_129_rai.md`](../../sources/repos/pai_awesome_resource_129_rai.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/RobotecAI/rai>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/RobotecAI/rai)

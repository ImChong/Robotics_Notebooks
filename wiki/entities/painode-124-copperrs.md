---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/copper-project/copper-rs
summary: "OS for robots in Rust with deterministic replay."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_124_copper-rs.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_124_copper-rs.md
---

# copper-rs

**copper-rs** 收录于 awesome-physical-ai（aichr）**第 124/384** 条，分组 **Frameworks & Libraries**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

OS for robots in Rust with deterministic replay.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- OS for robots in Rust with deterministic replay.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 124/384 |
| 分组 | Frameworks & Libraries |
| 来源清单 | aichr |
| 主链接 | <https://github.com/copper-project/copper-rs> |
| 代码/仓库 | <https://github.com/copper-project/copper-rs> |

## 核心原理

OS for robots in Rust with deterministic replay.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Frameworks & Libraries**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/copper-project/copper-rs> |
| 代码/仓库 | <https://github.com/copper-project/copper-rs> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

依据 `copper-project/copper-rs` `README.md`、`core/cu29_derive/src/runtime_macro.rs` 与 `core/cu29_export/src/runs.rs`，展示从 RON 静态任务图编译期连线到零分配运行及统一日志离线回放的时序。

```mermaid
sequenceDiagram
  autonumber
  participant RON as "任务图配置 (copperconfig.ron)"
  participant Macro as "cu29_derive (编译期静态生成)"
  participant RT as "CopperApp 运行时 (零堆分配热路径)"
  participant Log as "UnifiedLoggerWrite (Bincode 日志)"
  participant Exp as "cu29_export (runs.rs 确定性回放)"
  RON->>Macro: 在 Rust 编译期解析节点连接与消息类型
  Macro-->>RT: 生成静态调度执行代码
  loop 实时控制周期
    RT->>RT: 按有向无环图顺序执行 Task::process
    RT->>Log: 写入时间戳与传感器/控制日志段
  end
  Log-->>Exp: 离线读取 MainHeader 与 Lifecycle 记录重放执行过程
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (aichr 124/384)"] --> GRP["Frameworks & Libraries (resource)"]
    GRP --> ENT["copper-rs"]
    ENT --> RUST["Rust 机器人运行时/操作系统"]
    RUST --> REPLAY["确定性回放 (Deterministic Replay)"]
    REPLAY --> DEPLOY["部署与迁移对照 (VLA / Sim2Real)"]
    ENT -.->|"核对官方仓与文档"| REPO["GitHub 官方仓 (copper-project/copper-rs)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与模块接入。
- [机器人控制系统架构](../methods/robot-control-architecture.md)：了解指令、状态与执行接口。

## 参考来源

- [`sources/repos/pai_awesome_resource_124_copper-rs.md`](../../sources/repos/pai_awesome_resource_124_copper-rs.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/copper-project/copper-rs>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/copper-project/copper-rs)

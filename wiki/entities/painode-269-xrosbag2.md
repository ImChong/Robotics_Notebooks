---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/ros2/rosbag2
summary: "Standard ROS 2 recording and replay pipeline for debugging and incident analysis."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_269_rosbag2.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_269_rosbag2.md
---

# rosbag2

**rosbag2** 收录于 awesome-physical-ai（natnew）**第 269/384** 条，分组 **Production Patterns / Reference Architectures**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Standard ROS 2 recording and replay pipeline for debugging and incident analysis.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Standard ROS 2 recording and replay pipeline for debugging and incident analysis.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 269/384 |
| 分组 | Production Patterns / Reference Architectures |
| 来源清单 | natnew |
| 主链接 | <https://github.com/ros2/rosbag2> |
| 代码/仓库 | <https://github.com/ros2/rosbag2> |

## 核心原理

Standard ROS 2 recording and replay pipeline for debugging and incident analysis.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Production Patterns / Reference Architectures**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/ros2/rosbag2> |
| 代码/仓库 | <https://github.com/ros2/rosbag2> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

依据 `ros2/rosbag2` `ros2bag/ros2bag/command/bag.py`、`ros2bag/verb/play.py` 与 `rosbag2_transport`，展示 ROS 2 CLI 触发包录制/回放与存储插件（MCAP / SQLite3）的交互链路。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "ros2 bag record/play (bag.py)"
  participant Verb as "verb/record.py or verb/play.py"
  participant Trans as "rosbag2_transport (Recorder/Player)"
  participant Stor as "rosbag2_storage (MCAP / SQLite3)"
  participant DDS as "ROS 2 RMW Topics"
  CLI->>Verb: 解析 verb 子命令、QoS 与话题参数
  Verb->>Trans: 实例化 Recorder 或 Player 节点
  alt record 录制模式
    DDS-->>Trans: 订阅话题原始序列化 CDR 消息
    Trans->>Stor: 写入时间戳数据包与元数据 metadata.yaml
  else play 回放模式
    Stor-->>Trans: 按速率与播放策略读取消息包
    Trans->>DDS: 按时间顺序重新发布到 ROS 2 图
  end
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
  SRC["awesome-physical-ai (natnew 269/384)"] --> GRP["Production Patterns / Reference Architectures"]
  GRP --> ENT["rosbag2 (Standard ROS 2 Pipeline)"]
  ENT --> REC["Recording Pipeline"]
  REC --> REP["Replay Pipeline"]
  REP --> DBG["Debugging & Incident Analysis"]
  DBG --> WIKI["VLA / Sim2Real 部署对照"]
  ENT --> LINK["官方仓库 (github.com/ros2/rosbag2)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [机器人软件系统集成](../methods/robot-software-integration.md)：对照通信、驱动与模块接入。
- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：了解传感数据、时间和坐标接口。

## 参考来源

- [`sources/repos/pai_awesome_resource_269_rosbag2.md`](../../sources/repos/pai_awesome_resource_269_rosbag2.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/ros2/rosbag2>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/ros2/rosbag2)

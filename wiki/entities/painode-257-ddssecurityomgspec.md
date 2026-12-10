---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
summary: "Reference standard for authenticated, encrypted robot data buses (used by ROS 2)."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_257_dds-security-omg-spec.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_257_dds-security-omg-spec.md
---

# DDS Security (OMG Spec)

**DDS Security (OMG Spec)** 收录于 awesome-physical-ai（natnew）**第 257/384** 条，分组 **Production Patterns / Reference Architectures**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Reference standard for authenticated, encrypted robot data buses (used by ROS 2).

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Reference standard for authenticated, encrypted robot data buses (used by ROS 2).
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 257/384 |
| 分组 | Production Patterns / Reference Architectures |
| 来源清单 | natnew |
| 主链接 | <https://www.omg.org/spec/DDS-SECURITY/> |

## 核心原理

Reference standard for authenticated, encrypted robot data buses (used by ROS 2).

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Production Patterns / Reference Architectures**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://www.omg.org/spec/DDS-SECURITY/> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

**不适用**：该条目在 `awesome-physical-ai` 清单中属于基准榜单、教材书籍、开源社区、企业/实验室机构、学术会议、课程、数据集或期刊目录条目，未绑定独立可运行的程序源代码仓库。

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
  SRC["awesome-physical-ai (natnew 257/384)"] --> GRP["Production Patterns / Reference Architectures"]
  GRP --> SPEC["DDS Security (OMG Spec)"]
  SPEC --> AUTH["Authenticated Data Bus"]
  SPEC --> ENC["Encrypted Data Bus"]
  AUTH --> ROS2["Used by ROS 2"]
  ENC --> ROS2
  ROS2 --> WIKI["VLA / Sim2Real 部署对照"]
  SPEC --> LINK["官方入口 (omg.org/spec/DDS-SECURITY)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：为 ROS 2 等机器人通信总线提供身份认证与数据加密规范，支撑多模块系统集成时的通信安全。
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：在机器人分层控制系统的组件间数据总线中界定安全通信与访问控制边界。

## 参考来源

- [`sources/repos/pai_awesome_resource_257_dds-security-omg-spec.md`](../../sources/repos/pai_awesome_resource_257_dds-security-omg-spec.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://www.omg.org/spec/DDS-SECURITY/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://www.omg.org/spec/DDS-SECURITY/)

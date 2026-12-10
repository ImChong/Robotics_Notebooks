---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, standard]
status: complete
updated: 2026-12-10
summary: "Functional safety standard for electrical and software systems in road vehicles."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/vla.md
sources:
  - ../../sources/repos/pai_awesome_standard_136_iso-26262.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_standard_136_iso-26262.md
---

# ISO 26262

**ISO 26262** 收录于 awesome-physical-ai（natnew）**第 136/384** 条，分组 **Governance & Policy**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Functional safety standard for electrical and software systems in road vehicles.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| RMF | Risk Management Framework | AI 风险管理框架 |
| ISO | International Organization for Standardization | 机器人/功能安全标准族 |

## 为什么重要

- Functional safety standard for electrical and software systems in road vehicles.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 136/384 |
| 分组 | Governance & Policy |
| 来源清单 | natnew |
| 主链接 | <https://www.iso.org/standard/43464.html> |

## 核心原理

Functional safety standard for electrical and software systems in road vehicles.

该条目在 Physical AI 清单中的角色是 **standard**，分组 **Governance & Policy**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://www.iso.org/standard/43464.html> |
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
    IDX["awesome-physical-ai (natnew 136/384)"] --> GRP["Governance & Policy (standard)"]
    GRP --> ENT["ISO 26262"]
    ENT --> FS["道路车辆功能安全标准 (Functional Safety)"]
    FS --> EE["电气与电子系统 (Electrical Systems)"]
    FS --> SW["车载软件系统 (Software Systems)"]
    EE --> ALIGN["物理智能系统安全治理对照 (RMF / ISO)"]
    SW --> ALIGN
    ENT -.->|"核对标准版本"| DOC["官方入口 (iso.org/standard/43464)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：为道路车辆及轮式自主平台的电子电气与控制软件提供功能安全等级划分和容错架构规范。
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：约束车规级自主系统在传感、通信与控制软件集成阶段的安全验证、故障诊断与开发可追溯性。

## 参考来源

- [`sources/repos/pai_awesome_standard_136_iso-26262.md`](../../sources/repos/pai_awesome_standard_136_iso-26262.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://www.iso.org/standard/43464.html>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://www.iso.org/standard/43464.html)

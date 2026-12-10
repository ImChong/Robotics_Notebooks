---
type: entity
project_id: ascend-quadruped
tags:
  - repo
  - usc
  - wheel-legged
  - hardware
  - usc
status: complete
updated: 2026-11-01
code: https://github.com/DRCL-USC/Ascend_Quadruped
related:
  - ../entities/quadruped-robot.md
  - ../tasks/locomotion.md
  - ../overview/quadruped-open-source-projects-technology-map.md
sources:
  - ../../sources/repos/ascend_quadruped.md
  - ../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md
summary: "Ascend Quadruped 在文中被描述为南加州大学开发的低成本轮足平台，完整开源机械与电路设计（文章说法）。"
original: ../../sources/repos/ascend_quadruped.md
---

# Ascend Quadruped

**Ascend Quadruped**（[GitHub](https://github.com/DRCL-USC/Ascend_Quadruped)）来自 [古月居转载的四足机器人开源项目综述](https://mp.weixin.qq.com/s/pRGoPm41qYCNyHPWR6Dl6A)，属「轮足机器人」组。

## 一句话定义

**Ascend Quadruped 在文中被描述为南加州大学开发的低成本轮足平台，完整开源机械与电路设计（文章说法）。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| USC | University of Southern California | 南加州大学 |

## 为什么重要

- 综述把它放在「轮足机器人」这条技术路线下，作为可读源码的参照项目；横向对比见 [四足机器人开源项目技术地图：从极简运动学到研究级硬件（36 个 GitHub 项目）](../overview/quadruped-open-source-projects-technology-map.md)。
- 文中星标：（文中未给）（文章表述，入库日未复核）。

## 核心信息

| 项 | 内容 |
|----|------|
| **仓库** | [DRCL-USC/Ascend_Quadruped](https://github.com/DRCL-USC/Ascend_Quadruped) |
| **可达性** | `git ls-remote` 失败，未核对（2026-11-01） |
| **文章归类** | 轮足机器人 |

## 文章说法核对

- **文章：** 文章仅一句话：南加州大学低成本轮足平台，完整开源机械和电路设计。
- **README / 核查：** 入库日 `git ls-remote` 访问 github.com/DRCL-USC/Ascend_Quadruped 失败（仓库可能已更名、迁移或私有），**未能核对 README**。
- **差异与保留：** 本节点只有文章一句话；所有细节均未核实，勿作为开源状态依据。

## 机制与架构图

```mermaid
flowchart TD
  Blog["古月居四足开源综述（轮足机器人组）"] --> Entry["Ascend Quadruped（USC 低成本轮足平台）"]
  Entry --> Claim["文章表述：完整开源机械与电路设计"]
  Entry --> Repo["GitHub 仓库：DRCL-USC/Ascend_Quadruped"]
  Repo --> Check["入库日核查（2026-11-01）：git ls-remote 失败，README 与细节未核实"]
```

## 核心机制

Ascend Quadruped 在文中被描述为南加州大学开发的低成本轮足平台，完整开源机械与电路设计（文章说法）。

## 源码运行时序图

**不适用**：登记仓库 `DRCL-USC/Ascend_Quadruped` 截至本次核查返回 HTTP 404，暂无可核验源码。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [混合运动](../tasks/hybrid-locomotion.md) — 将开源轮足平台放到轮式滚动与腿式跨障的任务谱系中理解。
- [quadruped-robot](../entities/quadruped-robot.md)
- [locomotion](../tasks/locomotion.md)
- [quadruped-open-source-projects-technology-map](../overview/quadruped-open-source-projects-technology-map.md)

## 参考来源

- [ascend_quadruped.md](../../sources/repos/ascend_quadruped.md)
- [wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md](../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/pRGoPm41qYCNyHPWR6Dl6A)

## 推荐继续阅读

- [quadruped-robot](../entities/quadruped-robot.md)
- [locomotion](../tasks/locomotion.md)

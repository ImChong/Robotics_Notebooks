---
type: entity
project_id: awesome-wheeled-legged
tags:
  - repo
  - independent
  - wheel-legged
  - awesome-list
  - resources
status: complete
updated: 2026-12-10
code: https://github.com/XinLang2019/awesome-wheeled-legged
related:
  - ../tasks/locomotion.md
  - ../entities/open-source-humanoid-hardware.md
  - ../overview/quadruped-open-source-projects-technology-map.md
sources:
  - ../../sources/repos/awesome_wheeled_legged.md
  - ../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md
summary: "awesome-wheeled-legged 是轮足机器人资源清单：开源项目、论文、概览 PPT、硬件平台。"
original: ../../sources/repos/awesome_wheeled_legged.md
---

# awesome-wheeled-legged

**awesome-wheeled-legged**（[GitHub](https://github.com/XinLang2019/awesome-wheeled-legged)）来自 [古月居转载的四足机器人开源项目综述](https://mp.weixin.qq.com/s/pRGoPm41qYCNyHPWR6Dl6A)，属「轮足机器人」组。

## 一句话定义

**awesome-wheeled-legged 是轮足机器人资源清单：开源项目、论文、概览 PPT、硬件平台。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| — | — | 本项目无需额外缩写 |

## 为什么重要

- 综述把它放在「轮足机器人」这条技术路线下，作为可读源码的参照项目；横向对比见 [四足机器人开源项目技术地图：从极简运动学到研究级硬件（36 个 GitHub 项目）](../overview/quadruped-open-source-projects-technology-map.md)。
- 文中星标：29（文章表述，入库日未复核）。

## 核心信息

| 项 | 内容 |
|----|------|
| **仓库** | [XinLang2019/awesome-wheeled-legged](https://github.com/XinLang2019/awesome-wheeled-legged) |
| **最近提交** | 2025-07-31 |
| **可达性** | `git ls-remote` 可达（2026-11-01） |
| **文章归类** | 轮足机器人 |

## 文章说法核对

- **文章：** 文章称其汇总了开源代码、学术论文与商业产品。
- **README / 核查：** README 目录为：Open Source Projects、Research Papers、OverView PPT、Hardware Platforms、License。
- **差异与保留：** 这是资源索引而非可运行项目。

## 核心原理与资源目录结构

```mermaid
flowchart LR
  Repo["XinLang2019/awesome-wheeled-legged（轮足机器人资源索引，非可运行项目）"] --> P1["Open Source Projects（开源项目）"]
  Repo --> P2["Research Papers（学术论文）"]
  Repo --> P3["OverView PPT（概览演示）"]
  Repo --> P4["Hardware Platforms（硬件平台）"]
  Repo --> P5["License（许可说明）"]
```

## 工程实践与局限

- **使用方式：** 直接通过上游 `README.md` 索引跳转到轮足机器人开源仿真/真机代码库（如 `Go2w-RL`、`Wheel-Legged-Gym`、`Tron1-IsaacGym`）及分类论文 PDF。
- **局限与风险：** 本仓库为资源索引与 PDF/PPT 文献汇编（共 28 个文件），不包含可编译或可执行的控制算法实现。

## 源码运行时序图

**不适用**：经核查 `XinLang2019/awesome-wheeled-legged` 仓库目录，仓内仅包含 `README.md` 资源清单、示例图、模型控制/RL 论文 PDF 与概览 PPT，无可执行程序入口或脚本，因此不绘制源码运行时序图。

## 推荐继续阅读

- [awesome-wheeled-legged GitHub 仓库](https://github.com/XinLang2019/awesome-wheeled-legged)

## 关联页面

- [混合运动](../tasks/hybrid-locomotion.md) — 按连续滚动、腿式越障与模式切换梳理清单里的平台。
- [locomotion](../tasks/locomotion.md)
- [open-source-humanoid-hardware](../entities/open-source-humanoid-hardware.md)
- [quadruped-open-source-projects-technology-map](../overview/quadruped-open-source-projects-technology-map.md)

## 参考来源

- [awesome_wheeled_legged.md](../../sources/repos/awesome_wheeled_legged.md)
- [wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md](../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/pRGoPm41qYCNyHPWR6Dl6A)

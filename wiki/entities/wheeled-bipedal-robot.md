---
type: entity
project_id: wheeled-bipedal-robot
tags:
  - repo
  - independent
  - wheel-legged
  - biped
  - ros
status: complete
updated: 2026-11-01
code: https://github.com/Derek-TH-Wang/wheeled_bipedal_robot
related:
  - ../entities/quadruped-robot.md
  - ../tasks/locomotion.md
  - ../overview/quadruped-open-source-projects-technology-map.md
sources:
  - ../../sources/repos/wheeled_bipedal_robot.md
  - ../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md
summary: "Wheeled Biped（Derek-TH-Wang/wheeled_bipedal_robot）在文中被描述为双足轮式机器人，展示轮腿结合的另一种形态（文章说法）。"
---

# Wheeled Biped

**Wheeled Biped**（[GitHub](https://github.com/Derek-TH-Wang/wheeled_bipedal_robot)）来自 [古月居转载的四足机器人开源项目综述](https://mp.weixin.qq.com/s/pRGoPm41qYCNyHPWR6Dl6A)，属「轮足机器人」组。

## 一句话定义

**Wheeled Biped（Derek-TH-Wang/wheeled_bipedal_robot）在文中被描述为双足轮式机器人，展示轮腿结合的另一种形态（文章说法）。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| — | — | 本项目无需额外缩写 |

## 为什么重要

- 综述把它放在「轮足机器人」这条技术路线下，作为可读源码的参照项目；横向对比见 [四足机器人开源项目技术地图：从极简运动学到研究级硬件（36 个 GitHub 项目）](../overview/quadruped-open-source-projects-technology-map.md)。
- 文中星标：（文中未给）（文章表述，入库日未复核）。

## 核心信息

| 项 | 内容 |
|----|------|
| **仓库** | [Derek-TH-Wang/wheeled_bipedal_robot](https://github.com/Derek-TH-Wang/wheeled_bipedal_robot) |
| **可达性** | `git ls-remote` 失败，未核对（2026-11-01） |
| **文章归类** | 轮足机器人 |

## 文章说法核对

- **文章：** 文章仅一句话：双足轮式机器人，展示了轮腿结合的另一种形态。
- **README / 核查：** 入库日 `git ls-remote` 访问该仓库失败（仓库可能已更名、迁移或私有），**未能核对 README**。
- **差异与保留：** 本节点只有文章一句话；所有细节均未核实，勿作为开源状态依据。

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    Review["古月居四足开源综述 (轮足机器人分组)"] --> Repo["Derek-TH-Wang/wheeled_bipedal_robot"]
    Repo --> Concept["文章描述: 双足轮式机器人 (轮腿结合形态)"]
    Repo --> Status["2026-11-01 核查: git ls-remote 失败, README 与细节待核实"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：仓库 `Derek-TH-Wang/wheeled_bipedal_robot` 经 `git clone` 核对返回 HTTP 404（Repository not found），无法获取并核验控制源码。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 关联页面

- [混合运动](../tasks/hybrid-locomotion.md) — 延伸阅读，理解轮式与腿式运动。
- [quadruped-robot](../entities/quadruped-robot.md)
- [locomotion](../tasks/locomotion.md)
- [quadruped-open-source-projects-technology-map](../overview/quadruped-open-source-projects-technology-map.md)

## 参考来源

- [wheeled_bipedal_robot.md](../../sources/repos/wheeled_bipedal_robot.md)
- [wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md](../../sources/blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/pRGoPm41qYCNyHPWR6Dl6A)

## 推荐继续阅读

- <https://github.com/Derek-TH-Wang/wheeled_bipedal_robot>
- <https://mp.weixin.qq.com/s/pRGoPm41qYCNyHPWR6Dl6A>

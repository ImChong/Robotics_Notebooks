---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-09
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/linkerhand-urdf.md
summary: "灵心巧手 开源项目 linkerhand-urdf（本体模型资产）：提供LinkerHand多款灵巧手URDF模型，为仿真、规划和控制器集成提供几何与关节定义。…"
institutions:
  - linkerbot
original:
  - ../../sources/repos/linkerhand-urdf.md
---

# linkerhand-urdf

## 一句话定义

**linkerhand-urdf** 是 [灵心巧手](https://github.com/linker-bot) 公开的 **本体模型资产** 开源项目：提供LinkerHand多款灵巧手URDF模型，为仿真、规划和控制器集成提供几何与关节定义。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第三层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 灵心巧手 |
| 类别 | 本体模型资产 |
| 官方组织 | https://github.com/linker-bot |

### 项目流程图

依据 [linker-bot/linkerhand-urdf](https://github.com/linker-bot/linkerhand-urdf) 仓库 README 与顶层目录结构：

```mermaid
flowchart LR
  REPO["linkerhand-urdf 灵巧手模型仓"] --> SERIES1["L 系列: L6/ 与 L20lite/ (L10) 与 L20/ 与 L25/ 与 L30/"]
  REPO --> SERIES2["O / T 系列: O6/ 与 O7/ 与 T12/"]
  REPO --> ARCH["archive/lhg20/ (LHG20 仅 left/)"]
  SERIES1 --> LR["各型号按 left/ 与 right/ 组织 URDF 与几何资源"]
  SERIES2 --> LR
  ARCH --> USE["仿真、运动规划与控制器集成"]
  LR --> USE
```

## 原文核对

README 把型号和左右手分开，LHG20 仅列左手档案。加载 URDF 时应确保关联网格和关节约束来自同一型号与侧别。

[官方资料核对与版本](../../sources/repos/linkerhand-urdf.md)

## 源码运行时序图

**不适用**。仓库提供各型号左右手的 URDF 与网格。解析和渲染由调用方加载器负责，本仓未提供独立控制程序。

> 核对依据（2026-12-09）：<https://github.com/linker-bot/linkerhand-urdf/tree/49f26021b0a91ff5c33150df22970c07bb548672>。

## 工程实践

先核对 URDF 中根关节、活动关节和手性，再做碰撞与坐标系验证。

1. 从官方 GitHub/Gitee 组织检索 `linkerhand-urdf` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- **开源状态**：以仓库 README 与 release 为准（入库日按文章描述归纳，未逐仓 clone 验证）。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：了解连杆、关节和模型资产。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照模型在软件工具链中的接入。

## 参考来源

- [linkerhand-urdf 源码归档](../../sources/repos/linkerhand-urdf.md)（<https://github.com/linker-bot/linkerhand-urdf>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [灵心巧手 官方组织](https://github.com/linker-bot)

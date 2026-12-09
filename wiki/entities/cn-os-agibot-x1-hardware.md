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
  - ../../sources/repos/agibot_x1_hardware.md
summary: "智元机器人 开源项目 agibot_x1_hardware（本体模型资产）：官方本体模型资产（URDF/MJCF/USD），供仿真、训练与部署引用…"
institutions:
  - agibot
original:
  - ../../sources/repos/agibot_x1_hardware.md
---

# agibot_x1_hardware

## 一句话定义

**agibot_x1_hardware** 是 [智元机器人](https://github.com/AgibotTech) 公开的 **本体模型资产** 开源项目：官方本体模型资产（URDF/MJCF/USD），供仿真、训练与部署引用

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 智元机器人 |
| 类别 | 本体模型资产 |
| 官方组织 | https://github.com/AgibotTech、https://github.com/AimRT、https://github.com/OpenDriveLab |

```mermaid
flowchart LR
  ORG["智元机器人 AgibotTech<br/>(国内开源全景 第一层)"] --> ASSET["agibot_x1_hardware<br/>(URDF / MJCF / USD 本体资产)"]
  ASSET --> USE["仿真、训练与部署引用<br/>(模型描述流程 · 软件系统集成)"]
```

## 原文核对

代码树按 2024-10、2025-01 和 2025-03 发布。装配、BOM、STEP 以及分卷文件各有版本边界。

[官方资料核对与版本](../../sources/repos/agibot_x1_hardware.md)

## 源码运行时序图

**不适用**。公开仓面向硬件制造与装配，内容为 BOM、CAD、装配文档和分卷档案，控制实现不在此仓。

> 核对依据（2026-12-09）：<https://github.com/AgibotTech/agibot_x1_hardware/tree/29e662154dec89e07626ab6d30e5de11baeae439>。

## 工程实践

选用同一次发布的 BOM、装配和 CAD 文件，跨修订混用前核对零件与连接尺寸。

1. 从官方 GitHub/Gitee 组织检索 `agibot_x1_hardware` 仓库并核对 README 许可与依赖。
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

- [agibot_x1_hardware 源码归档](../../sources/repos/agibot_x1_hardware.md)（<https://github.com/AgibotTech/agibot_x1_hardware>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [智元机器人 官方组织](https://github.com/AgibotTech)

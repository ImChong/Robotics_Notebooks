---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-07
related:
  - ./agibot-aimdk-x2.md
  - ./cn-os-aimrt.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/agibot_x2_urdf.md
summary: "智元按 X2 Ultra、X2 Ultra-N 和 X2 EDU 机型发布 URDF、MuJoCo MJCF 和 STL 网格，用于模型查看和仿真接入。"
institutions:
  - agibot
original:
  - ../../sources/repos/agibot_x2_urdf.md
---

# agibot_x2_urdf

## 一句话定义

**agibot_x2_urdf** 是 [智元机器人](https://github.com/AgibotTech) 公开的 **本体模型资产** 开源项目：官方本体模型资产（URDF、MuJoCo MJCF 和 STL 网格），供模型查看和仿真接入。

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

### 项目流程图

依据 [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf) 仓库 README 与本页工程实践说明：

```mermaid
flowchart LR
  PLATE["核对颈部铭牌型号"] -->|"X2 Ultra"| V13["X2_URDF-v1.3.0/"]
  PLATE -->|"X2 Ultra -N / X2 EDU"| V14["X2_URDF-v1.4.0/"]
  V13 --> V13F["x2_ultra.urdf / simple_collision / x2_fist / x2_ultra.xml / scene.xml / meshes/ (STL)"]
  V14 --> V14F["X2-Ultra 与 X2-EDU URDF / omnihand / omnipicker / XML / scene.xml / meshes/ (STL)"]
  V13F --> MJ["MuJoCo Viewer (--mjcf scene.xml)"]
  V14F --> MJ
  V13F --> VSC["VSCode URDF Visualizer"]
  V14F --> VSC
  V13F --> REAL["真机部署配合 AimDK X2 SDK 与 AimRT 运行时"]
  V14F --> REAL
```

## 源码运行时序图

**不适用**。官方仓提供多个 X2 机型的 URDF、MJCF 和网格，由所选的查看器或仿真引擎运行。

> 核对依据（2026-12-07）：[`AgibotTech/agibot_x2_urdf@575cc6b9`](https://github.com/AgibotTech/agibot_x2_urdf/tree/575cc6b988f976c23550e0db85aa1e5475d3652d) 的 [`README.md`](https://github.com/AgibotTech/agibot_x2_urdf/blob/575cc6b988f976c23550e0db85aa1e5475d3652d/README.md)。

## 工程实践

1. 读取机器人颈部铭牌区分 X2 Ultra、X2 Ultra-N 与 X2 EDU。按官方版本映射选择目录，并验证模型引用的网格路径。
2. **真机部署** 需配合 [AimDK X2](./agibot-aimdk-x2.md) SDK 与 [AimRT](./cn-os-aimrt.md) 运行时 — URDF 只解决仿真/训练侧资产引用。
3. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 上游公开模型资产采用木兰宽松许可证第 2 版。资产适用机型和场景按锁定版本的官方 README 说明核对。

## 关联页面

- [AimDK X2（二次开发框架）](./agibot-aimdk-x2.md)
- [AimRT（部署运行时）](./cn-os-aimrt.md)
- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：了解连杆、关节和模型资产。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照模型在软件工具链中的接入。

## 参考来源

- [agibot_x2_urdf 源码归档](../../sources/repos/agibot_x2_urdf.md)（<https://github.com/AgibotTech/agibot_x2_urdf>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [智元机器人 官方组织](https://github.com/AgibotTech)

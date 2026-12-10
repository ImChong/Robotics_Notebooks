---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-10
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/roboorchardhardware.md
summary: "地平线 开源项目 RoboOrchardHardware（本体模型资产）：官方本体模型资产（URDF/MJCF/USD），供仿真、训练与部署引用…"
institutions:
  - horizon-robotics
original: ../../sources/repos/roboorchardhardware.md
---

# RoboOrchardHardware

## 一句话定义

**RoboOrchardHardware** 是 [地平线](https://github.com/HorizonRobotics) 公开的 **本体模型资产** 开源项目：官方本体模型资产（URDF/MJCF/USD），供仿真、训练与部署引用

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第四层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 地平线 |
| 类别 | 本体模型资产 |
| 官方组织 | https://github.com/HorizonRobotics |

### 架构流程图

```mermaid
flowchart LR
  REPO["RoboOrchardHardware (CERN-OHL-P-2.0)"] --> CAM["相机支架 STEP 资产 (D405 腕部 / D435 高低中位与腕部 / D455 中位 / 底座紧固件)"]
  REPO --> CAL["可拆卸标定组件 (calibration_board 可与相机支架组合)"]
  REPO --> GRP["夹爪配件 STEP 资产 (pointed 尖头套 / fold_clothes 尖头夹爪)"]
  CAM --> PRINT["3D 打印件制造与预览图核对 (3d_print_assets / images)"]
  CAL --> PRINT
  GRP --> PRINT
  PRINT --> USE["机器人标定、仿真训练与真机部署引用"]
```

## 源码运行时序图

**不适用**：经核查 `HorizonRobotics/RoboOrchardHardware` 仓库目录（21 个文件），仅包含 `3d_print_assets/*.step`（标定板、D405/D435/D455 相机支架与夹爪套筒 CAD 文件）和对应预览图，无软件源码。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `RoboOrchardHardware` 仓库并核对 README 许可与依赖。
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

- [RoboOrchardHardware 源码归档](../../sources/repos/roboorchardhardware.md)（<https://github.com/HorizonRobotics/RoboOrchardHardware>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [地平线 官方组织](https://github.com/HorizonRobotics)

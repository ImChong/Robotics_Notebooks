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
  - ../../sources/repos/a3_ultra_usd.md
summary: "智元机器人 开源项目 A3_Ultra_usd（本体模型资产）：仿真级USD按Isaac Sim Asset Structure 3.0组织A3 Ultra的层级、视觉与碰撞网格、质量惯量、关节限制和驱动参数，并通过Physics Variant切换通用USD、PhysX和MuJoCo物理配置。…"
institutions:
  - agibot
original: ../../sources/repos/a3_ultra_usd.md
---

# A3_Ultra_usd

## 一句话定义

**A3_Ultra_usd** 是 [智元机器人](https://github.com/AgibotTech) 公开的 **本体模型资产** 开源项目：仿真级USD按Isaac Sim Asset Structure 3.0组织A3 Ultra的层级、视觉与碰撞网格、质量惯量、关节限制和驱动参数，并通过Physics Variant切换通用USD、PhysX和MuJoCo物理配置。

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

### 架构流程图

依据 [AgibotTech/A3_Ultra_usd](https://github.com/AgibotTech/A3_Ultra_usd) 仓库 README（`raise_a3_ultra_t3d0/`，按 Isaac Sim Asset Structure 3.0 组织）：

```mermaid
flowchart TD
  ENTRY["interface.usda (Structure 3.0 推荐入口) / raise_a3_ultra_t3d0.usda"] --> BASE["payloads/base.usda (运动学层级与实例)"]
  ENTRY --> ROBOT["payloads/robot.usda (Sublayer: Isaac Robot Schema)"]
  ENTRY --> VAR{"Physics Variant Set (默认 physx)"}
  BASE --> MAT["payloads/materials.usda (材质)"]
  BASE --> INST["payloads/instances.usda (视觉/碰撞实例)"]
  BASE --> GEO["payloads/geometries.usd (二进制几何)"]
  VAR -->|"none"| NONE["不加载物理层"]
  VAR -->|"physics"| PHY["payloads/Physics/physics.usda (通用 USD Physics)"]
  VAR -->|"physx"| PHYSX["payloads/Physics/physx.usda (Isaac Sim 6.0.1 PhysX)"]
  VAR -->|"mujoco"| MJ["payloads/Physics/mujoco.usda (MuJoCo 物理层)"]
```

## 源码运行时序图

**不适用**：经核查 `AgibotTech/A3_Ultra_usd` 仓库，仓内仅含 `raise_a3_ultra_t3d0/` 的 OpenUSD（`.usd`/`.usda`）资产层级与物理变体（`none`/`physics`/`physx`/`mujoco`），需在外部 Isaac Sim 6.0.1 或 OpenUSD 运行时加载，无独立可执行代码。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `A3_Ultra_usd` 仓库并核对 README 许可与依赖。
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

- [A3_Ultra_usd 源码归档](../../sources/repos/a3_ultra_usd.md)（<https://github.com/AgibotTech/A3_Ultra_usd>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [智元机器人 官方组织](https://github.com/AgibotTech)

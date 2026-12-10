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
  - ../../sources/repos/a3-a3u-robot-model.md
summary: "智元机器人 开源项目 A3-A3U-robot-model（本体模型资产）：提供A3与A3 Ultra多个版本的URDF、MJCF、网格、RViz配置及部分SRDF，使机器人几何、关节和规划语义能够进入ROS、MuJoCo与MoveIt工具链。…"
institutions:
  - agibot
original: ../../sources/repos/a3-a3u-robot-model.md
---

# A3-A3U-robot-model

## 一句话定义

**A3-A3U-robot-model** 是 [智元机器人](https://github.com/AgibotTech) 公开的 **本体模型资产** 开源项目：提供A3与A3 Ultra多个版本的URDF、MJCF、网格、RViz配置及部分SRDF，使机器人几何、关节和规划语义能够进入ROS、MuJoCo与MoveIt工具链。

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

依据 [AgibotTech/A3-A3U-robot-model](https://github.com/AgibotTech/A3-A3U-robot-model) 仓库 README 与目录结构，本仓仅包含静态模型资源（不含控制器、驱动或启动脚本）：

```mermaid
flowchart LR
  REPO["A3-A3U-robot-model 静态资产仓"] --> BASE["基础版: a3_t2d5/ 与 a3_t3d0/"]
  REPO --> ULTRA["Ultra 版: a3_ultra_t2d5/ 与 a3_ultra_t3d0/ (含灵巧手)"]
  BASE --> MESH["meshes/ (STL 网格)"]
  ULTRA --> MESH
  BASE --> URDF_B["urdf/model.urdf"]
  BASE --> MJCF_B["mjcf/a3_t2d5.xml 与 a3_t3d0.xml"]
  BASE --> RVIZ_B["rviz/display.rviz"]
  ULTRA --> URDF_U["urdf/model.urdf 与 model_planning.urdf"]
  ULTRA --> SRDF_U["urdf/model_planning.srdf"]
  ULTRA --> MJCF_U["mjcf/a3_ultra_*.xml"]
  URDF_B --> ROS["ROS / ROS 2 与 RViz 可视化"]
  RVIZ_B --> ROS
  URDF_U --> MOVEIT["MoveIt 运动规划 (仅 A3 Ultra 提供 SRDF)"]
  SRDF_U --> MOVEIT
  MJCF_B --> MJ["MuJoCo 仿真加载"]
  MJCF_U --> MJ
```

## 源码运行时序图

**不适用**：经核查 `AgibotTech/A3-A3U-robot-model` 仓库目录与 `README.md`，仓内仅包含 `a3_*` / `a3_ultra_*` 各版本的 URDF、MJCF、SRDF、STL 网格及 `display.rviz` 静态资产，README 明确声明不包含控制器、硬件驱动或启动脚本。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `A3-A3U-robot-model` 仓库并核对 README 许可与依赖。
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

- [A3-A3U-robot-model 源码归档](../../sources/repos/a3-a3u-robot-model.md)（<https://github.com/AgibotTech/A3-A3U-robot-model>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [智元机器人 官方组织](https://github.com/AgibotTech)

---
type: entity
tags: [repo, china-embodied-opensource, open-source, project, realman]
status: complete
updated: 2026-12-10
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/models.md
summary: "星动纪元 开源项目 models（本体模型资产）：官方本体模型资产（URDF/MJCF/USD），供仿真、训练与部署引用…"
institutions:
  - roboterax
original: ../../sources/repos/models.md
---

# models

## 一句话定义

**models** 是 [星动纪元](https://github.com/roboterax) 公开的 **本体模型资产** 开源项目：官方本体模型资产（URDF/MJCF/USD），供仿真、训练与部署引用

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
| 机构 | 星动纪元 |
| 类别 | 本体模型资产 |
| 官方组织 | https://github.com/roboterax |

### 项目流程图

依据 [roboterax/models](https://github.com/roboterax/models) 仓库 README 与顶层目录结构（STAR1 55 DoF 人形 URDF）：

```mermaid
flowchart LR
  REPO["roboterax/models 仓库"] --> STAR["star1/ (STAR1 55 DoF 人形 URDF)"]
  REPO --> IMG["images/ (zero_position / coordinate / upright 参考图)"]
  STAR --> HEAD["头部 (2 DoF) 与腰部 (3 DoF)"]
  STAR --> ARMS["双臂 (7 DoF x 2 = 14 DoF) 与双手 (12 DoF x 2 = 24 DoF)"]
  STAR --> LEGS["双腿 (6 DoF x 2 = 12 DoF; 直立参考角 hip 30 / knee -60 / ankle 30 度)"]
  HEAD --> USE["仿真、训练与部署引用"]
  ARMS --> USE
  LEGS --> USE
```

## 源码运行时序图

**不适用**：经核查 `roboterax/models` 仓库，仅包含 55-DoF 人形机器人 `star1/` 的 URDF 与 STL 网格描述文件，用于运动学可视化与外部仿真器加载，无可执行源码。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `models` 仓库并核对 README 许可与依赖。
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

- [models 源码归档](../../sources/repos/models.md)（<https://github.com/roboterax/models>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [星动纪元 官方组织](https://github.com/roboterax)

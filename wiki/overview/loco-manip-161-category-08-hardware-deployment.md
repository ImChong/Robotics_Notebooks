---
type: overview
tags: [loco-manipulation, humanoid, category-hub, survey]
status: complete
updated: 2026-12-10
summary: "人形 Loco-Manip 161 篇 · 08 硬件平台、感知配置与部署扩展（11 篇）— 本体、传感器和真实部署系统。"
original: ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ./humanoid-loco-manip-161-papers-technology-map.md
---

# Loco-Manip 161 分类 08：硬件平台、感知配置与部署扩展

> **分类页**：**08 硬件平台、感知配置与部署扩展**；总地图见 [人形 Loco-Manip 161 篇技术地图](./humanoid-loco-manip-161-papers-technology-map.md)。

## 一句话定义

**Loco-Manip 161 分类 08：硬件平台、感知配置与部署扩展**：人形 Loco-Manip 161 篇 · 08 硬件平台、感知配置与部署扩展（11 篇）— 本体、传感器和真实部署系统。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |

## 为什么重要

- **研究与工程定位：** 人形 Loco-Manip 161 篇 · 08 硬件平台、感知配置与部署扩展（11 篇）— 本体、传感器和真实部署系统。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

人形 Loco-Manip 161 篇 · 08 硬件平台、感知配置与部署扩展（11 篇）— 本体、传感器和真实部署系统。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 核心问题

本体、传感器和真实部署系统

## 本组论文（11 篇）

| # | 工作 | Wiki 实体 |
|---|------|-----------|
| 135 | AMO | [paper-loco-manip-161-135-amo](../entities/paper-loco-manip-161-135-amo.md) |
| 136 | DemoHLM | [paper-loco-manip-161-136-demohlm](../entities/paper-loco-manip-161-136-demohlm.md) |
| 137 | Gallant | [paper-loco-manip-161-137-gallant](../entities/paper-loco-manip-161-137-gallant.md) |
| 138 | Mobile-TeleVision | [paper-loco-manip-161-138-mobile-television](../entities/paper-loco-manip-161-138-mobile-television.md) |
| 139 | Open-TeleVision | [paper-loco-manip-161-131-open-television](../entities/paper-loco-manip-161-131-open-television.md) |
| 140 | TWIST2 | [paper-loco-manip-161-140-twist2](../entities/paper-twist2.md) |
| 141 | ToddlerBot | [paper-loco-manip-161-141-toddlerbot](../entities/paper-loco-manip-161-141-toddlerbot.md) |
| 142 | 具有实时基础地形重建的步态自适应感知人形运动 | [paper-loco-manip-161-142-n142](../entities/paper-loco-manip-161-142-n142.md) |
| 143 | 在人形操作的ACT模仿学习中，主动立体相机的性能优于多传感器设置 | [paper-loco-manip-161-143-act](../entities/paper-loco-manip-161-131-open-television.md) |
| 144 | 学习人对人的实时全身远程操作。 | [paper-loco-manip-161-144-n144](../entities/paper-loco-manip-161-144-n144.md) |
| 145 | 手眼自主配送 | [HEAD 论文](../entities/paper-notebook-hand-eye-autonomous-delivery-learning-humanoid-n.md) |

## 架构与路线图

```mermaid
flowchart LR
    BASE["本体平台与全身控制框架 (ToddlerBot / AMO / TWIST2 / Gallant)"]
    SENS["感知配置与部署适配 (主动立体相机 ACT / 实时地形重建步态感知 / 手眼自主配送)"]
    TELE["遥操作与示范采集系统 (Open-TeleVision / Mobile-TeleVision / DemoHLM / 人对人全身遥操作)"]
    OUT["人形 Loco-Manip 真实部署系统"]

    BASE --> OUT
    SENS --> OUT
    TELE --> OUT
```

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [人形 Loco-Manip 161 篇技术地图](./humanoid-loco-manip-161-papers-technology-map.md)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)

## 参考来源

- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)

## 推荐继续阅读

- [运动小脑 64 篇技术地图](./humanoid-motion-cerebellum-technology-map.md)

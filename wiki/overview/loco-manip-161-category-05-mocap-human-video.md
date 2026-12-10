---
type: overview
tags: [loco-manipulation, humanoid, category-hub, survey]
status: complete
updated: 2026-12-10
summary: "人形 Loco-Manip 161 篇 · 05 动捕、人类视频与交互动作规划（11 篇）— 人类动作数据转成机器人可用的运动和交互先验。"
original: ../../sources/repos/cartwheel-mcp.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
  - ../../sources/sites/cartwheel-comic.md
  - ../../sources/repos/cartwheel-mcp.md
related:
  - ./humanoid-loco-manip-161-papers-technology-map.md
  - ../entities/cartwheel-comic.md
---

# Loco-Manip 161 分类 05：动捕、人类视频与交互动作规划

> **分类页**：**05 动捕、人类视频与交互动作规划**；总地图见 [人形 Loco-Manip 161 篇技术地图](./humanoid-loco-manip-161-papers-technology-map.md)。

## 一句话定义

**Loco-Manip 161 分类 05：动捕、人类视频与交互动作规划**：人形 Loco-Manip 161 篇 · 05 动捕、人类视频与交互动作规划（11 篇）— 人类动作数据转成机器人可用的运动和交互先验。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |

## 为什么重要

- **研究与工程定位：** 人形 Loco-Manip 161 篇 · 05 动捕、人类视频与交互动作规划（11 篇）— 人类动作数据转成机器人可用的运动和交互先验。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

人形 Loco-Manip 161 篇 · 05 动捕、人类视频与交互动作规划（11 篇）— 人类动作数据转成机器人可用的运动和交互先验。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 核心问题

人类动作数据转成机器人可用的运动和交互先验

## 本组论文（11 篇）

| # | 工作 | Wiki 实体 |
|---|------|-----------|
| 109 | FALCON | [paper-loco-manip-161-109-falcon](../entities/paper-loco-manip-161-109-falcon.md) |
| 110 | HDMI | [paper-hrl-stack-06-hdmi](../entities/paper-hrl-stack-06-hdmi.md) |
| 111 | HITTER | [paper-loco-manip-161-111-hitter](../entities/paper-loco-manip-161-111-hitter.md) |
| 112 | HumanX | [paper-loco-manip-161-112-humanx](../entities/paper-hrl-stack-05-humanx.md) |
| 113 | Humanoid | [paper-loco-manip-161-113-humanoid](../entities/paper-amp-survey-13-humanoid-goalkeeper.md) |
| 114 | OmniRetarget | [paper-loco-manip-161-114-omniretarget](../entities/paper-hrl-stack-03-omniretarget.md) |
| 115 | ResMimic | [paper-loco-manip-161-115-resmimic](../entities/paper-resmimic.md) |
| 116 | WoCoCo | [paper-loco-manip-161-116-wococo](../entities/paper-loco-manip-161-116-wococo.md) |
| 117 | 多阶段强化学习的人形全身羽毛球 | [paper-loco-manip-161-117-n117](../entities/paper-loco-manip-161-117-n117.md) |
| 118 | 腿式机械手全身动态投掷 | [paper-loco-manip-161-118-n118](../entities/paper-loco-manip-161-118-n118.md) |
| 119 | 迈向多样化人形乒乓球：具有预测增强的统一强化学习 | [paper-loco-manip-161-119-n119](../entities/paper-loco-manip-161-119-n119.md) |

## 工程动捕工具（非论文）

- [Cartwheel Comic](../entities/cartwheel-comic.md) — 单目视频人体动捕与足部接触估计；可将人类动作导出后接入动画或机器人重定向流程。官方开放的是 API/MCP 接入方式，模型本身为云端服务。

## 架构与路线图

```mermaid
flowchart LR
    SRC["人类动作数据源 (动捕 / 人类视频 / 单目视频)"]
    TOOL["工程动捕工具 (Cartwheel Comic API 与 MCP 导出人体动捕及足部接触估计)"]
    RET["重定向与交互动作先验 (OmniRetarget / HDMI / HumanX / ResMimic / FALCON / WoCoCo)"]
    DYN["全身动态交互与体育技能 (HITTER / 守门员 / 全身羽毛球 / 全身动态投掷 / 预测增强乒乓球)"]
    OUT["机器人可用的运动与交互先验"]

    SRC --> TOOL
    TOOL --> RET
    SRC --> RET
    SRC --> DYN
    RET --> OUT
    DYN --> OUT
```

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [人形 Loco-Manip 161 篇技术地图](./humanoid-loco-manip-161-papers-technology-map.md)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)

## 参考来源

- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [Cartwheel Comic 产品资料](../../sources/sites/cartwheel-comic.md)
- [Cartwheel MCP 源码资料](../../sources/repos/cartwheel-mcp.md)

## 推荐继续阅读

- [运动小脑 64 篇技术地图](./humanoid-motion-cerebellum-technology-map.md)

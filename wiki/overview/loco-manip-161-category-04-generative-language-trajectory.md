---
type: overview
tags: [loco-manipulation, humanoid, category-hub, survey]
status: complete
updated: 2026-12-10
original:
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
summary: "人形 Loco-Manip 161 篇 · 04 生成式运动、语言控制与轨迹规划（16 篇）— 从语言、目标或条件输入生成全身动作和轨迹。"
related:
  - ./humanoid-loco-manip-161-papers-technology-map.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
---

# Loco-Manip 161 分类 04：生成式运动、语言控制与轨迹规划

> **分类页**：**04 生成式运动、语言控制与轨迹规划**；总地图见 [人形 Loco-Manip 161 篇技术地图](./humanoid-loco-manip-161-papers-technology-map.md)。

## 一句话定义

**本分类页汇总从自然语言指令、目标条件或多模态上下文生成人形全身运动与可跟踪轨迹的 16 篇代表工作，连接高层语义规划与底层全身控制（WBC）。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |

## 核心机制

从语言、目标或条件输入生成全身动作和轨迹，大致分为语言到运动/全身控制、扩散与流匹配轨迹生成，以及通用运动跟踪与世界动作模型三条路线。

## 为什么重要

- 语言与生成式模型正在把人形全身控制从固定参考轨迹扩展到开放指令与多任务场景，是高层任务规划与低层物理跟踪之间的关键接口层。
- 通过统一索引对比 H-GPT/H-ACT、扩散轨迹生成与 WAM 路线，便于在具体工程选型时核对物理可行性与真机部署边界。

## 本组论文（16 篇）

| # | 工作 | Wiki 实体 |
|---|------|-----------|
| 093 | DreamControl | [paper-loco-manip-161-093-dreamcontrol](../entities/paper-loco-manip-161-093-dreamcontrol.md) |
| 094 | EMOTION | [paper-loco-manip-161-094-emotion](../entities/paper-loco-manip-161-094-emotion.md) |
| 095 | EgoPriMo | [paper-loco-manip-161-095-egoprimo](../entities/paper-loco-manip-02-egoprimo.md) |
| 096 | FRoM-W1 | [paper-loco-manip-161-096-from-w1](../entities/paper-loco-manip-161-096-from-w1.md) |
| 097 | Harmon | [paper-loco-manip-161-097-harmon](../entities/paper-loco-manip-161-097-harmon.md) |
| 098 | LangWBC | [paper-loco-manip-161-098-langwbc](../entities/paper-bfm-37-langwbc.md) |
| 099 | MotionDisco | [paper-loco-manip-161-099-motiondisco](../entities/paper-motiondisco-extreme-humanoid-loco-manipulation.md) |
| 100 | MotionWAM | [paper-loco-manip-161-100-motionwam](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md) |
| 101 | OMG | [paper-loco-manip-161-101-omg](../entities/paper-omg-omni-modal-humanoid-control.md) |
| 102 | Robot Motion Diffusion Model | [paper-loco-manip-161-102-robot-motion-diffusion-model](../entities/paper-loco-manip-161-102-robot-motion-diffusion-model.md) |
| 103 | SONIC | [sonic-motion-tracking](../entities/nvidia-sonic.md) |
| 104 | SafeFlow | [paper-loco-manip-161-104-safeflow](../entities/paper-loco-manip-161-104-safeflow.md) |
| 105 | TextOp | [paper-loco-manip-161-022-textop](../entities/paper-loco-manip-161-022-textop.md) |
| 106 | 从语言到运动 | [paper-loco-manip-161-106-n106](../entities/paper-loco-manip-161-106-n106.md) |
| 107 | 使用潜在扩散模型进行物理一致的人形移动操作 | [paper-loco-manip-161-107-n107](../entities/paper-loco-manip-161-107-n107.md) |
| 108 | 揭示数据和模型扩展对人形机器人高级控制的影响 | [paper-loco-manip-161-108-n108](../entities/paper-loco-manip-161-108-n108.md) |

## 架构与路线图

```mermaid
flowchart LR
    IN["输入条件 (语言指令 / 任务目标 / 多模态条件)"]
    L["语言到运动与全身控制 (LangWBC / TextOp / Harmon / 从语言到运动)"]
    D["扩散与流匹配轨迹生成 (Robot Motion Diffusion Model / SafeFlow / MotionDisco / 潜在扩散物理一致移动操作)"]
    W["通用运动跟踪、WAM 与条件控制 (SONIC / MotionWAM / OMG / DreamControl / EgoPriMo / EMOTION / FRoM-W1 / 扩展规律研究)"]
    OUT["生成全身动作与轨迹 (接入 WBC / 执行层)"]

    IN --> L
    IN --> D
    IN --> W
    L --> OUT
    D --> OUT
    W --> OUT
```

## 工程实践

- 选型时需区分「人体运动生成」与「机器人物理可跟踪控制」两段接口，优先核查对应论文是否开源重定向与低层策略权重。
- 涉及语言条件全身控制时，应先在 MuJoCo/Isaac 仿真中验证动作物理一致性与接触稳定性，再考虑真机部署。

## 局限

- 本页为 161 篇人形 Loco-Manip 综述的分类导航节点，仅提供组内 16 篇工作的结构化索引，具体算法细节、指标与开源边界须点击各论文实体页核实。

## 关联页面

- [人形 Loco-Manip 161 篇技术地图](./humanoid-loco-manip-161-papers-technology-map.md)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)

## 参考来源

- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)

## 推荐继续阅读

- [运动小脑 64 篇技术地图](./humanoid-motion-cerebellum-technology-map.md)

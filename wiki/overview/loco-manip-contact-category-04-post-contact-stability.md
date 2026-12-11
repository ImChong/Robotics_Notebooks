---
type: overview
tags: [loco-manipulation, contact-rich, category-hub, survey, force-control, impedance-control]
status: complete
updated: 2026-12-11
summary: "Loco-Manip 接触专题 · 04 接触后稳定（7 篇）— 力自适应、阻抗、柔顺、负载摆动与强接触下身体如何持续？"
related:
  - ./loco-manip-contact-technology-map.md
  - ./loco-manip-contact-category-02-contact-representation.md
  - ./loco-manip-contact-category-05-vla-world-models.md
  - ../concepts/impedance-control.md
  - ../concepts/hybrid-force-position-control.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_loco_manip_contact_survey.md
original: ../../sources/blogs/wechat_embodied_ai_lab_loco_manip_contact_survey.md
---

# Loco-Manip 接触分类 04：接触后如何稳住

> **分类页**：对应 [具身智能研究室 · Loco-Manip 接触专题](https://mp.weixin.qq.com/s/UjShbwl8p1h9ukymfiRNaw) 的 **04 接触后稳定** 段；总地图见 [接触五段链路技术地图](./loco-manip-contact-technology-map.md)。

## 一句话定义

本分类汇集接触建立之后解决力自适应、模式切换、上肢柔顺及欠驱动摆动负载控制（FALCON、HMC、WoCoCo、GentleHumanoid、CHIP、HOIST、Thor）的七篇代表工作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 全身协调；负载摆动须全身间接控制 |
| RL | Reinforcement Learning | WoCoCo 顺序接触分阶段学习 |
| MPC | Model Predictive Control | 部分力控/异构元控制路线 |
| HOI | Human-Object Interaction | 推门、擦拭、协作搬运等持续接触任务 |

## 为什么重要与核心问题

真机失败常发生在 **接触已建立之后**：手上力变、脚下支撑变、物体位置变，身体仍跟踪旧轨迹。**位置跟踪只是开始，持续接触才是真机难点。**

## 核心原理：本组工作与机制分工（7 篇）

| 工作 | Wiki 实体（复用） | 文内角色 |
|------|-------------------|----------|
| FALCON | [paper-loco-manip-161-109-falcon](../entities/paper-loco-manip-161-109-falcon.md) | 下肢稳定 + 上肢任务分工；3D 力课程 |
| HMC | [paper-loco-manip-161-039-hmc](../entities/paper-loco-manip-161-039-hmc.md) | 位置/阻抗/力位混合的异构元控制 |
| WoCoCo | [paper-loco-manip-161-116-wococo](../entities/paper-loco-manip-161-116-wococo.md) | 顺序接触分阶段全身控制 |
| GentleHumanoid | [paper-gentlehumanoid](../entities/paper-gentlehumanoid.md) | 上肢柔顺接入全身跟踪 |
| CHIP | [paper-hrl-stack-36-chip](../entities/paper-hrl-stack-36-chip.md) | 事后扰动学习自适应柔顺 |
| HOIST | [paper-motion-cerebellum-hoist](../entities/paper-motion-cerebellum-hoist.md) | 悬挂负载摆动；欠驱动间接全身控制 |
| Thor | [paper-hrl-stack-42-thor](../entities/paper-hrl-stack-42-thor.md) | 强接触环境受力后全身反应 |

## 工程实践与策展判断

- **FALCON / HMC：** 力自适应与 **控制模式切换** 偏工程、贴近真机接触。
- **WoCoCo：** 与 OmniContact 接触流共享 **接触有阶段、有切换** 的问题意识。
- **GentleHumanoid / CHIP：** 过硬位置跟踪易把接触变成 **冲击**。
- **HOIST / Thor：** 补 **接触建立后继续与世界交换力** 的能力。

## 架构与路线图

```mermaid
flowchart LR
    CH["接触后真机挑战 (手部力变 / 脚下支撑变 / 物体位姿变)"]
    M1["力自适应与异构模式切换 (FALCON 3D 力课程 / HMC 位置-阻抗-力位混合)"]
    M2["顺序接触分阶段切换 (WoCoCo)"]
    M3["自适应柔顺防冲击 (GentleHumanoid 上肢柔顺 / CHIP 事后扰动学习)"]
    M4["负载摆动与强接触全身反应 (HOIST 欠驱动间接控制 / Thor 受力后全身反应)"]
    OUT["接触建立后持续稳住与力交换能力"]

    CH --> M1
    CH --> M2
    CH --> M3
    CH --> M4
    M1 --> OUT
    M2 --> OUT
    M3 --> OUT
    M4 --> OUT
```

## 局限

- 本页按专题五段链路梳理接触后稳定路线，具体每篇工作的定量指标、传感器约束与代码开放度须回到各自实体页与对应原论文核对。

## 关联页面

- [GentleHumanoid 方法页](../entities/paper-gentlehumanoid.md)
- [阻抗控制](../concepts/impedance-control.md)
- [力位混合控制](../concepts/hybrid-force-position-control.md)
- [运动小脑 · I 柔顺接触](./motion-cerebellum-category-09-compliance-contact.md)
- [LAC](../entities/paper-lac.md) — 接触后用独立角刚度稳住拧腕/托物；对照 GentleHumanoid 线柔顺

## 参考来源

- [wechat_embodied_ai_lab_loco_manip_contact_survey.md](../../sources/blogs/wechat_embodied_ai_lab_loco_manip_contact_survey.md)

## 推荐继续阅读

- [触觉阻抗控制](../methods/tactile-impedance-control.md)
- [接触力控制带宽](../concepts/contact-force-loop-bandwidth.md)

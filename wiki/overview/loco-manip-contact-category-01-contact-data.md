---
type: overview
tags: [loco-manipulation, contact-rich, category-hub, survey, data-pipeline]
status: complete
updated: 2026-12-10
summary: "Loco-Manip 接触专题 · 01 接触数据（8 篇）— 带物体状态、场景约束、接触时序与本体可执行性的交互数据从哪来？"
original: ../../sources/papers/humanoid_rl_stack_05_humanx_toward_agile_and_generalizable_humanoid_i.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_loco_manip_contact_survey.md
  - ../../sources/papers/humanoid_rl_stack_05_humanx_toward_agile_and_generalizable_humanoid_i.md
related:
  - ./loco-manip-contact-technology-map.md
  - ./loco-manip-contact-category-02-contact-representation.md
  - ../concepts/motion-retargeting.md
  - ../tasks/loco-manipulation.md
---

# Loco-Manip 接触分类 01：接触数据从哪来

> **分类页**：对应 [具身智能研究室 · Loco-Manip 接触专题](https://mp.weixin.qq.com/s/UjShbwl8p1h9ukymfiRNaw) 的 **01 接触数据** 段；总地图见 [接触五段链路技术地图](./loco-manip-contact-technology-map.md)。

## 一句话定义

**Loco-Manip 接触分类 01：接触数据从哪来**：Loco-Manip 接触专题 · 01 接触数据（8 篇）— 带物体状态、场景约束、接触时序与本体可执行性的交互数据从哪来？

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HOI | Human-Object Interaction | 人-物交互，含接触与物体运动 |
| Retarget | Motion Retargeting | 将人体/异源运动映射到机器人关节空间 |
| UMI | Universal Manipulation Interface | 轻量遥操作/示范接口范式（HumanoidUMI 借名） |
| Ego-Exo | Egocentric + Exocentric | 第一视角与外视角联合采集 |

## 为什么重要

- **研究与工程定位：** Loco-Manip 接触专题 · 01 接触数据（8 篇）— 带物体状态、场景约束、接触时序与本体可执行性的交互数据从哪来？
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

Loco-Manip 接触专题 · 01 接触数据（8 篇）— 带物体状态、场景约束、接触时序与本体可执行性的交互数据从哪来？

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 核心问题

**策略能学到什么，取决于数据里有没有真实的接触结构。** 普通动作数量再多，若只剩人体姿态而无物体状态、场景约束、接触时序与本体可执行性，策略很难凭空学出稳定接触。

## 本组工作（8 篇）

| 工作 | Wiki 实体（复用） | 文内角色 |
|------|-------------------|----------|
| OmniRetarget | [paper-loco-manip-161-114-omniretarget](../entities/paper-hrl-stack-03-omniretarget.md) | 重定向时保持脚底支撑、手物接触与场景约束 |
| HumanX | [paper-loco-manip-161-112-humanx](../entities/paper-hrl-stack-05-humanx.md) | 人类视频 → 可学习人形交互技能 |
| HDMI | [paper-hrl-stack-06-hdmi](../entities/paper-hrl-stack-06-hdmi.md) | RGB 视频恢复人-物轨迹 |
| SUGAR | [paper-loco-manip-161-076-sugar](../entities/paper-loco-manip-161-076-sugar.md) | 运动轨迹与接触先验 → 技能优化与蒸馏 |
| Human-as-Humanoid | [paper-human-as-humanoid](../entities/paper-human-as-humanoid.md) | Ego-Exo 人类视频 → 人形动作标签 |
| HumanoidUMI | [paper-humanoidumi](../entities/paper-humanoidumi.md) | 轻量跨本体示范 → 全身控制器 |
| HumanoidMimicGen | [paper-humanoidmimicgen](../entities/paper-humanoidmimicgen.md) | 全身规划合成 loco-manip 示范 |
| VLK | [paper-vlk-synthetic-loco-manipulation](../entities/paper-vlk-synthetic-loco-manipulation.md) | 重建场景中合成视觉-语言-运动三元组 |

## 策展判断

- **共同难题：** 视频里有丰富接触，却没有天然的机器人动作标签。
- **Human-as-Humanoid / HumanoidUMI：** 降低采集成本，也把 **跨本体误差** 带入控制链路。
- **HumanoidMimicGen / VLK：** 偏 **数据制造**——规划或重建场景批量产出可训练轨迹。
- **HumanX 开源更新（2026-11-18 核对）：** 官方仓库 `wyhuai/humanx` 已公开 XGen 编辑器、HOI 数据转换与 XMimic Isaac Gym 仿真训练/评测入口（许可为 `Apache-2.0 WITH Commons-Clause`，开源范围以仿真侧为主，不含完整 ROS/Unitree 真机控制与 Sim2Real 标定链）；arXiv v2 统计为 9 项技能（NEP 5 / MoCap 4），官网摘要口径为 10 项。

## 架构与路线图

```mermaid
flowchart LR
    REQ["接触数据关键要素 (物体状态 / 场景约束 / 接触时序 / 本体可执行性)"]
    VID["人类视频与重定向路线 (OmniRetarget / HumanX / HDMI / SUGAR / Human-as-Humanoid)"]
    UMI["轻量跨本体示范路线 (HumanoidUMI)"]
    SYN["规划与场景合成路线 (HumanoidMimicGen / VLK)"]
    OUT["带真实接触结构的可训练交互数据"]

    VID --> OUT
    UMI --> OUT
    SYN --> OUT
    OUT -.->|"校验对齐"| REQ
```

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [接触表示](./loco-manip-contact-category-02-contact-representation.md)
- [运动重定向](../concepts/motion-retargeting.md)
- [161 篇 · 05 人类视频](./loco-manip-161-category-05-mocap-human-video.md)

## 参考来源

- [wechat_embodied_ai_lab_loco_manip_contact_survey.md](../../sources/blogs/wechat_embodied_ai_lab_loco_manip_contact_survey.md)
- [HumanX v2 原文核对与开源仓库更新（arXiv:2602.02473v2）](../../sources/papers/humanoid_rl_stack_05_humanx_toward_agile_and_generalizable_humanoid_i.md) — `wyhuai/humanx` 仿真范围开源与许可核查（2026-11-18）

## 推荐继续阅读

- [OmniRetarget 数据集](../entities/omniretarget-dataset.md)
- [Loco-Manip 8 篇 · 第一视角数据](./loco-manip-category-01-egocentric-data.md)

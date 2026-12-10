---
type: overview
tags: [motion-retargeting, humanoid, mocap, trajectory-optimization]
status: complete
updated: 2026-12-10
summary: "按运动学接口、批量处理、交互接触、动力学精炼索引 17 项工作，保留各篇论文和项目的独立详情。"
original:
  - ../../sources/blogs/wechat_embodied_lab_retargeting_2026_h2.md
sources:
  - ../../sources/blogs/wechat_embodied_lab_retargeting_2026_h2.md
---

# 2026 下半年动作重定向选型｜Motion Retargeting Landscape, H2 2026

## 一句话定义

从要保留的运动属性入手挑工具，再按目标本体验收。本文是[动作重定向知识链](./hub-motion-retargeting.md)的工程索引，不做跨口径排名。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IK | Inverse Kinematics | 从关键点/末端反求关节 |
| HOI | Human–Object Interaction | 人体或机器人与物体交互 |
| WBT | Whole-Body Tracking | 跟踪多关节参考 |
| SQP | Sequential Quadratic Programming | 序列二次规划 |

## 为什么重要

同一条示范的接触、时序和动力学可能要求不同的求解器。固定验收口径才能排除看起来像、但跟不上或完成不了任务的参考。

## 核心原理与验收流程

```mermaid
flowchart LR
    N0["源动作和本体模型"]
    N1["挑选映射与接触约束"]
    N2["导出可检查的轨迹"]
    N3["几何与动力学验收"]
    N4["仿真跟踪与实机复验"]
    N0 --> N1 --> N2 --> N3 --> N4
```

1. 先固定坐标系、关节顺序、四元数和采样率，用短片检查左右及时间对齐。
2. 批量时用实际约束设置测吞吐，并另统计穿透、脚滑、自碰和失败段。逐帧 IK、并行批处理和整段优化不能按裸帧率排名。
3. 固定物体、联动物体和更换物体是不同问题。对交换物体，不只问接触点多近，还问有无承托或推拉功能。
4. 检验驱动限制和跟踪误差。带辅助力的回放及单个真实演示都不是部署成功率。

## 17 项独立详情

### 动捕与遥操

| 论文或项目 | 先查什么 |
|---|---|
| [FRAX](../entities/frax.md) | 差分 IK 及源坐标约定 |
| [HoloRetarget](../entities/paper-holomotion-1-5.md) | 该报告中的数据和在线重定向模块，逆解耗时不是传感器到电机延迟 |
| [SOMA Retargeter](../entities/soma-retargeter.md) | SOMA BVH 到关节 CSV，检查浮动基座与关节顺序 |
| [RIMKit / CoRe](../entities/paper-core.md) | 运动学映射后的接触和碰撞精炼，17 个配置不是 17 种实机验证 |

### 整库转换

| 论文或项目 | 先查什么 |
|---|---|
| [EMR](../entities/paper-emr-motion-retargeting.md) | 联合接触和碰撞，区分手部、移动与全身 HOI 输入 |
| [FRDV](../entities/paper-fast-motion-retargeting-pipeline-humanoid.md) | 逐帧热启动、跨片段并行，开启约束后重新计吞吐 |
| [roto](../entities/roto-motion-retargeting.md) | 全片段求解，查看速度、加加速度和约束余量 |

### 交互接触

| 论文或项目 | 先查什么 |
|---|---|
| [UMR](../entities/paper-umr-unified-motion-retargeting.md) | 稠密体表对应，检查新本体对应点 |
| [HOI-Retarget](../entities/paper-hoi-retarget.md) | 固定物体轨迹，围绕物体系锚点维持接触 |
| [PriMoRetarget](../entities/paper-primoretarget.md) | 优先级和零空间先保关键接触 |
| [STR](../entities/paper-str-spatiotemporal-retargeting.md) | 按关键帧与关节链分配优化预算 |
| [OTRetarget](../entities/paper-otretarget.md) | 联合机器人和物体位姿，允许变更物体轨迹 |
| [BeyondContact（功能迁移）](../entities/paper-beyondcontact-function-aware-hoi.md) | 更换物体后按用途重绑接触，不是同名气流操作论文 |

### 动力学精炼

| 论文或项目 | 先查什么 |
|---|---|
| [DTMR](../entities/paper-dense-temporal-motion-retargeting.md) | 联合控制目标与相位增量，检验起落时序 |
| [SPIDER](../methods/spider-physics-informed-dexterous-retargeting.md) | 物理采样，另查接触和辅助作用 |
| [Shooting for Contact / DSMS](../entities/paper-shooting-for-contact.md) | 分段推演并约束状态连续，适合多点接触 |
| [blinkReactor](../entities/blinkreactor.md) | 双层优化并回放，筛查残余辅助力 |

## 工程实践

先跑同一条参考。 若关节对不上，先修本体绑定；若关键接触丢失，选按任务保接触的方法；若只在加速或落地时失稳，再看动力学精炼。

## 局限

本文整理选型而不重新跑各项目。硬件、并行度、约束开启条件、接触指标的分母和实机试次数要在原始工程里核对。

## 关联页面

- [动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)
- [动作重定向知识链](./hub-motion-retargeting.md)

## 继续阅读

- [全身跟踪流程](../concepts/whole-body-tracking-pipeline.md)

## 参考来源

- [具身智能研究室综述与作者原文](../../sources/blogs/wechat_embodied_lab_retargeting_2026_h2.md)
- 表中链接回到各自论文、公开实现或现有方法详情。

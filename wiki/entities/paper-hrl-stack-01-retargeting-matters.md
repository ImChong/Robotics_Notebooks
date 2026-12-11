---
type: entity
tags: [paper, humanoid, rl, motion-control, body-system-stack, stanford]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "GMR 的核心命题很直接：**retargeting matters**。论文指出，humanoid motion tracking policies 依赖人类动作重定向，但人和机器人之间存在 **embodiment gap**。重定向阶段留下的脚滑、不可行姿态、起始姿态不合理等问题，会直接影响后面的 **RL 控制器**。"
original: ../../sources/papers/humanoid_rl_stack_01_retargeting_matters_general_motion_retargeting_f.md
sources:
  - ../../sources/papers/humanoid_rl_stack_01_retargeting_matters_general_motion_retargeting_f.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-03-data-pipeline.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../methods/motion-retargeting-gmr.md
---

# Retargeting Matters

**Retargeting Matters** 收录于 [具身智能研究室 · 42 篇 humanoid RL 运动控制长文](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA) **第 01/42** 篇，归类为 **01 数据 · 重定向 · 遥操作**。

> **方法深读：** [motion-retargeting-gmr](../methods/motion-retargeting-gmr.md) — GMR 工具页（覆盖本文与后续工作）；论文实体以本页为 canonical，保留 survey 坐标与交叉引用。

## 一句话定义

GMR 的核心命题很直接：**retargeting matters**。论文指出，humanoid motion tracking policies 依赖人类动作重定向，但人和机器人之间存在 **embodiment gap**。重定向阶段留下的脚滑、不可行姿态、起始姿态不合理等问题，会直接影响后面的 **RL 控制器**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GMR | General Motion Retargeting | 把人体/视频动作重定向为机器人可执行参考 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Retargeting | Motion Retargeting | 将人体/动物动作映射到目标机器人骨架 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 在 [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md) 中属于 **01 数据 · 重定向 · 遥操作**（#01/42）。
- GMR 的核心命题很直接：**retargeting matters**。论文指出，humanoid motion tracking policies 依赖人类动作重定向，但人和机器人之间存在 **embodiment gap**。重定向阶段留下的脚滑、不可行姿态、起始姿态不合理等问题，会直接影响后面的 **RL 控制器**。
- 这篇论文的价值在于，它没有把 retargeting 当成 **“训练前处理一下数据”** 的小步骤，而是系统评估了 **重定向质量对 motion tracking policy 的影响**。
- 论文比较了 GMR、PHC、ProtoMotions、Unitree 官方重定向等方法，并通过用户研究和 sim2sim 成功率说明：一个重定向结果既要接近源动作，又要适合训练控制器。

## 核心机制（归纳）

### 1）策展导读要点

GMR 的核心命题很直接：**retargeting matters**。论文指出，humanoid motion tracking policies 依赖人类动作重定向，但人和机器人之间存在 **embodiment gap**。重定向阶段留下的脚滑、不可行姿态、起始姿态不合理等问题，会直接影响后面的 **RL 控制器**。

### 2）策展导读要点

这篇论文的价值在于，它没有把 retargeting 当成 **“训练前处理一下数据”** 的小步骤，而是系统评估了 **重定向质量对 motion tracking policy 的影响**。

### 3）策展导读要点

论文比较了 GMR、PHC、ProtoMotions、Unitree 官方重定向等方法，并通过用户研究和 sim2sim 成功率说明：一个重定向结果既要接近源动作，又要适合训练控制器。

### 4）策展导读要点

如果参考轨迹本身物理上很糟，策略会陷入两难：严格跟踪会摔，保持稳定又会偏离参考。最后得到的控制器可能既不像人，也不够稳。

### 方法流程图

```mermaid
flowchart LR
    A["人体动作源数据"] --> B["运动重定向 (如 GMR / PHC / ProtoMotions)"]
    B --> C["物理可行性与伪影检查 (脚滑/姿态/初始帧)"]
    C --> D["训练下游 RL 运动跟踪控制器"]
    D --> E["用户研究与 Sim2Sim 成功率联合评估"]
```

## 工程实践

- 在训练 RL motion tracking 策略前，应先对重定向输出做脚滑、关节限位与初始姿态可行性检查；方法实现见 [motion-retargeting-gmr](../methods/motion-retargeting-gmr.md)。

### 源码运行时序图

官方仓库 `YanjieZe/GMR` 包含可执行模块与脚本入口 `general_motion_retargeting/optitrack_vendor/NatNetClient.py`、`scripts/bvh_to_robot.py` 与 `scripts/smpl_to_smplx.py`（检出符号 `convert_smpl_to_smplx, process_directory`）。

```mermaid
sequenceDiagram
    autonumber
    participant ENT as general_motion_retargeting/optitrack_vendor/NatN
    participant COR as scripts/bvh_to_robot.py
    participant MOD as scripts/smpl_to_smplx.py
    participant OUT as general_motion_retargeting
    ENT->>COR: Load config & launch pipeline via convert_smpl_to_smplx
    COR->>MOD: Execute core step with process_directory
    MOD-->>COR: Return intermediate state and predictions
    COR->>OUT: Emit outputs, metrics, or artifacts
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 01/42 |
| 系统栈层 | 01 数据 · 重定向 · 遥操作 |
| 机构 | 斯坦福大学 |
| 出处 | curated |
| 链接 | <https://jaraujo98.github.io/retargeting\_matters/> |

## 对比

| 路线 | 处理方式 | 主要取舍 |
|---|---|---|
| 直接复用人体动作 | 将人体运动映射为机器人参考 | 人机骨长、关节约束与接触差异可能导致脚滑和不可行姿态 |
| General Motion Retargeting（GMR） | 先解决本体差异，再向运动跟踪策略提供机器人可行参考 | 强调数据预处理质量对后续 RL 跟踪性能的上限影响 |
| 下游 RL 追踪器 | 学习稳定执行给定参考 | 能补偿部分动力学误差，但不能自动修复所有重定向标签缺陷 |

这是重定向层与控制层的功能比较，不是对未列明基线的量化优劣宣称；见 [原项目](https://jaraujo98.github.io/retargeting_matters/) 和 [归档](../../sources/papers/humanoid_rl_stack_01_retargeting_matters_general_motion_retargeting_f.md)。

## 结论

**这篇的主张是把 retargeting 从「训练前处理一下数据」升格为独立研究对象：参考轨迹的物理可行性，往往在 RL 开始之前就决定了 motion tracking 策略的上限。**

- 论证落在 **失败机制** 上：脚滑、不可行姿态、起始姿态不合理会把策略逼进两难——严格跟踪会摔、保持稳定又会偏离参考，最终控制器 **既不像人也不够稳**。
- 评价标准是 **双目标** 而非单一相似度：重定向结果既要接近源动作，又要适合训练控制器；论文用 **用户研究 + sim2sim 成功率** 同时衡量这两面。
- 比较面覆盖 GMR、PHC、ProtoMotions 与 Unitree 官方重定向，把 embodiment gap 的处理差异变成可对照的工程选型。
- 边界：本页为策展编译，量化 benchmark 与消融以原文 / 项目页为准；方法层细节见 [motion-retargeting-gmr](../methods/motion-retargeting-gmr.md)。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 常见误区与局限

1. 重定向/遥操作不是「训练前脚本」——参考质量上限往往 **早于** RL 策略决定。

## 局限

- 本页为策展编译，量化 benchmark 与消融细节需以原文与项目页为准。

## 关联页面

- 总框架：[humanoid-rl-motion-control-body-system-stack.md](../overview/humanoid-rl-motion-control-body-system-stack.md)
- AMP 姊妹篇：[humanoid-amp-motion-prior-survey.md](../overview/humanoid-amp-motion-prior-survey.md)
- 原始 source：[humanoid_rl_stack_01_retargeting_matters_general_motion_retargeting_f.md](../../sources/papers/humanoid_rl_stack_01_retargeting_matters_general_motion_retargeting_f.md)

## 参考来源

- [humanoid_rl_stack_01_retargeting_matters_general_motion_retargeting_f.md](../../sources/papers/humanoid_rl_stack_01_retargeting_matters_general_motion_retargeting_f.md) — 42 篇栈策展摘录
- [humanoid_rl_stack_42_catalog.md](../../sources/papers/humanoid_rl_stack_42_catalog.md) — 总表
- [wechat_embodied_ai_lab_humanoid_rl_motion_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md) — 微信公众号编译导读
- 原始抓取：[wechat_humanoid_rl_42_survey_2026-05-26.md](../../sources/raw/wechat_humanoid_rl_42_survey_2026-05-26.md)
- [motion_cerebellum_64_catalog](../../sources/papers/motion_cerebellum_64_catalog.md)
- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)

## 推荐继续阅读

- [机器人论文阅读笔记：Retargeting Matters](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/02_Motion_Retargeting/Retargeting_Matters__General_Motion_Retargeting_for_Humanoid_Motion_Tracking/Retargeting_Matters__General_Motion_Retargeting_for_Humanoid_Motion_Tracking.html)
- [42 篇 RL 运动控制（微信公众号）](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA)
- [19 篇 AMP 运动先验姊妹篇](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w)

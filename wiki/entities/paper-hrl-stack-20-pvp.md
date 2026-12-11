---
type: entity
tags: [paper, humanoid, rl, motion-control, body-system-stack, ningbo-eastern, polyu, limx, ustc]
status: complete
updated: 2026-12-10
venue: "project"
code: "https://github.com/myismyname/SRL4Humanoid"
summary: "PvP 的全称是 Proprioceptive-Privileged Contrastive Representations。它关注的是 whole-body control 中的样本效率和部分可观测问题。"
original: ../../sources/papers/humanoid_rl_stack_20_pvp_data_efficient_humanoid_robot_learning_with.md
sources:
  - ../../sources/papers/humanoid_rl_stack_20_pvp_data_efficient_humanoid_robot_learning_with.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md
related:
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/humanoid-amp-motion-prior-survey.md
---

# PvP

**PvP** 收录于 [具身智能研究室 · 42 篇 humanoid RL 运动控制长文](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA) **第 20/42** 篇，归类为 **02 参考跟踪 · 通用控制**。

## 一句话定义

PvP 的全称是 Proprioceptive-Privileged Contrastive Representations。它关注的是 whole-body control 中的样本效率和部分可观测问题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 在 [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md) 中属于 **02 参考跟踪 · 通用控制**（#20/42）。
- PvP 的全称是 Proprioceptive-Privileged Contrastive Representations。它关注的是 whole-body control 中的样本效率和部分可观测问题。
- 真实机器人部署时能用的通常是 proprioception，例如关节角、关节速度、IMU、历史动作等；但仿真训练时可以获得更完整的 privileged states，例如身体速度、接触状态、地形信息等。PvP 试图利用二者之间的互补关系，通过对比学习得到紧凑、任务相关的 latent representation。
- 这篇论文不一定像跑酷、开门那样有很强的视频冲击力，但它解决的是很多控制器的基础问题：**怎么把训练时看得到、部署时看不到的信息，变成部署时仍然有用的表征。**

## 核心机制（归纳）

### 1）策展导读要点

PvP 的全称是 Proprioceptive-Privileged Contrastive Representations。它关注的是 whole-body control 中的样本效率和部分可观测问题。

### 2）策展导读要点

真实机器人部署时能用的通常是 proprioception，例如关节角、关节速度、IMU、历史动作等；但仿真训练时可以获得更完整的 privileged states，例如身体速度、接触状态、地形信息等。PvP 试图利用二者之间的互补关系，通过对比学习得到紧凑、任务相关的 latent representation。

### 3）策展导读要点

这篇论文不一定像跑酷、开门那样有很强的视频冲击力，但它解决的是很多控制器的基础问题：**怎么把训练时看得到、部署时看不到的信息，变成部署时仍然有用的表征。**

### 4）策展导读要点

我的判断**这种 proprioceptive-privileged 表示学习会越来越常见，因为它正好连接了仿真训练和真实部署之间的信息落差。**

### 方法流程图

```mermaid
flowchart LR
    P["本体感受观测 (关节角/关节速度/IMU/历史动作)"] --> CL["对比学习对齐 (PvP 表征模块)"]
    S["仿真特权状态 (身体速度/接触状态/地形信息)"] --> CL
    CL --> L["紧凑任务相关 Latent 表征"]
    L --> WBC["全身控制策略 (部署侧仅用本体感受)"]
```

## 工程实践

### 源码运行时序图

官方仓库 `myismyname/SRL4Humanoid` 提供仿真训练与策略运行入口 `rsl_rl_lib/rsl_rl/runners/on_policy_runner.py`、`run.sh` 与模块 `scripts/rsl_rl/train.py`（检出类/函数 `OnPolicyRunner, format_value, export_deploy_cfg`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as rsl_rl_lib/rsl_rl/runners/on_policy_runner.py
    participant ENV as run.sh
    participant POL as scripts/rsl_rl/train.py
    participant SIM as torch
    CLI->>ENV: Parse args & initialize environment via format_value
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via OnPolicyRunner and log rollout/checkpoint
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 20/42 |
| 系统栈层 | 02 参考跟踪 · 通用控制 |
| 机构 | 香港理工大学；逐际动力；宁波东方理工大学；中科大；ZJU-UIUC；ZGCA |
| 出处 | project |
| 链接 | <https://github.com/myismyname/SRL4Humanoid> |

## 结论

**PvP 处理的不是「控制器不够强」，而是仿真与真机之间的信息落差：把训练时看得到、部署时看不到的 privileged 状态，压成部署时仍然有用的表征。**

- 机制是用 **对比学习** 桥接两类观测：部署侧只有 proprioception（关节角、关节速度、IMU、历史动作），仿真侧还有身体速度、接触状态、地形信息等 privileged states，二者的互补关系被压成 **紧凑、任务相关的 latent**。
- 它瞄准的是 whole-body control 的 **样本效率与部分可观测** 这类基础问题——视频冲击力不如跑酷/开门，但复用面更宽，因此这类表示学习大概率会越来越常见。
- 边界：motion tracking 类工作所说的泛化常指 **参考分布内**，换数据源或接触条件仍可能崩塌。
- 本页为策展编译，量化 benchmark、消融与实机指标以原文 / 项目页为准（代码见 SRL4Humanoid 仓库）。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [humanoid-rl-motion-control-body-system-stack](../overview/humanoid-rl-motion-control-body-system-stack.md)、[humanoid-amp-motion-prior-survey](../overview/humanoid-amp-motion-prior-survey.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. Motion tracking 论文的泛化常指 **参考分布内**；换数据源或接触条件仍可能崩塌。

## 关联页面

- 总框架：[humanoid-rl-motion-control-body-system-stack.md](../overview/humanoid-rl-motion-control-body-system-stack.md)
- AMP 姊妹篇：[humanoid-amp-motion-prior-survey.md](../overview/humanoid-amp-motion-prior-survey.md)
- 原始 source：[humanoid_rl_stack_20_pvp_data_efficient_humanoid_robot_learning_with.md](../../sources/papers/humanoid_rl_stack_20_pvp_data_efficient_humanoid_robot_learning_with.md)
- [Teacher-Student 与 DAgger 训练](../methods/teacher-student-dagger-training.md)：均聚焦解决仿真特权信息与真机本体感受观测之间的信息落差，PvP 以对比表征对齐替代传统的显式教师–学生行为蒸馏。
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：PvP 面向人形机器人全身控制强化学习中的样本效率与部分可观测表征学习问题。

## 参考来源

- [humanoid_rl_stack_20_pvp_data_efficient_humanoid_robot_learning_with.md](../../sources/papers/humanoid_rl_stack_20_pvp_data_efficient_humanoid_robot_learning_with.md) — 42 篇栈策展摘录
- [humanoid_rl_stack_42_catalog.md](../../sources/papers/humanoid_rl_stack_42_catalog.md) — 总表
- [wechat_embodied_ai_lab_humanoid_rl_motion_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md) — 微信公众号编译导读
- 原始抓取：[wechat_humanoid_rl_42_survey_2026-05-26.md](../../sources/raw/wechat_humanoid_rl_42_survey_2026-05-26.md)

## 推荐继续阅读

- [机器人论文阅读笔记：PvP](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/PvP__Data-Efficient_Humanoid_Robot_Learning_with_Proprioceptive-Privileged_Contrastive/PvP__Data-Efficient_Humanoid_Robot_Learning_with_Proprioceptive-Privileged_Contrastive.html)
- [42 篇 RL 运动控制（微信公众号）](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA)
- [19 篇 AMP 运动先验姊妹篇](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w)

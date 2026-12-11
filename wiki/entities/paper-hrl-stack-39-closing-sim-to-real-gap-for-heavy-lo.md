---
type: entity
tags: [paper, humanoid, rl, motion-control, body-system-stack, lumos, teleai, sjtu, zju]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "HALO 解决 heavy-loaded humanoid agile motion skills。真实机器人执行任务时经常会携带未知负载，而负载会改变机器人动力学。一个空载时表现很好的策略，拿重物后可能直接失效。"
original: ../../sources/papers/humanoid_rl_stack_39_closing_sim_to_real_gap_for_heavy_loaded_humanoi.md
sources:
  - ../../sources/papers/humanoid_rl_stack_39_closing_sim_to_real_gap_for_heavy_loaded_humanoi.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-08-real-tasks.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/humanoid-amp-motion-prior-survey.md
---

# Closing Sim-to-Real Gap for Heavy-loaded Humanoid Agile Motion Skills via Differentiable Simulation

**Closing Sim-to-Real Gap for Heavy-loaded Humanoid Agile Motion Skills via Differentiable Simulation** 收录于 [具身智能研究室 · 42 篇 humanoid RL 运动控制长文](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA) **第 39/42** 篇，归类为 **05 接触 · 柔顺 · 安全恢复**。

## 一句话定义

HALO 解决 heavy-loaded humanoid agile motion skills。真实机器人执行任务时经常会携带未知负载，而负载会改变机器人动力学。一个空载时表现很好的策略，拿重物后可能直接失效。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 在 [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md) 中属于 **05 接触 · 柔顺 · 安全恢复**（#39/42）。
- HALO 解决 heavy-loaded humanoid agile motion skills。真实机器人执行任务时经常会携带未知负载，而负载会改变机器人动力学。一个空载时表现很好的策略，拿重物后可能直接失效。
- HALO 用 differentiable simulation 做两阶段系统辨识。第一阶段校准名义机器人模型，减少固有 sim-to-real 差异；第二阶段识别 payload mass distribution，处理带负载后的动力学变化。
- 论文的实验包括真实机器人上的高动态动作和负载情况。它强调，通过显式减少结构化模型误差，可以让 RL 策略在重载条件下更稳定地零样本迁移。

## 核心机制（归纳）

### 1）策展导读要点

HALO 解决 heavy-loaded humanoid agile motion skills。真实机器人执行任务时经常会携带未知负载，而负载会改变机器人动力学。一个空载时表现很好的策略，拿重物后可能直接失效。

### 2）策展导读要点

HALO 用 differentiable simulation 做两阶段系统辨识。第一阶段校准名义机器人模型，减少固有 sim-to-real 差异；第二阶段识别 payload mass distribution，处理带负载后的动力学变化。

### 3）策展导读要点

论文的实验包括真实机器人上的高动态动作和负载情况。它强调，通过显式减少结构化模型误差，可以让 RL 策略在重载条件下更稳定地零样本迁移。

### 4）策展导读要点

我的判断**人形机器人一旦进入搬运和工具使用场景，空载控制器就不够了，负载辨识会成为基础能力。**

### 方法流程图

```mermaid
flowchart LR
    D["可微仿真环境 (Differentiable Simulation)"] --> S1["第一阶段系统辨识 (校准名义机器人模型)"]
    S1 --> G1["减少固有 Sim-to-Real 差异"]
    G1 --> S2["第二阶段系统辨识 (识别 Payload Mass Distribution)"]
    S2 --> RL["重载 RL 策略训练与零样本真机迁移"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 39/42 |
| 系统栈层 | 05 接触 · 柔顺 · 安全恢复 |
| 机构 | 浙江大学；中国电信 TeleAI；上海交通大学；Lumos Robotics |
| 出处 | curated |
| 链接 | <https://mwondering.github.io/halo-humanoid/> |

## 结论

**HALO 把重载 sim-to-real 当成建模问题而不是随机化问题：不是靠更强的域随机化糊平负载带来的动力学变化，而是用可微仿真把这部分结构化模型误差显式辨识出来。**

- 真正起作用的是两阶段系统辨识：第一阶段校准名义机器人模型、压掉固有 sim-to-real 差异，第二阶段识别 payload mass distribution、处理带负载后的动力学变化。
- 收益的落点是**重载条件下的零样本迁移稳定性**，而不是空载敏捷性本身——空载表现好的策略拿重物后失效，才是它要解决的场景。
- 本页归在 **05 接触 · 柔顺 · 安全恢复**：这类策略要在接触丰富与长期稳定之间折中，只看单帧姿态会误判成败。
- 本页是策展编译加机制归纳，量化 benchmark、消融与实机指标以原文 PDF / 项目页为准。
- 延伸判断：人形一旦进入搬运与工具使用场景，空载控制器就不够用，负载辨识会从可选项变成基础能力。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [humanoid-motion-cerebellum-technology-map](../overview/humanoid-motion-cerebellum-technology-map.md)、[motion-cerebellum-category-08-real-tasks](../overview/motion-cerebellum-category-08-real-tasks.md)、[humanoid-rl-motion-control-body-system-stack](../overview/humanoid-rl-motion-control-body-system-stack.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 柔顺/恢复策略要在 **接触丰富** 与 **长期稳定** 间折中，不能只看单帧姿态。

## 关联页面

- 总框架：[humanoid-rl-motion-control-body-system-stack.md](../overview/humanoid-rl-motion-control-body-system-stack.md)
- AMP 姊妹篇：[humanoid-amp-motion-prior-survey.md](../overview/humanoid-amp-motion-prior-survey.md)
- 原始 source：[humanoid_rl_stack_39_closing_sim_to_real_gap_for_heavy_loaded_humanoi.md](../../sources/papers/humanoid_rl_stack_39_closing_sim_to_real_gap_for_heavy_loaded_humanoi.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：HALO 通过两阶段可微仿真系统辨识校准名义模型与负载动力学参数，提升重载人形技能的零样本真机迁移稳定性。
- [Loco-Manipulation (移动操作)](../tasks/loco-manipulation.md)：重载条件下的搬运与工具使用需要机器人在携带未知负载时维持全身移动与操作的动力学稳定。

## 参考来源

- [humanoid_rl_stack_39_closing_sim_to_real_gap_for_heavy_loaded_humanoi.md](../../sources/papers/humanoid_rl_stack_39_closing_sim_to_real_gap_for_heavy_loaded_humanoi.md) — 42 篇栈策展摘录
- [humanoid_rl_stack_42_catalog.md](../../sources/papers/humanoid_rl_stack_42_catalog.md) — 总表
- [wechat_embodied_ai_lab_humanoid_rl_motion_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md) — 微信公众号编译导读
- 原始抓取：[wechat_humanoid_rl_42_survey_2026-05-26.md](../../sources/raw/wechat_humanoid_rl_42_survey_2026-05-26.md)
- [motion_cerebellum_64_catalog](../../sources/papers/motion_cerebellum_64_catalog.md)
- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)

## 推荐继续阅读

- [42 篇 RL 运动控制（微信公众号）](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA)
- [19 篇 AMP 运动先验姊妹篇](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w)

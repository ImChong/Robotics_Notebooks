---
type: method
tags:
  - reinforcement-learning
  - hrl
  - hierarchical
  - long-horizon
status: complete
updated: 2026-12-31
summary: "移动-抓取-放置等长流程任务的层次化 RL。"
related:
  - ../overview/robot-control-paradigm-rl-intelligent-control.md
  - ./reinforcement-learning.md
  - ../concepts/curriculum-learning.md
  - ../entities/paper-aware-wheeled-legged-reflexive-evasion.md
  - ../entities/paper-notebook-skillmimic-learning-basketball-interaction-skill.md
sources:
  - ../../sources/papers/vadar.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
  - ../../sources/papers/aware_arxiv_2604_23761.md
original: ../../sources/papers/aware_arxiv_2604_23761.md
---

# Hierarchical Reinforcement Learning（分层强化学习，HRL）

HRL：上层策略拆分子任务/选项，下层策略执行具体运动，缓解长时程信用分配与探索难题。

## 一句话定义

> HRL：上层策略拆分子任务/选项，下层策略执行具体运动，缓解长时程信用分配与探索难题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HRL | Hierarchical Reinforcement Learning | 分层强化学习 |
| Option | Temporal Option | 时间抽象子策略 |
| Manager | Manager Policy | 上层任务分配 |

## 为什么重要

复杂操作任务纯扁平 RL 难收敛，HRL 提供 **时间抽象**。

## 核心原理

上层 $\pi_{high}(o|s)$ 选 option $o$，下层 $\pi_{low}(a|s,o)$ 执行；Option-Critic 端到端训选项。

```mermaid
flowchart TD
  S["当前状态 s"] --> H["上层管理器 pi_high(o | s)<br/>(低频挑选时间抽象 option / 子目标)"]
  H -->|"目标 / 模态 o"| L["下层子策略 pi_low(a | s, o)<br/>(高频输出控制动作 a)"]
  S --> L
  L --> E["物理环境与子目标进度奖励"]
  E --> S
```

## 工程实践

人形 loco-manip 分「行走/操作」层；分层 PPO；子目标奖励塑形。

**轮足高动态避障实例：** [AWARE](../entities/paper-aware-wheeled-legged-reflexive-evasion.md) 用高层输出 \(v_{\mathrm{cmd}}\) + Gumbel-Softmax 模态，再 **硬路由** 到低速全向 / 高动态敏捷两个预训练专家（非 MoE 软混合），适合「导航避让 ↔ 反射逃逸」两套动力学并存的场景。

**按物理阶段分解的专家切换：** [Giant Swing](../entities/paper-giant-swing-dual-arm-robot.md) 先以 AS 获得动量，再由 CR 维持周期旋转；单策略迁移 0/10 仿真、0/2 真机，双策略 9/10、2/2。不过仿真按时间切换，真机由人触发，属于阶段专家控制而非已训练的上层管理器。

## 主要技术路线

### 1. 上层选项 + 下层子策略

文内代表实现路径；详见 [关联概念/形式化](../concepts/curriculum-learning.md)。

### 2. 与相邻体系融合

常与 [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md) 中相邻类别 **级联或并联**（如 CTC+SMC、MPC+ILC、NN 补偿+PID）。

## 局限与风险

层间接口设计难；错误子目标导致下层无法完成。

## 关联页面

- [SoftSkill](../entities/paper-softskill.md)：固定柔顺手原语，关键接触阶段独立真机 RL，其他阶段走冻结 VLA。

- [Skill（机器人技能）](../concepts/skill.md) — 从启动条件、内部策略、终止规则和交接效果理解上层选择的行为单元。
- [Reinforcement Learning](./reinforcement-learning.md)
- [Curriculum Learning](../concepts/curriculum-learning.md)
- [AWARE（轮足分层反射避障）](../entities/paper-aware-wheeled-legged-reflexive-evasion.md)
- [SkillMimic](../entities/paper-notebook-skillmimic-learning-basketball-interaction-skill.md) — LLC 多技能模仿 + HLC 离散选技能完成篮球长程任务
- [Learning to Ball](../entities/paper-notebook-learning-to-ball.md) — 多子技能策略 + soft router 组合长程篮球连招（ill-defined 过渡）

## 参考来源

- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）
- [AWARE（arXiv:2604.23761）](../../sources/papers/aware_arxiv_2604_23761.md) — 轮足双专家硬切换分层实例

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>
- [AWARE 论文](https://arxiv.org/abs/2604.23761) — 速度指令层 + 离散专家路由



## 长时程隐式目标价值

[VaDar](../entities/paper-vadar.md) 将有序子目标保留为共享 critic 中的独立价值分量，再用未来阶段价值训练部署时不显式接收子目标的策略；可与显式高层技能/目标选择路线对照阅读。

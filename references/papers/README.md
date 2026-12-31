---
type: reference_page
status: complete
summary: "按主题整理机器人学（locomotion, manipulation, learning control）主线核心论文入口。"
sources:
  - https://arxiv.org/abs/1707.06347
  - https://arxiv.org/abs/2102.02915
  - ../../sources/papers/diffusion_policy_reading_arxiv_2303_04137.md
  - ../../sources/papers/khatib_sentis_ijhr_2004_whole_body_dynamic_behavior.md
  - ../../sources/papers/humanoid_hardware.md
  - ../../sources/courses/shenlan-robot-grasping-manipulation-syllabus.md
updated: 2026-12-31
---

# 论文导航 / Papers

这里不是论文全文仓库，也不是逐篇精读笔记区。

`papers/` 的职责是：

> 按主题整理当前主线最值得继续看的论文入口，让你知道“这个方向往下该看哪些论文”。

如果你想做单篇论文深读，请去：
- [`Robot_Learning_Paper_Notebooks`](https://github.com/ImChong/Robot_Learning_Paper_Notebooks)

---

## 适合谁看

适合：
- 你已经在 `wiki/` 里搞懂一个概念的大致意思
- 现在想顺着这个主题继续看论文
- 不知道该从哪里开始补 reading list

不适合：
- 你还不知道这个概念本身是什么
- 你想直接读论文原文总结（那是论文笔记项目的职责）

---

## 快速入口

| 你的目标 | 从这里进入 |
|---------|-----------|
| 想查 ICRA / IROS / CoRL / RSS 等发表渠道与官方投稿入口 | [机器人顶会顶刊发表渠道对比](../../wiki/comparisons/robotics-research-venues.md) |
| 想看 locomotion RL 论文 | [Locomotion RL](locomotion-rl.md) |
| 想逐项查机器人抓取、规划控制、视觉、强化学习与 VLA 的八章原始资料 | [机器人抓取与操作学习：八章一手资料索引](robot-grasp-learning-course-primary-reading.md) |
| 想看模仿学习论文 | [Imitation Learning](imitation-learning.md) |
| 想看 WBC / TSID / whole-body 论文 | [Whole-Body Control](whole-body-control.md) |
| 想看 sim2real 论文 | [Sim2Real（概念总览）](../../wiki/concepts/sim2real.md) |
| 想看人形硬件论文与平台脉络 | [Humanoid Hardware](humanoid-hardware.md) |
| 想先看综述再扩展 | [Survey Papers](survey-papers.md) |

---

## 当前主线怎么对应到 papers/

### 控制 / 优化主线
如果你在看：
- Centroidal Dynamics
- Trajectory Optimization
- MPC
- TSID / WBC

建议从这里进入：
- [Whole-Body Control](whole-body-control.md)
- [Survey Papers](survey-papers.md)

### 学习 / locomotion 主线
如果你在看：
- Reinforcement Learning
- Locomotion
- Imitation Learning

建议从这里进入：
- [Locomotion RL](locomotion-rl.md)
- [Imitation Learning](imitation-learning.md)

### sim2real / 平台主线
如果你在看：
- Sim2Real
- System Identification
- Domain Randomization

建议从这里进入：
- [Sim2Real（概念总览）](../../wiki/concepts/sim2real.md)
- [Survey Papers](survey-papers.md)

### 硬件 / 人形平台主线
如果你在看：
- Unitree
- humanoid platforms
- research hardware ecosystems

建议从这里进入：
- [Humanoid Hardware](humanoid-hardware.md)

---

## 当前判断

`papers/` 这一层后续的重点不是无限加论文列表，而是：

1. 让每个主题页更能回答“先看哪几篇”
2. 和 wiki 主线对应得更显式
3. 控制“论文入口”和“单篇深读”之间的边界

## 参考来源与选读口径

- 代表性原始入口：[PPO](https://arxiv.org/abs/1707.06347)、[机器人 RL 综述](https://arxiv.org/abs/2102.02915)、[Diffusion Policy 原文归档](../../sources/papers/diffusion_policy_reading_arxiv_2303_04137.md)、[全身动态行为原文归档](../../sources/papers/khatib_sentis_ijhr_2004_whole_body_dynamic_behavior.md)、[人形硬件来源归档](../../sources/papers/humanoid_hardware.md)、[敬巍课程官方公开课纲归档](../../sources/courses/shenlan-robot-grasping-manipulation-syllabus.md)。
- 各专题索引分别保留具体来源和选读顺序；本导航完成仅表示来源入口和分类导航齐备，不意味着所列全部论文均已逐篇精读或完整课程已通读。

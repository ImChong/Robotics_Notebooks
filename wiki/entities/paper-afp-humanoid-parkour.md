---
type: entity
project_id: afp-humanoid-parkour
arxiv: "2612.07133"
venue: "arXiv preprint"
tags: [paper, humanoid, parkour, contact-force, locomotion, amp]
status: complete
date: 2026-12-04
updated: 2026-12-10
summary: "从仿真重放的人形越障示范中提取接触力与刚体加速度，与运动先验一起训练深度视觉策略；A3 Ultra 在四项训练范围边界条件中实机成功 19/20。"
original: ../../sources/papers/afp_parkour_arxiv_2612_07133.md
sources:
  - ../../sources/papers/afp_parkour_arxiv_2612_07133.md
related:
  - ../methods/amp-reward.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ./paper-hrl-stack-22-perceptive-humanoid-parkour.md
  - ./paper-sole-searching.md
---

# 超越运动先验：面向可泛化人形跑酷的对抗力先验 / Beyond Motion Priors: Adversarial Force Priors for Generalizable Humanoid Parkour

## 一句话定义

AFP 把手辅助翻箱中的接触合力和刚体加速度变成训练期先验，补足只看姿态和速度的 AMP；部署时由同一个深度视觉策略决定如何从行走转入越障，不读取参考轨迹或力传感器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| AFP | Adversarial Force Priors | 判别短时窗中的合力与加速度是否接近示范分布 |
| AMP | Adversarial Motion Priors | 判别运动学片段，鼓励和示范相近的动作 |
| FiLM | Feature-wise Linear Modulation | 让障碍相对位置逐帧调制判别器特征 |
| PPO | Proximal Policy Optimization | 优化任务奖励与两路对抗奖励之和 |

## 为什么重要

手在相近位置接触箱子的上沿和正面时，反力方向可能截然不同，是否接触这一二值标签无法区分支撑效果。AFP 在训练中保留力的方向和大小，并学习接触时身体如何加速，而不是给每种障碍配一套必须逐帧跟踪的动作。

## 核心机制

1. **先生成动力学示范。** 用动作重定向后的单条 100 cm 越障示范训练追踪器，在 MJLab 中以 50 Hz 重放并记录动力学。采集覆盖 32 个刚体，训练选取 13 个；参考集还含前走、后走和站立片段。
2. **双判别器、同一障碍条件。** AMP 用位姿、速度和机体朝向（171 维）；AFP 用 13 个刚体的三维环境接触合力、线/角加速度及投影重力（120 维）。两路按箱体在世界 X 轴上的相对进度与前后侧逐帧调制特征，再判别 5 帧窗口。这个条件不是到旋转箱体边界的真实距离。
3. **训练视觉动作策略。** PPO 同时优化任务奖励和等权的 AMP、AFP 奖励，课程先用宽箱促使越障，再逐步改变起始距离、高度和偏航。学习的是短窗分布，不逐帧复制参考力；部署不带判别器或箱体真值条件。

```mermaid
flowchart TD
    R["单条重定向翻箱示范与补充步态片段"] --> M["MJLab 离线追踪，记录运动与物理交互"]
    M --> D["参考短窗：运动与力和加速度"]
    P["当前策略的仿真短窗"] --> F["障碍相对进度与所在侧调制特征"]
    D --> F
    F --> AMP["运动判别器 AMP"]
    F --> AFP["交互判别器 AFP"]
    AMP --> T["两路先验奖励与任务奖励更新 PPO"]
    AFP --> T
    T --> P
    T --> A["部署：本体历史、深度、速度命令 → 关节位置目标"]
```

## 评测结果与口径

| 实验 | 论文结果 | 解读 |
| --- | --- | --- |
| 表 III：实机 A3 Ultra | 70 cm 正对 5/5；130 cm 正对 4/5；100 cm、偏航 ±30° 各 5/5，总计 **19/20** | 每条件 5 次；高度与偏航分开变动，位于训练范围边界，不是未见障碍族外推 |
| 表 III：仿真同四项 | 每项 100/100，共 400/400 | 完成标准是翻越并在另一侧落地，每回合上限 18 秒 |
| 表 IV：固定条件仿真消融 | Mimic 95%、AMP-only 0%、加加速度 80%、加接触力 100%、Full AFP 100% | 每项 100 次；完整模型与只加力在这项测试打平 |
| 表 IV：另测高度与偏航 | Full AFP 最大成功高度增量 +50 cm、偏航端点 ±30°；只加力为 +38 cm、±26° | 是仿真中至少一次成功的端点，不代表区间可靠性，也不等同表 III 的实机成功率 |

## 与其他工作的对比

- **对比 AMP-only 与 Mimic 追踪：** 固定条件仿真消融（表 IV）中 AMP-only 成功率 0%、Mimic 为 95%、只加接触力与 Full AFP 均为 100%；AFP 在保留运动学判别的同时引入 120 维力与刚体加速度判别，避免了纯运动先验在手支撑翻箱时的接触失效。
- **对比 [Perceptive Humanoid Parkour](./paper-hrl-stack-22-perceptive-humanoid-parkour.md)：** 后者采用动作匹配与专家蒸馏，AFP 则在最终训练中使用两路对抗奖励（AMP + AFP），不做专家策略蒸馏。
- **对比 [SOLE Searching](./paper-sole-searching.md)：** 后者面向落脚感知上游学习，而 AFP 聚焦全身接触动力学先验。

## 结论

**AFP 证明在手辅助翻箱等强接触越障任务中，将仿真重放的接触力与刚体加速度纳入对抗先验，比单纯模仿运动学姿态更能支撑深度视觉策略的实机泛化。**

- 接触二值标签不足以区分支撑效果：手在箱体上沿与正面的反力方向截然不同，训练期引入 13 个刚体的三维接触合力与线/角加速度分布（120 维）是关键增量。
- 实机与仿真需分开读数：A3 Ultra 在四项边界条件实机总计 19/20，仿真同四项 400/400，但表 IV 的最大高度增量（+50 cm）与偏航端点（±30°）仅代表单次成功端点，不等于区间可靠性。
- 工程复现需对齐动力学口径：区分环境施力反号、躯干轴旋转（不做相对加速度扣除）与 MuJoCo 比力读数，且对照实验须统一箱体、观测与试验预算。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- 部署用 10 帧本体历史、45×45 深度图和速度指令，50 Hz 输出相对默认位姿缩放后的关节位置目标。A3 Ultra 使用头部 RealSense D457。这个频率是策略更新率，不是电机内环频率。
- 复核特征时区分接触力符号、坐标旋转和测量点：环境施于机身的力与原记录反号；刚体力和加速度只换到躯干轴，不进行相对加速度扣除。线加速度采用 MuJoCo 比力读数，未再做重力补偿，投影重力另在骨盆坐标系表示。
- 如做独立对照，先在同一箱体、观测与试验预算下比较 AMP、加力及完整 AFP，再单独统计高度、角度与联合变化；不能把表 IV 的单变量最大值当作部署指标。

## 局限

论文以同一 A3 Ultra 和箱体设置为主；图 1 的拉绳扰动展示能重新接触并上箱，不等于已统计完整翻越成功率。实机试验只有 20 次，无跨机器人或任意障碍保证。未核实官方代码、权重或数据，图为论文信号流，不是运行时序，也没有复现或真机试跑。

## 关联页面

- [AMP 奖励](../methods/amp-reward.md)：原有运动学判别与 AFP 动力学判别分工。
- [感知越障与楼梯](../tasks/stair-obstacle-perceptive-locomotion.md)：将手部支撑和纯足部落脚的评测区分开。
- [Perceptive Humanoid Parkour](./paper-hrl-stack-22-perceptive-humanoid-parkour.md)：用动作匹配和专家蒸馏；AFP 在最终训练中用两路对抗奖励，不做专家策略蒸馏。
- [SOLE Searching](./paper-sole-searching.md)：面向落脚感知上游学习，和 AFP 的全身接触动力学先验是不同问题。

## 参考来源

- [AFP 原文及全文核对归档](../../sources/papers/afp_parkour_arxiv_2612_07133.md)

## 继续阅读

- [论文全文 PDF](https://arxiv.org/pdf/2612.07133v1)：表 I 对照观测、控制周期与训练配置，表 III–IV 区分实机与仿真口径，PDF 末页附录说明机械特征。

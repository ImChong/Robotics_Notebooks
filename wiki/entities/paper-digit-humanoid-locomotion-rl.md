---
type: entity
tags: [humanoid, reinforcement-learning, sim2real, legged, digit, pd-control, berkeley]
status: complete
summary: "UC Berkeley：全尺寸 Digit 人形上大规模并行 RL + 因果 Transformer 策略，零样本户外行走与 sim2real 流水线（含关节 PD 部署链）。"
updated: 2027-01-02
arxiv: "2303.03381"
related:
  - ../queries/legged-humanoid-rl-pd-gain-setting.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../entities/legged-gym.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
sources:
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/papers/rl_pd_action_interface_locomotion.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
original: ../../sources/papers/rl_pd_action_interface_locomotion.md
authors:
  - "Ilija Radosavovic"
  - "Tete Xiao"
  - "Bike Zhang"
  - "Trevor Darrell"
  - "Jitendra Malik"
  - "Koushil Sreenath"
---

# Real-World Humanoid Locomotion with Reinforcement Learning（Digit）

> 署名核对（2027-01-02）：[arXiv:2303.03381v2 作者元数据](https://arxiv.org/abs/2303.03381v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

在 Agility Digit 全尺寸人形上，用 **大规模并行仿真 + 域随机化** 训练 **因果 Transformer**，从本体感觉与动作历史自回归预测下一步关节指令，经 **低层 PD/跟踪** 上真机，实现零样本户外行走与扰动恢复。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| PD | Proportional–Derivative | 关节位置/阻抗底层控制，策略输出常为其 setpoint |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| Kp | Proportional Gain | PD 控制的位置误差增益，影响刚度与响应 |
| Kd | Derivative Gain | PD 控制的速度误差增益，抑制振荡 |
| POMDP | Partially Observable Markov Decision Process | 部分可观测的 MDP，部署时观测受限的常见建模 |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |
| legged_gym | Legged Gym | 足式机器人 RL 训练的常用开源框架 |

## 为什么重要

- 把「**高维人形 + 盲走 + 户外材质变化**」收进一条可公开的 **sim→厂商仿真→硬件** 流水线，便于和经典 MPC / 厂商控制器对照。
- 对 **Kp/Kd 话题** 的价值在于：动作仍是 **离散策略输出 → 连续关节阻抗跟踪**；论文给出 **逐关节增益表**（随关节而异），适合作为 **人形 PD 量级** 的文献锚点，而不是孤立抄一组数。

## 核心机制（提炼）

- **两阶段学习**：先 **全观测教师策略** \(\pi_s(a|s)\)，再训 **仅本体学生** \(\pi_o(a|o_{:t},a_{:t-1})\)，学生损失混合 **模仿 + POMDP 强化**。
- **序列模型**：因果 Transformer 将 \((o,a)\) 历史 token 化，用自注意力做 **上下文内适应**（不更新权重）。
- **仿真**：Isaac Gym 千级并行环境 + 地形/动力学随机化；闭链与 Digit 机构在文中有专门仿真处理叙述。

```mermaid
flowchart LR
  subgraph sim["仿真训练"]
    E["并行随机环境<br/>Isaac Gym"]
    T["教师 pi_s"]
    S["学生 Transformer pi_o"]
    E --> T
    T --> S
  end
  subgraph gate["闸门与部署"]
    M["厂商高保真仿真"]
    H["真机 Digit"]
    PD["关节 PD 跟踪<br/>增益表见论文"]
  end
  S --> M --> H
  H --> PD
```

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践（Kp / Kd 设置与部署流水线）

### 与 Kp / Kd 设置的关系

- [Teacher-Student 与 DAgger 训练](../methods/teacher-student-dagger-training.md) — 可对照特权教师到本体历史学生的蒸馏职责；本文学生还结合 POMDP 强化目标，不直接等同纯 DAgger。

- 精读时应以 **论文附录 / 补充材料中的 PD 表** 为准；公开讨论里常以 **髋部量级 \(K_p\approx 200\) N·m/rad、\(K_d\approx 10\) N·m·s/rad** 作为可读锚点，**左右肢与各关节仍有差异**。
- 调参时把 **策略时间步、仿真子步、PD 更新率** 与表放在同一页系统图里核对，避免只改 `stiffness` 不改分频。

## 实验与评测

- 量化指标、消融与 sim2real / 实机结果见 **原文 PDF** 与 [参考来源](#参考来源)；本页正文侧重方法结构与知识库交叉引用。

## 结论

**这篇工作真正交付的不是「人形能走」，而是把「盲走的全尺寸人形」压成一条可复述的 sim→厂商仿真→真机流水线，并把动作接口显式落在关节 PD 上。**

- 起作用的机制是 **教师–学生两阶段 + 因果 Transformer 的上下文内适应**：学生只吃本体观测与动作历史，靠自注意力在不更新权重的前提下适应地形与动力学变化。
- 可部署性来自 **闸门式流水线** 而非单点 sim2real 技巧：Isaac Gym 千级并行 + 地形/动力学随机化训练 → 厂商高保真仿真过闸 → 真机 Digit。
- 适用边界是 **盲走 / POMDP 设定**：观测不含外感知，对需要地形前瞻规划的场景不适用；Digit 的闭链机构在仿真中需专门处理，换本体不能照搬。
- 对 Kp/Kd 的引用要克制：本页只把它当 **人形 PD 量级的文献锚点**，逐关节增益以原文附录表为准，流传的髋部 \(K_p\approx 200\) 只是可读锚点，且必须与 **策略时间步 / 仿真子步 / PD 更新率** 放在同一张系统图里核对。
- 本页为方法结构与交叉引用层面的整理，定量指标、消融与实机结果不在正文，需回到 [参考来源](#参考来源) 的原文。

## 局限与风险

- 属于纯本体盲走 POMDP 设定，无法依靠视觉/高程提前规避大落差障碍；且强依赖针对 Digit 闭链脚踝/传动的仿真高保真闸门与逐关节差异化 PD 增益标定，直接迁往异构人形需重新整定内环带宽。

## 与其他工作对比

- 正文已给出与相邻路线 / baseline 的 **定性对照**；定量表格与 ablation 见原文（[参考来源](#参考来源)）。

## 参考来源

- [RL+PD 动作接口与增益设计论文索引](../../sources/papers/rl_pd_action_interface_locomotion.md)（本条在索引中的摘录与链接）
- Radosavovic et al., *Real-World Humanoid Locomotion with Reinforcement Learning*, [arXiv:2303.03381](https://arxiv.org/abs/2303.03381)

## 关联页面

- [Legged / Humanoid RL 中 Kp/Kd 设置](../queries/legged-humanoid-rl-pd-gain-setting.md)
- [Sim2Real](../concepts/sim2real.md)
- [Locomotion](../tasks/locomotion.md)
- [Physical AI × 机械硬件（SciRob 2026）](./paper-physical-ai-mechanical-hardware.md) — Digit SEA / cycloid 路线产业语境
- [legged_gym](./legged-gym.md)

## 推荐继续阅读

- [机器人论文阅读笔记：MOSAIC](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/MOSAIC__Bridging_the_Sim-to-Real_Gap_in_Generalist_Humanoid_Motion_Tracking/MOSAIC__Bridging_the_Sim-to-Real_Gap_in_Generalist_Humanoid_Motion_Tracking.html)
- [机器人论文阅读笔记：Bridging the Sim-to-Real Gap for Athletic Loco-Manipulation](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/Bridging_the_Sim-to-Real_Gap_for_Athletic_Loco-Manipulation/Bridging_the_Sim-to-Real_Gap_for_Athletic_Loco-Manipulation.html)
- [机器人论文阅读笔记：Real-World Humanoid Locomotion with RL](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/Real-World_Humanoid_Locomotion_with_RL/Real-World_Humanoid_Locomotion_with_RL.html)
- [项目页 Learning Humanoid Locomotion](https://learning-humanoid-locomotion.github.io/)

---

type: entity
tags: [legged, reinforcement-learning, impedance, quadruped, sim2real, eth]
status: complete
summary: "腿足 RL：将可变刚度纳入动作空间，与关节位置联合学习；比较逐关节/分腿/混合参数化，并讨论阻尼等结构约束。"
updated: 2027-01-02
arxiv: "2502.09436"
related:
  - ../queries/legged-humanoid-rl-pd-gain-setting.md
  - ../entities/paper-variable-impedance-contact-rl.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/rl_pd_action_interface_locomotion.md
original: ../../sources/papers/rl_pd_action_interface_locomotion.md
authors:
  - "Dario Spoljaric"
  - "Yashuai Yan"
  - "Dongheui Lee"
---

# Variable Stiffness for Robust Locomotion through Reinforcement Learning

> 署名核对（2027-01-02）：[arXiv:2502.09436v2 作者元数据](https://arxiv.org/abs/2502.09436v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

策略同时输出 **关节位置（或等价目标）与可变刚度参数**，在仿真中学会鲁棒行走，并展示 **刚度参数化粒度**（逐关节、分腿、混合）对性能与能耗的影响。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| legged_gym | Legged Gym | 足式机器人 RL 训练的常用开源框架 |
| Kp | Proportional Gain | PD 控制的位置误差增益，影响刚度与响应 |
| Kd | Derivative Gain | PD 控制的速度误差增益，抑制振荡 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| PD | Proportional–Derivative | 关节位置/阻抗底层控制，策略输出常为其 setpoint |

## 为什么重要

- 直接回答 **「RL 能不能学增益/刚度」**：能，但 **参数化结构**（分组、分腿）往往比「每关节完全自由」更易稳定与迁移。
- 文中强调 **阻尼侧常保留物理一致或结构约束**，提醒实现者：不要把 `Kp` 与 `Kd` 都当成无结构独立通道，否则易与动力学或执行器模型冲突。

## 核心机制（提炼）

- **动作扩展**：\(a = [q_{\text{cmd}}, k_{\text{stiffness\_params}}]\)，低层仍可由 **位置环 + 可变刚度** 解释力矩生成（实现细节以论文为准）。
- **分组学习**：比较 PJS / PLS / HJLS 等方案，对应工程上「按腿组 / 按关节组」配置 `stiffness` 字段的习惯（参见 [legged_gym](./legged-gym.md)）。

```mermaid
flowchart LR
  pi["策略 pi"]
  q["位置目标"]
  k["刚度参数<br/>分组或逐关节"]
  low["低层控制<br/>阻抗/PD 解释力矩"]
  pi --> q
  pi --> k
  q --> low
  k --> low
```

## 与 Kp / Kd 设置的关系

- 若你把 **刚度从 URDF 常量** 改成 **策略输出**，需要同步改 **观测归一化、动作缩放、reward 中对冲击/滑移的惩罚**，否则同一 `Kp` 数值语义已变。
- 与 [Learning Variable Impedance…](./paper-variable-impedance-contact-rl.md) 对照阅读：后者更偏 **操作接触** 与 **阻抗 shaping**，本文偏 **腿足户外 loco**。

## 工程实践

- 优先测试按腿或按关节组共享的刚度参数化（PLS/HJLS 思路），并将阻尼侧保留物理一致或结构约束，避免 `Kp` 与 `Kd` 同时无约束开放。
- 改为可变刚度后须同步调整动作缩放、观测归一化与足端冲击/滑移惩罚项。

### 源码运行时序图

**不适用**：已核对 arXiv:2502.09436 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 局限

- 本页仅保留动作接口结构归纳，定量性能与能耗曲线以 `arXiv:2502.09436` 原文实验为准；每关节完全自由参数化更易引发训练不稳定或 Sim2Real 失配。

## 实验与评测

- 量化指标、消融与 sim2real / 实机结果见 **原文 PDF** 与 [参考来源](#参考来源)；本页正文侧重方法结构与知识库交叉引用。

## 结论

**这篇给「RL 能不能自己学刚度」一个明确答案：能，但决定成败的是刚度参数化的粒度与结构约束，而不是把增益直接开放成无结构的自由通道。**

- 真正的设计变量是 **分组方式**：论文比较 PJS / PLS / HJLS 等逐关节、分腿与混合方案——「每关节完全自由」往往不如结构化分组稳定、也不如它好迁移。
- 阻尼侧通常保留物理一致或结构约束；把 `Kp` 与 `Kd` 都当成无结构独立通道，容易与动力学或执行器模型冲突。
- 工程连带成本容易被低估：刚度从 URDF 常量改成策略输出后，观测归一化、动作缩放与冲击/滑移惩罚都要同步改，否则同一 `Kp` 数值的语义已经变了。
- 与 [Learning Variable Impedance…](./paper-variable-impedance-contact-rl.md) 分工明确：后者偏 **操作接触与阻抗 shaping**，本文偏 **腿足户外 loco**；量化指标、消融与 sim2real 结果以原文为准，本页只保留方法结构。

## 与其他工作对比

- 正文已给出与相邻路线 / baseline 的 **定性对照**；定量表格与 ablation 见原文（[参考来源](#参考来源)）。

## 参考来源

- [RL+PD 动作接口与增益设计论文索引](../../sources/papers/rl_pd_action_interface_locomotion.md)
- Spoljaric et al., *Variable Stiffness for Robust Locomotion through Reinforcement Learning*, [arXiv:2502.09436](https://arxiv.org/abs/2502.09436)

## 关联页面

- [PID 控制](../methods/pid-control.md) — 复习比例与微分反馈的作用，再理解把刚度参数纳入策略动作的意义。
- [Legged / Humanoid RL 中 Kp/Kd 设置](../queries/legged-humanoid-rl-pd-gain-setting.md)
- [可变阻抗接触任务 RL](./paper-variable-impedance-contact-rl.md)
- [Locomotion](../tasks/locomotion.md)
- [Force Control Basics](../concepts/force-control-basics.md)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2502.09436.pdf)

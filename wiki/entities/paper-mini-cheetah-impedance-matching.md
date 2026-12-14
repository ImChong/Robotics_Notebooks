---
type: entity
project_id: mini-cheetah-impedance-matching-2404-15096
arxiv: "2404.15096"
venue: "IEEE Ubiquitous Robots 2024"
tags: [paper, quadruped, system-identification, sim2real, locomotion]
status: complete
updated: 2026-12-14
related:
  - ../methods/sim2real-joint-sysid-experiment-design.md
  - ../methods/sim2real-transfer-workflow.md
original:
  - ../../sources/papers/mini-cheetah-impedance-matching-arxiv.md
sources:
  - ../../sources/papers/mini-cheetah-impedance-matching-arxiv.md
summary: "用单关节扫频匹配 Mini Cheetah Vision 的实机与仿真位置闭环幅频响应，再以拟合得到的增益和离散范围训练四足助跑跳跃策略。"
---

# 阻抗匹配：用强化学习实现四足机器人助跑跳跃 | Impedance Matching: Enabling an RL-Based Running Jump in a Quadruped Robot

## 一句话定义

与其把真机的 PD 增益原样填进仿真，作者先测同一位置指令下的关节响应，再找能让仿真曲线接近真机的增益，最后训练走跑和跳跃策略。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| PD | Proportional–Derivative | 比例–微分关节位置反馈 |
| RL | Reinforcement Learning | 强化学习 |
| PPO | Proximal Policy Optimization | 用于本文策略训练 |
| MSE | Mean Squared Error | 用于匹配幅频曲线的均方误差 |

## 为什么重要

相同的反馈增益不保证相同的闭环响应。对带减速器的关节，转子折算惯量会改变共振附近的曲线。图 3 中，仿真把膝关节转子惯量设为零后，搜索增益仍无法拟合实测响应，说明有些模型误差不是调增益就能补偿。

## 核心机制与方法

按 §III、图 2 和表 I，实机固定机身，每次只扫一个关节，膝关节测试时另外固定大腿以减少耦合。测试向目标关节位置输入扫频信号，并记录实际位置。仿真在包含转子惯量的条件下搜索 PD 增益组合，比较共振附近的**幅值**均方误差；作者未把相位纳入目标。各关节的最佳匹配用于定训练增益和随机化范围，不代表辨识出了唯一的真实物理参数。

§IV 先训练行走，再以零初始化的跳跃输入扩展原策略，混合行走和跳跃场景继续训练，不需跳跃参考轨迹。估计器从本体感知和历史动作估计线速度与接触概率，策略给出目标关节位置。论文的感知与推理周期为 50 Hz，执行器级 PD 为 40 kHz，两者不是同一个环。

```mermaid
flowchart LR
    A["图 2：实机单关节位置扫频"] --> C["比较共振附近幅频响应"]
    B["含转子惯量的仿真与 PD 搜索"] --> C
    C --> D["设置训练增益和随机化范围"]
    D --> E["先学行走，再添加跳跃命令"]
    E --> F["真机动捕与录像对照"]
```

## 评测与对比

- **重复性：** 表 III 按每种速度命令、每个策略各测 5 跳。不匹配组的跳距和跳高标准差，跨条件平均分别为匹配组的 230% 和 148%。这是离散程度的描述性对比，不是成功率，也不是所有工况都改善：例如向前 1 m/s 的跳高标准差在匹配组反而更高。
- **距离口径：** 向前 2 m/s 时，匹配组表 III 的平均跳距为 0.969 m（动捕位置差）；作者用录像和地面标记估算对应可跨约 0.55 m 的空隙。这两个数不能互换。向后 2 m/s 时，匹配组平均跳高约 0.381 m。
- **证据边界：** 测试针对 MIT Mini Cheetah Vision；没有证明不同机器人可直接复用增益，也没有解决感知沟沿和精确落脚。相位和时延并未由该幅值拟合验证。

## 工程实践


## 局限与风险

将台架拟合与落地复核分开：台架检查位置闭环响应，真实动作再检查接触、饱和及重复性。拟合发生在固定机身且尽量隔离关节的条件下，负载、接触、多关节耦合、惯量误差仍可能在快速落地时放大。无已核实的本文专用开源实现，不把论文流程图标成源码时序图。

## 结论

本文的实用价值是用实测约束仿真随机化，而不是盲目扩大范围。真机对比支持了这台机器人上跳跃重复性的改善，并未给出通用的安全或性能保证。

## 关联页面

- [Sim2Real 关节系统辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md)
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)

## 参考来源

- [论文版本、图 2 与核对范围](../../sources/papers/mini-cheetah-impedance-matching-arxiv.md)

## 推荐继续阅读

- [原文图 2 与表 I：单关节频响与拟合增益](https://arxiv.org/pdf/2404.15096v2#page=3)
- [原文表 III：不同速度命令下的真机跳高和跳距](https://arxiv.org/pdf/2404.15096v2#page=6)

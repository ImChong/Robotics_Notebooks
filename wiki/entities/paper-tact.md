---
type: entity
project_id: tact-tactile-adaptive-control
title_en: "TACT: Tactile Adaptive Control by Tuning Generative Noise for Dexterous Hands"
tags:
  - paper
  - tactile-sensing
  - dexterous-manipulation
  - flow-matching
  - sharpa
  - ntu
status: complete
updated: 2026-12-17
arxiv: "2612.14276"
project: https://jingliangli.com/TACT/
related:
  - ../concepts/tactile-sensing.md
  - ../methods/tactile-impedance-control.md
  - ../methods/in-hand-reorientation.md
  - ./paper-touch-in-the-loop.md
  - ../../roadmap/depth-contact-manipulation.md
original:
  - ../../sources/papers/tact-arxiv-2612-14276.md
  - ../../sources/sites/tact.md
sources:
  - ../../sources/papers/tact-arxiv-2612-14276.md
  - ../../sources/sites/tact.md
summary: "TACT 在流匹配的初始噪声中分出抓力坐标，利用指尖触觉调节同一抓法的力度，并在当前关节动作块内插值修正。"
---

# TACT：通过调节生成噪声实现灵巧手触觉自适应控制

*TACT: Tactile Adaptive Control by Tuning Generative Noise for Dexterous Hands*

## 一句话定义

把“抓多紧”绑定到生成策略初始噪声的一条轴上，在线用指尖触觉推动这个坐标，再从缓存动作块中插值出当前关节目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| TACT | Tactile Adaptive Control by Tuning Generative Noise | 用触觉闭环调整生成噪声中的抓力坐标 |
| FM | Flow Matching | 把初始噪声演化为一段手指关节位置目标 |
| DoF | Degrees of Freedom | 论文使用 22 自由度灵巧手 |
| MLP | Multilayer Perceptron | 附录 B 所述仿真策略采用残差 MLP |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Jingliang Li、Jindou Jia、Yuman Gao、Jiahua Dong、Yuxuan Hu、Tuo An、Jinpeng Liu、Daoyuan Zhu、Bofan Lyu、Jiayi Li、Jianfei Yang |
| 机构 | 夏帕机器人（Sharpa Robotics）、南洋理工大学（NTU） |
| 状态 | [arXiv:2612.14276v1](https://arxiv.org/abs/2612.14276v1)，2026-12-09 提交的预印本 |
| 官方演示 | [项目页](https://jingliangli.com/TACT/)，展示仿真和真机；未核实公开代码、权重或训练集 |

## 为什么重要

示范通常不会覆盖运行时的突然加重或滑移。把触觉交给同一网络并不保证它学过怎样纠偏；TACT 单独留出一个可闭环操控的抓力坐标。

## 核心机制

1. **训练时按抓力配对噪声。** 在相近观测和同种抓法内，按示范抓力排序，经标准正态分位数变换得到坐标 `s`。噪声写成 `s × 固定力轴 + 正交残差`。网络输出的是整段关节目标，不是力矩。理想条件下 `s` 对应同组示范里的抓力分位数，不是牛顿值，也不是跨物体通用的绝对力旋钮。
2. **运行时用触觉改坐标。** 指尖法向力之和估计现有抓力，接触力合量帮助估计外载；结合摩擦估计、滑移事件和安全余量估算所需抓力。负载上来可前馈收紧；有余量且不滑时慢慢释力。以上是控制层计算，并非只把触觉拼到策略观测。
3. **慢推理、快插值。** 事件触发或定期异步推理，围绕当前 `s` 批量生成 5 条共享正交残差的动作块。每个控制步按当步的 `s` 找相邻两块，并取同一时间索引插值。不必等下一次推理才能更新已缓存窗口内的关节指令。

## 方法流程图

```mermaid
flowchart LR
  D["示范关节动作块与抓力标签"] --> R["按情境和抓法排序"]
  R --> Z["力坐标与正交噪声"]
  Z --> F["训练流匹配策略"]
  T["实时指尖触觉"] --> C["负载与抓力估计，更新力坐标"]
  C -->|周期或触发事件| B["异步生成 5 条候选动作块"]
  F --> B
  B --> I["按当前力坐标和同一时间步插值"]
  C --> I
  I --> H["输出手部关节目标"]
  H --> T
```

## 实验与评测

| 试验 | 作者报告 | 边界 |
|---|---|---|
| Isaac Lab 四任务，5 个种子，每方法 4,800 回合（图 2） | TACT 85.7%；标准 FM 57.3%，触觉输入 FM 60.5%，固定力条件 FM 73.0% | 成功同时要求未掉落、未破坏及满足姿态阈值；不是单看夹住 |
| Load Cycle，每次推理额外注入 200 ms（表 1） | 完整方案 82.9%，只保留慢路径 67.0% | 是特定扰动下仿真成功率，不是端到端延迟 |
| 22 DoF 真机，钢球倒入杯、盲杯转移（图 7） | 65/80（81.3%），力条件 FM 41/80（51.3%），标准 FM 30/80（37.5%） | 每种方法四个条件各 20 次，学习自该机器人示范，不看相机；不等于跨手、跨任务验证 |

## 与其他工作对比

- **对比标准 FM 与触觉条件基线**：在 Isaac Lab 四任务 4,800 回合评测中，TACT 成功率达 85.7%，高于标准 FM（57.3%）、直接拼接触觉输入的 FM（60.5%）以及固定力条件 FM（73.0%）；在 22 DoF 真机两项杯子任务上，TACT 为 65/80（81.3%），高于力条件 FM（51.3%）与标准 FM（37.5%）。
- **对比 [触觉阻抗控制](../methods/tactile-impedance-control.md) 与 [手内重定向](../methods/in-hand-reorientation.md)**：触觉阻抗控制直接调节物理阻抗参数，而 TACT 在生成模型初始噪声空间调节抓力坐标；与以主动改变物体姿态为目标的手内重定向不同，TACT 旨在维持原抓法的同时闭环调节抓持力度。

## 结论

TACT 的关键是把训练期的抓力排序和执行期的触觉反馈接起来，让控制器能在维持原抓法的同时调节抓力。

- 读结果要把直接触觉输入、固定力条件与在线调力分开比较。
- 记录三个时间：模型推理、关节命令刷新、实际抓力建立。附录 B 的 36.9 ms 是 RTX PRO 6000 上批量推理中位数，20.8 ms 是控制步长；论文报告 Load Cycle 的仿真抓力上升至 90% 中位约 0.98 s，三者不能互换。
- 复验建议固定抓法与扰动，分别统计掉落、超力、接触指集合变化和物体姿态漂移。

## 工程实践

- 建数据时在同一抓法下保留轻、中、重覆盖，并按物体划分训练、调参与留出验证。先检查抓力轴是否在有效范围近似单调，再打开反馈。
- 接入控制器应记录时间戳、候选块时间对齐和限幅，区分“指令已调整”与“实际力已建立”。测试从固定负载的安全夹具开始。
- 源码运行时序图不适用：未核实公开实现。上图根据论文算法 1 和图 1 绘制，不代表已运行代码。

## 局限与风险

- 附录 A 的分位数定理要求最优速度场且能从中间样本恢复 `s`；论文随机固定力轴只近似满足，不能视为任意手型或未见物体的夹持保证。
- 摩擦估计、触觉标定与抓力坐标范围均会影响响应。部分在线控制使用物体类别安全逻辑；作者另在开发集做了去除该信息的对照，不应因此宣称任何物体都可安全抓持。
- 真机只验证两项杯子任务。更充分的真机定量可控性和实时响应仍待验证；本次未复现实验。

## 关联页面

- [触觉感知](../concepts/tactile-sensing.md)
- [触觉阻抗控制](../methods/tactile-impedance-control.md) — 直接调节物理阻抗，与 TACT 调节生成噪声坐标的控制接口不同。
- [手内重定向](../methods/in-hand-reorientation.md) — TACT 以不改变原抓法为目标，不能把抓持成绩当作主动改变物体姿态的能力。
- [Touch in the Loop：分层视触觉世界动作模型](./paper-touch-in-the-loop.md)
- [接触丰富操作纵深路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [arXiv v1 正文与附录归档](../../sources/papers/tact-arxiv-2612-14276.md)
- [官方项目页与演示归档](../../sources/sites/tact.md)

## 推荐继续阅读

- [作者项目页：方法图与实机对比](https://jingliangli.com/TACT/)

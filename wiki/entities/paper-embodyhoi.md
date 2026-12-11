---
type: entity
project_id: embodyhoi
tags: [paper, humanoid, dexterous-manipulation, hand-object-interaction, motion-retargeting, diffusion-or-flow]
status: complete
updated: 2026-12-10
arxiv: "2610.27242"
project: "https://embodyhoi.github.io/"
summary: "EmbodyHOI（2026）：在冻结的 flow-matching 手-物交互生成器采样中嵌入可微 IK，使同一生成器适配 Unitree G1 与 H1-2，减少事后 retargeting 对接触的破坏。"
original: ../../sources/papers/embodyhoi_arxiv_2610_27242.md
sources:
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md
  - ../../sources/papers/embodyhoi_arxiv_2610_27242.md
related:
  - ../concepts/motion-retargeting.md
  - ../overview/hub-cross-embodiment.md
  - ../concepts/world-action-models.md
---

# EmbodyHOI（面向人形灵巧操作的具身感知 HOI 生成）

## 一句话定义

**EmbodyHOI 不先在人手空间生成再做 retargeting，而是在采样时就把目标人形机器人的 IK 梯度引入生成过程，让生成结果直接满足该机器人的可达性与接触。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HOI | Hand-Object Interaction | 手与物体的交互轨迹，本文生成对象 |
| IK | Inverse Kinematics | 求解关节角使末端达到目标位姿；本文用可微版本 |
| flow matching | Flow Matching | 冻结的轨迹生成器所用的生成框架 |
| G1 / H1-2 | Unitree G1 / H1-2 | 本文评测的两款人形机器人 |

## 为什么重要

- 人手示范到机器人的适配，常在 retargeting 后破坏物体接触；本文给出把机器人约束放进生成循环的另一条路线。
- 同一冻结生成器可跨机器人使用，无需为每个本体重训（据摘要）。

## 流程总览

```mermaid
flowchart TD
    A["文本提示 + 带关节物体网格"] --> B["冻结的 MAD-HOI 生成器<br/>masked autoregressive transformer 分步 unmask<br/>flow-matching 头生成手/物体 token"]
    B --> C["解码器 D 解出当前腕部轨迹 (τ, ϕ)"]
    C --> D["目标人形上的可微 IK：联合求解臂关节与基座平移<br/>(Levenberg–Marquardt，隐式微分)"]
    D --> E["IK 能量 E 的梯度 ∇E<br/>只作用于手 token，物体 token 梯度置零"]
    E --> F["速度场 v − w·∇E 引导 ODE 采样<br/>每个 unmasking 步内都引导"]
    D --> G["更新基座先验 b0，供下一个 unmasking 步使用"]
    G --> B
    F --> B
    F --> H["引导后的 HOI 样本"]
    H --> I["重定向：PyRoki 解臂关节，dex-retargeting 映射手指到 XHand<br/>并得到参考接触"]
    I --> J["PPO 跟踪策略 (Genesis)<br/>臂与手分开的模仿奖励与终止条件"]
```

图依据：论文 §III-A、§III-B、§III-C / Fig. 2、Alg. 1。

## 工程实践

- 代码：抓取页面未列出代码仓库；项目页包含仿真结果。
- 复现前需要的输入：目标人形的可微 IK 模型、冻结的生成器权重（权重发布状态未核实）。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 方法与机制

- 冻结 flow-matching 轨迹生成器；采样时以特定人形的可微 IK 求解器提供梯度，引导采样。
- 梯度同时调整人形机器人相对物体的位置，以联合对齐接触。
- 作者比较了两种替代方案：事后手腕修正、计算量匹配的 best-of-N 选择。

## 实验与评测

- 数据集：ARCTIC 轨迹；机器人：G1、H1-2。
- 手腕误差 8.9 cm → 0.6 cm。
- 任务成功率：G1 68% → 79%，H1-2 62% → 76%。

## 与其他工作对比

- 与事后 retargeting：本文主张在生成时处理约束。
- 与事后手腕修正 / best-of-N：作者报告这两者 IK 能量更低，但训练出的策略更差（据摘要）。这一点说明「运动学误差更小」不等于「对策略学习更有利」。

## 结论

本文的核心判断是：跨本体适配放在生成阶段比放在后处理阶段更有效。

- 将可微 IK 放进冻结生成器的采样循环，可在不重训生成器的前提下适配新本体。
- 评价手-物交互数据时，不能只看 IK 能量或手腕误差；应同时看下游策略的训练结果。
- 当前仅有摘要级证据（ARCTIC 数据、两款机器人），尚未核实跨数据集的泛化。

## 局限与风险

- 评测范围：摘要仅提及 ARCTIC 数据与 G1、H1-2 两款机器人。
- 代码与权重的公开状态未在抓取页面中确认。
- 推测：该方法依赖目标机器人 IK 模型的精度，模型偏差会直接进入生成梯度。

## 关联页面

- [动作重定向](../methods/motion-retargeting-gmr.md) — 延伸阅读，对照跨本体运动映射问题。
- [机器人操作](../tasks/manipulation.md) — 延伸阅读，对照物体操纵任务。
- [Motion Retargeting](../concepts/motion-retargeting.md) — 本文对比并替代的事后适配路线
- [跨本体（Cross-Embodiment）](../overview/hub-cross-embodiment.md) — 同一生成器跨机器人复用的问题背景

## 参考来源

- [EmbodyHOI 论文来源归档](../../sources/papers/embodyhoi_arxiv_2610_27242.md)
- [arXiv PDF](https://arxiv.org/pdf/2610.27242)：已通读方法部分（实验与附录以略读为准）：§III-A 生成器与表示、§III-B 具身感知 IK 引导（含 Alg. 1）、§III-C 重定向与策略学习；§IV 实验设定与 Q1 略读
- [wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md)

## 推荐继续阅读

- [arXiv 2610.27242](https://arxiv.org/abs/2610.27242)
- [项目页](https://embodyhoi.github.io/)

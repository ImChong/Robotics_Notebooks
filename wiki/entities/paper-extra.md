---
type: entity
project_id: extra
title_en: "Camera is All You Need: Teaching VLA Contact-rich Manipulation without Force Sensors"
tags: [robotics, manipulation]
status: complete
updated: 2026-12-18
arxiv: "2612.24864"
original:
  - ../../sources/papers/extra.md
sources:
  - ../../sources/papers/extra.md
related:
  - ../methods/tactile-impedance-control.md
  - ../methods/imitation-learning.md
summary: "从关节反馈学习接触残差"
---

# EXTRA：从关节反馈学习接触残差

*Camera is All You Need: Teaching VLA Contact-rich Manipulation without Force Sensors*

## 一句话定义

VLA 学习示范实际到达位置，然后残差网络用估计外部力矩预测接触偏移。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB | Red Green Blue | 摄像机彩色观测 |
| DoF | Degrees of Freedom | 本体可独立控制的自由度 |
| VLA | Vision-Language-Action | 从感知与任务条件到动作的策略类别 |

## 为什么重要

分别记录 VLA 目标、实测位置、外力矩估计和叠加残差，避免把位置差直接当牛顿值。

## 核心机制

记录指令位置、到达位置及关节反馈 → VLA 学习示范实际到达位置 → 残差网络用估计外部力矩预测接触偏移 → 叠加偏移形成执行目标。

```mermaid
flowchart LR
  A["记录指令位置、到达位置及关节反馈"] --> B["VLA 学习示范实际到达位置"]
  B --> C["残差网络用估计外部力矩预测接触偏移"]
  C --> D["叠加偏移形成执行目标"]
```

## 实验与评测

每个策略–任务格为单一训练种子的 20 次真机试验；KUKA iiwa 上四任务平均 π₀.₅ 40.0%→85.0%，UR5e 上同法重新训练后双任务平均 42.5%→82.5%。不是同一组权重跨机器人零样本。

## 与其他工作对比

在双臂 KUKA iiwa 7 四项接触丰富任务（Table 1，每格 20 次试验）上，接入 ExTra 无传感器外力矩估计的 $\pi_{0.5}$ 将平均成功率从 40.0% 提升至 85.0%（`TA-VLA` 65.0% → 85.0%，`FACT (Joint)` 51.3% → 80.0%），高于直接读取真实力/力矩传感器的命令训练基线（`TA-VLA` 实测 65.0%、`FACT (Joint)` 实测 51.3%、`FACT (Wrench)` 实测 47.5%）。在 UR5e（Plug 与 Button）上，ExTra + $\pi_{0.5}$ 达到 82.5%，高于纯 $\pi_{0.5}$（42.5%）、`TA-VLA` 实测（62.5%）与 `FACT (Wrench)` 实测（77.5%）。区别于直接把力信号喂给策略或端到端重训力控 VLA 的方案，ExTra 将接触修正解耦为冻结 VLA 示范到达位置与基于外力矩估计的残差偏移。

## 源码运行时序图

不适用：目前未核实官方可运行源码入口。

## 工程实践

附录 D：VLA 预测 50 步，残差修正前 20 步，以 15 Hz 执行前 10 步后再规划；外力矩观测器读取关节运动和电机侧信息，估计在 100 Hz 运行。UR5e 的结果不意味着读取电流就有经过物理标定的力矩。

分别记录 VLA 目标、实测位置、外力矩估计和叠加残差，避免把位置差直接当牛顿值。未在本地运行训练或机器人评测。

## 局限与风险

不使用额外力传感器不意味着没有本体反馈；估计力矩受摩擦、动态建模误差和控制器设置影响。

## 结论

四项真机接触任务上，作者报告 π₀.₅ 由 40% 升到 85%；另有不同顺应控制器的跨机器人验证。

## 关联页面

- [相关方法：tactile-impedance-control](../methods/tactile-impedance-control.md)
- [相关方法：imitation-learning](../methods/imitation-learning.md)

## 参考来源

- [一手资料核对记录](../../sources/papers/extra.md)
- [原文](https://arxiv.org/html/2612.24864v1)

## 推荐继续阅读

- [原始实验与实现细节](https://arxiv.org/html/2612.24864v1)

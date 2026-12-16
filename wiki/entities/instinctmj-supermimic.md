---
type: entity
project_id: instinctmj-supermimic
code: https://github.com/project-instinct/InstinctMJ/tree/supermimic
status: complete
updated: 2026-12-09
tags: [humanoid, unitree-g1, locomotion, mujoco]
summary: "在 mjlab 中用仿真转移拟合动力学，为 G1 提供感知跟踪和独立的 AMP 目标跑酷训练入口。"
original:
  - ../../sources/repos/instinctmj-supermimic.md
sources:
  - ../../sources/repos/instinctmj-supermimic.md
related:
  - ../methods/amp-reward.md
  - ../methods/whole-body-motion-tracking.md
  - ./paper-supermimic.md
---

# InstinctMJ SuperMimic：G1 感知跟踪与 AMP 目标跑酷 | InstinctMJ SuperMimic: Perceptive Tracking and AMP Parkour for G1

## 一句话定义

在 mjlab 中用仿真转移拟合动力学，为 G1 提供感知跟踪和独立的 AMP 目标跑酷训练入口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AMP | Adversarial Motion Priors | 动作窗风格判别 |
| BPTT | Backpropagation Through Time | 跨想象时间步反传 |
| ONNX | Open Neural Network Exchange | 策略导出格式 |

## 为什么重要

比较 [对抗运动先验](../methods/amp-reward.md)与[全身运动跟踪](../methods/whole-body-motion-tracking.md)时，要把训练任务、模型输入及评测协议对齐，否则同一个机器人平台也不能直接对比成功率。

## 核心原理

Render/Latent 参考跟踪均在已学模型中展开 32 步，不用 PPO。Render 对想象状态做深度射线投射，深度编码器由重建与价值辅助目标训练；Latent 让模型预测深度潜变量，并联训编码与重建。两路都阻断策略梯度进入深度编码器。独立的 AMP 目标跑酷任务将参考窗与近期仿真轨迹送入判别器；在策略更新时冻结动力学、判别器、终止头和 critic 权重，但保留输入梯度。

## 流程总览

```mermaid
flowchart LR
    A["仿真转移与参考窗"] --> B["动力学拟合与 AMP 判别"]
    B --> C["固定命令起点上的可微想象"]
    C --> D["任务和风格回报更新策略"]
    D --> A
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant E as train_parkour.py
    participant R as 跑酷训练 Runner
    participant S as mjlab 仿真
    participant W as 动力学与风格模型
    E->>R: 加载任务配置后调用 launch_training
    loop 训练迭代
        R->>S: 执行当前策略并采集数据
        S-->>R: 返回回放转移与近期动作窗口
        R->>W: 拟合动力学并以参考窗训练 AMP
        W-->>R: 冻结模型权重，展开想象并反传更新策略，随后拟合 critic
    end
```

## 工程实践与验证边界

作者在 RTX 3090、1,024 个环境、8,000 轮训练的跟踪任务中报告 Render 94.9%、Latent 96.9%。前者是 3 个评测种子各 256 环境，后者来自合并前运行的 128 环境，不能当作严格同口径比较；两者都不是 AMP 跑酷成绩。检查点可用于回放或 ONNX 导出，旧 Latent 世界模型状态不能按合并后实现续训。未核实 AMP 入口的量化成绩或真机数据。本次未运行训练或仿真。

## 局限与风险

CC BY-NC 4.0，部分复用组件各循上游 MIT。此为基于 supermimic_vibed 的社区实现，不是原论文或 LuBan 的官方代码。 源码审阅不等于运行训练、仿真或实机；在复现或接入前须核对动作和关节接口。

## 参考来源

- [固定版源码归档](../../sources/repos/instinctmj-supermimic.md)

## 关联页面
- [InstinctMJ 的 ACP + SuperMimic 社区实现](instinctmj-acp-supermimic.md)：高程与深度两路，另有 [BotWorld 地形接触数据](dataset-acp-g1-parkour-botworld.md)，不属于 ACP 原论文官方实现。

- [对抗运动先验](../methods/amp-reward.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [SuperMimic 原论文](./paper-supermimic.md)

## 推荐继续阅读

- [开发者文档与代码树](https://github.com/project-instinct/InstinctMJ/tree/f40bcf0f20123147f7c518ec6da989e511c4ec11)

### 2026-12-16 与其他实现复核

分支截至本次仍为 f40bcf0。Render 和 Latent 是深度视觉跟踪的两种想象接口；不要把这两个历史成功率当作下方 AMP 目标跑酷的成绩，也不要把 Latent 路线理解成冻结真值高程图 AE。

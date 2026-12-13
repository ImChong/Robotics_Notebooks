---
type: entity
project_id: shear-haptic-demonstration
arxiv: "2612.16675"
project: https://jdi-5701.github.io/SHEAR/
code: https://github.com/JDi-5701/SHEAR
status: complete
updated: 2026-12-13
tags: [paper, tactile, manipulation]
original:
  - ../../sources/papers/shear_haptic_demonstration_arxiv_2612_16675.md
sources:
  - ../../sources/papers/shear_haptic_demonstration_arxiv_2612_16675.md
related:
  - ../methods/tactile-impedance-control.md
  - ../tasks/manipulation.md
summary: "在 SpaceMouse 控制方向上，把压缩接触力呈现为旋钮阻力，帮助操作者采集会主动调力的示范。"
---

# SHEAR：用单自由度力反馈采集接触丰富的插装示范 | SHEAR: Shaping Contact-Rich Assembly Policies with 1-DOF Compressive Force Feedback at Demonstration Time

Junsheng Ding、Yaoshi Luo、Yanbing Liu、Weihang Li、Benjamin Busam、Michael Beetz（不来梅大学、慕尼黑工业大学、MCML）。arXiv v1，2026 年 12 月 10 日提交、12 月 11 日列入 cs.RO。

## 一句话定义

在 SpaceMouse 控制方向上，把压缩接触力呈现为旋钮阻力，帮助操作者采集会主动调力的示范。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| SCR | Stall Contact Ratio | 接触段中卡滞的比例 |

## 为什么重要

不带力反馈的遥操虽能完成插入，却可能给学习器留下大量抵着孔口继续推进的动作。

## 核心机制

投影实测力到命令方向，通过旋钮回馈阻力并控制推进量；同一专家分别采集两种接口示范，微调仿真预训练的策略。

```mermaid
flowchart LR
    A["SpaceMouse 命令与接触力"] --> B
    B["计算沿推进方向的压缩分量"] --> C
    C["旋钮呈现阻力和控制进度"] --> D
    D["采集示范并微调策略"]
```

## 实验与评测

表 I 的 9 种实物条件各测试 20 次；两种 BC 分别用同一专家 30 条成功示范，示教只含 Round-8 高摩擦、单位置。高摩擦三个圆柱成功率 80/70/85%，SpaceMouse 对照 65/45/55%。策略卡滞接触比例下降 40% 并非成功率多 40 个点。

## 与对照方法比较

六个高摩擦测试的峰值力更低，但低摩擦收益不是每项都一致；矩形偏航预对齐，不是任意姿态的六自由度插入。

## 工程实践与局限

一自由度反馈不等于完整力旋量回放。仓库提供硬件／ROS 2 桥接，不应未经验证直接复制设备限值。

## 源码运行时序图

静态核对 Apache-2.0 的 ROS 2 采集与旋钮桥接。机器人驱动及策略训练仍是外部环节。

```mermaid
sequenceDiagram
    participant S as SpaceMouse 驱动
    participant K as 旋钮 UDP 驱动
    participant T as SHEAR 遥操接口
    participant R as 外部机器人接口
    S->>T: 发布方向命令
    K->>T: 发布旋钮状态
    R->>T: 发布末端位姿和力测量
    T->>R: 发布更新后的末端目标
    T->>K: 发布旋钮阻力命令
    K->>K: 经 UDP 向 ESP32 转发
```

## 结论

SHEAR 的价值是改善示教过程中的力调节行为。验收除了成功率，还应检查接触力和卡滞，分别记录高、低摩擦工况。

## 关联页面

- [Tactile Impedance Control（基于触觉反馈的阻抗控制）](../methods/tactile-impedance-control.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

- [原文核对归档](../../sources/papers/shear_haptic_demonstration_arxiv_2612_16675.md) · [arXiv v1](https://arxiv.org/abs/2612.16675v1) · [PDF](https://arxiv.org/pdf/2612.16675v1) · [HTML](https://arxiv.org/html/2612.16675v1) · [作者资料](https://jdi-5701.github.io/SHEAR/) · [固定源码快照](https://github.com/JDi-5701/SHEAR/tree/f5fe59b69605c57692dfb233062a371b36bd1e4b)

## 推荐继续阅读

先对照§V-C 与表 I、卡滞接触比例，再检验本地输入、控制接口及测量口径是否与原文一致。

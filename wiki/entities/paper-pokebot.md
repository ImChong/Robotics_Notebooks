---
type: entity
project_id: pokebot
title_en: "PokeBot: Physics-Ready Digital Twins from a Phone and a Poke"
tags: [robotics, manipulation]
status: complete
updated: 2026-12-18
arxiv: "2612.25144"
code: https://github.com/curryabalone/PokeBot-Code
project: https://poke-it-bot.github.io/
original:
  - ../../sources/papers/pokebot.md
sources:
  - ../../sources/papers/pokebot.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/trajectory-optimization.md
summary: "用手机与力探针辨识交互物性"
---

# POKEBOT：用手机与力探针辨识交互物性

*PokeBot: Physics-Ready Digital Twins from a Phone and a Poke*

## 一句话定义

重建几何并提取物体运动，然后在仿真拟合交互参数。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB | Red Green Blue | 摄像机彩色观测 |
| DoF | Degrees of Freedom | 本体可独立控制的自由度 |
| VLA | Vision-Language-Action | 从感知与任务条件到动作的策略类别 |

## 为什么重要

同一物体至少保留独立推碰做验证，按静态几何、切向运动及旋转误差分开验收。

## 核心机制

手机 RGB-D 和同步推力读数 → 重建几何并提取物体运动 → 在仿真拟合交互参数 → 用留出推碰和机器人部署检验。

```mermaid
flowchart LR
  A["手机 RGB-D 和同步推力读数"] --> B["重建几何并提取物体运动"]
  B --> C["在仿真拟合交互参数"]
  C --> D["用留出推碰和机器人部署检验"]
```

## 实验与评测

35 个物体及关节部件的 404 次留出推碰中，相对 VLM 猜物性基线，运动预测误差下降 58%–72%；三种本体另有 129 次真机回合。

## 与其他工作对比

在 35 个物体及关节部件的 404 次留出推碰测试中（§4），PokeBot 相对仅凭单帧照片或推碰视频做零样本物性猜测的 VLM 基线，将运动预测误差降低 58%–72%；论文同时对照了仿真器默认资产库与无力传感纯视觉拟合，指出无力拟合在接触激励未知或摩擦–质量耦合时辨识误差更大。区别于只依赖视觉外观猜测物性或需要实验室专用动捕台的方法，PokeBot 通过手机 RGB-D 与低成本力探针同步标定交互参数，并在 3 种机器人本体的 129 次真机推/关门等任务上验证了仿真拟合参数的可迁移性。

## 源码运行时序图

源码固定至 [7f57e38](https://github.com/curryabalone/PokeBot-Code/tree/7f57e389def41f7881554bdcf45ecb00b7bd7d48)。`run_example.sh` 可在本地或 Slurm 链式执行。分支因自由刚体和关节部件而异，以下为共通的阶段概要。

```mermaid
sequenceDiagram
  autonumber
  participant R as 原始采集目录
  participant S as run_example.sh
  participant T as 感知与跟踪脚本
  participant F as 拟合与报告脚本
  R-->>S: 视频与工具记录
  S->>T: 同步、取帧、分割、追踪
  T-->>S: 位姿与接触相关记录
  S->>F: 分窗后拟合，汇总留出误差
  F-->>S: 拟合结果与留出片段
```


## 工程实践

同一物体至少保留独立推碰做验证，按静态几何、切向运动及旋转误差分开验收。未在本地运行训练或机器人评测。

## 局限与风险

降低推碰预测误差不等价于抓取成功率同比提高；识别能力取决于激励方向、传感器标定和可辨识性。

## 结论

35 个物体及关节部件的 404 次留出推碰中，相对 VLM 猜物性基线，运动预测误差下降 58%–72%；三种本体另有 129 次真机回合。

## 关联页面

- [相关方法：robot-simulation-scene-generation](../methods/robot-simulation-scene-generation.md)
- [相关方法：trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [一手资料核对记录](../../sources/papers/pokebot.md)
- [原文](https://arxiv.org/html/2612.25144v1) · [项目页](https://poke-it-bot.github.io/) · [作者仓库](https://github.com/curryabalone/PokeBot-Code)

## 推荐继续阅读

- [原始实验与实现细节](https://arxiv.org/html/2612.25144v1)

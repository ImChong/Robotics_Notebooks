---
type: entity
project_id: soft-vla
arxiv: "2612.28667"
tags: [paper, robotics, simulation]
status: complete
updated: 2026-12-21
summary: "用图像、任务条件和上一拍气压指令生成气压增量，不读关节真值也不依赖机载本体测量。"
original: ../../sources/papers/soft-vla-arxiv-2612-28667.md
sources:
  - ../../sources/papers/soft-vla-arxiv-2612-28667.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-visual-perception.md
---

# SOFT-VLA：无本体测量的软体机器人控制 / SOFT-VLA: Vision-Language-Action Policy for Proprioception-free Soft Robot Control and Continual Manipulation

## 一句话定义

用图像、任务条件和上一拍气压指令生成气压增量，不读关节真值也不依赖机载本体测量。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| MLP | Multilayer Perceptron | 处理状态或生成动作 |
| RDT | Robotics Diffusion Transformer | 扩散对照策略 |

## 为什么重要

柔性变形难用刚体关节观测表达；上一拍的控制命令能补充图像，但不是实测腔压。

## 核心机制

跟踪任务用未来目标图像，抓放用文本；视觉、条件和压力命令经融合构成 512D 或 768D 输入表示。动作头给 10×7 气压增量（六个臂腔、一夹爪）。执行 20 Hz，每次只用前五拍，名义重规划 4 Hz。

```mermaid
flowchart LR
  A["相机和任务及历史气压指令"] --> B["视觉语言和状态融合"]
  B --> C["十步气压增量"] --> D["执行前五步并重新观测"]
```

## 评测与对比

仿真六种留出形状，平均 1.60 mm；依次学习三物体抓放后达 83.3%。抓放 497 条成功示范按回合分割；三个随机初始化及分割配置。

## 工程实践

移植时单独验证气压限值与限速、相机延迟、命令与实测差异；保留旧任务回放抗遗忘。

## 局限与风险

MuJoCo 单一构型、三个物体；无实物精度验证。未核实独立代码。

## 结论

柔性变形难用刚体关节观测表达；上一拍的控制命令能补充图像，但不是实测腔压。 移植时单独验证气压限值与限速、相机延迟、命令与实测差异；保留旧任务回放抗遗忘。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：区分场景设计、仿真评测和独立实物验证。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：区分模型可观察量、参考坐标和仿真真值。

## 参考来源

- [论文原文](https://arxiv.org/html/2612.28667v1)
- [一手材料核对记录](../../sources/papers/soft-vla-arxiv-2612-28667.md)

## 推荐继续阅读

- [任务与场景的复现边界](../methods/robot-simulation-scene-generation.md)

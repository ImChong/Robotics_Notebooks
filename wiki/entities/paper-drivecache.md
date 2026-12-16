---
type: entity
project_id: drivecache
arxiv: "2608.16354"
project: https://github.com/Florian-yang/DriveCache
repository_owner: Florian-yang
tags: [paper, autonomous-driving, world-models, diffusion]
status: complete
updated: 2026-12-16
original: ../../sources/papers/drivecache.md
sources:
  - ../../sources/papers/drivecache.md
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-simulation-scene-generation.md
summary: "DriveCache 利用预先已知的自车位移与转角，为驾驶视频扩散模型分配特征缓存预算，推理中根据漂移刷新并重排后续去噪步。"
---

# DriveCache：用自车动作调度驾驶世界模型缓存 | DriveCache: Action-Aware Cache for Efficient Driving World Model Inference

## 一句话定义

DriveCache 在去噪前用规划自车轨迹估计各段连续复用的代价，再在去噪过程中根据实际特征漂移决定是否沿用缓存。它不改变生成器权重，也不减少采样步数。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| DP | Dynamic Programming | 在标定预算下选择可跳过主干计算的步骤 |
| PSNR | Peak Signal-to-Noise Ratio | 本文与同随机种子的全计算生成结果比较 |
| ADE | Average Displacement Error | 轨迹与真实自车轨迹之间的平均位移误差 |

## 为什么重要

停车和转弯造成的视角变化不同，沿用上一步特征的代价也不同。轨迹在第一步去噪之前就已知；利用它可以事先分配计算，再让运行时检查捕捉轨迹不能预测的内容变化。

## 核心机制

1. 在低运动与转弯锚点上估计连续复用对终端潜变量的响应，以规划平移和旋转插值；将连续区间响应变为非负增量代价。
2. DP 按去噪步、复用次数和缓存龄状态计算，在预算内最大化合法跳算次数。首步全算，复用不可跨专家或推理调用边界。
3. 复用前检查当前主干输入与缓存生成时输入的归一化漂移；超阈值或预算则全算、刷新并用余量重排尚未执行的后缀。已执行前缀不回滚。
4. 姿态变化超出标定支持域时回退全计算；A14B 高噪声专家、Epona 自回归上下文及轨迹头不复用。

```mermaid
flowchart LR
  A[两个运动锚点离线标定] --> B[按自车规划轨迹插值]
  P[平移与转角] --> B
  B --> C[DP 生成复用计划]
  C --> D{本步计划复用且漂移与预算通过}
  D -->|是| E[复用主干残差并完成该采样步]
  D -->|否| F[全算并刷新缓存]
  F -->|否决复用时| G[重排未执行后缀]
  G --> D
  E --> H[继续去噪至视频输出]
  F --> H
```

## 实验与评测

| 设置 | 加速比（对同主干全计算） | 质量 |
| --- | --- | --- |
| DrivingGen / Wan2.2 5B | 1.84×（9.79 s） | 34.744 dB PSNR |
| DrivingGen / Wan2.2 A14B | 1.97×（83.10 s） | 32.778 dB，TeaCache 30.742 dB |
| nuScenes / Epona | 1.89×（39.55 s） | 0.140 LPIPS |

单张 H20、批量 1；DrivingGen 为 222 场景各 10 种子，Epona 为 150 个验证场景。Wan 缓存方法比较时每片主干跳算数相差不超过一次。5B 固定实际复用 21/40 时，去掉 DP 的 PSNR 为 33.982 dB，去掉漂移否决为 34.512 dB。

## 与其他工作对比

TeaCache 等运行时方法依据当前去噪信号决定复用；DriveCache 先用规划轨迹决定如何分配，再以运行时漂移修正。A14B 上两种方案表中均为 1.97×（四舍五入），质量差 +2.036 dB；并不意味着在所有主干更快或所有指标都占优。

## 工程实践

接入时明确缓存残差位置、条件引导分支及最大复用龄；记录实际跳算次数、刷新次数和完整端到端延迟，分别验收图像与轨迹指标。离线无训练不等于无成本：单 H20 标定三个配置分别约 4、9、16 分钟。官方仓库 README 标为代码待发布，图为论文机制，并非源码运行时序；未复跑。

## 局限与风险

PSNR 反映与同种子全计算生成的接近程度，不等于与真实视频吻合。轨迹指标是离线生成评测，不是道路闭环、安全性或车载实时部署证明。候选路线超出标定支持时回退全算。

## 结论

DriveCache 把可预知的自车运动与实际去噪漂移用于同一个复用计划，适合作为驾驶视频生成端的推理加速方法，而不是驾驶策略本身。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)

## 参考来源

- [论文全文与作者仓库核对记录](../../sources/papers/drivecache.md)

## 推荐继续阅读

- 阅读论文方法中的式 8–12，再对照表 1–4 的计算匹配、消融和 A14B 专家路由对照。

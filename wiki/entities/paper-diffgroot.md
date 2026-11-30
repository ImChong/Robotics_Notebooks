---
type: entity
project_id: diffgroot
arxiv: "2611.32665"
tags: [paper, robotics, sjtu]
status: complete
updated: 2026-11-30
summary: "用可微的动作条件世界模型替代训练期不可微仿真，将真实执行意图对应的身体误差反传给高层 VLA。"
original:
  - ../../sources/papers/diffgroot_arxiv_2611_32665.md
sources:
  - ../../sources/papers/diffgroot_arxiv_2611_32665.md
related:
  - ../methods/vla.md
  - ../tasks/loco-manipulation.md
  - ./nvidia-sonic.md
  - ../../roadmap/depth-bfm.md
---

# 让全身执行误差训练人形 VLA / DiffGR00T: Execution-Aware Differentiable Training for Humanoid Whole-Body Vision-Language-Action Models

## 一句话定义

用可微的动作条件世界模型替代训练期不可微仿真，将真实执行意图对应的身体误差反传给高层 VLA。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action Model | 视觉语言动作模型 |
| WBC | Whole-Body Control | 全身控制 |
| BFM | Behavior Foundation Model | 预训练运动行为基础模型 |

## 核心信息

- **作者／机构：** Sichen Wu 等；上海交通大学团队
- **提交／版本：** 11 月 24 日，v2 11 月 25 日；[arXiv:2611.32665v2](https://arxiv.org/abs/2611.32665v2)
- **公开实现：** 未核实 DiffGR00T 专用可运行实现；论文引用的 GR00T 上游仓库不代表本方法开源。

## 为什么重要

仅模仿示范动作会忽略跟踪器与全身动力学造成的动作偏差。

## 核心原理

1. 固定视觉语言骨干和运控模型，只更新动作头；先用仿真采样训练一步状态增量模型。
2. 滚动中把 VLA 中间动作交给冻结的 SONIC，保留推进身体状态的梯度，但不更新跟踪器。
3. 在 40 步动作块中，通过 4 步流匹配采样器对 H=10 的可微滚动反传，使用仅训练期的固定尾部价值估计；部署不需要世界模型或价值估计器。

## 流程总览

```mermaid
flowchart LR
  A["GR00T 观测输入"] --> B
  B["流匹配动作采样"] --> C
  C["冻结 SONIC"] --> D
  D["可微动力学滚动"] --> E
  E["执行损失更新动作头"]
```

## 源码运行时序图

不适用。未核实 DiffGR00T 专用可运行实现；论文引用的 GR00T 上游仓库不代表本方法开源。

## 实验与评测

HumanoidArena 四项仿真任务平均成功率从监督基座 59.2% 到 71.7%，提升 12.5 个百分点；每项 60 个配对回合；每成功回合所耗仿真步数从 3,102 降至 2,490。

## 结论

用可微的动作条件世界模型替代训练期不可微仿真，将真实执行意图对应的身体误差反传给高层 VLA。

- 先做冻结基线，用相同输入、同一跟踪器和相同评测初始条件，再单独比较可微滚动目标。
- SONIC 在此是冻结运控层；训练更新的是上游 GR00T 动作头，不是再训练运动跟踪器。
- 定量收益来自仿真。作者用目标场景 G1 数据适配后以 50 Hz、20 步重规划展示四条真机序列，未报告真机成功率或零样本性能。执行目标覆盖 29 个身体关节，不直接优化 14 个手指通道；物体与接触动力学也不在代理状态中。

## 与其他工作对比

- [SONIC](nvidia-sonic.md)：SONIC 在此是冻结运控层；训练更新的是上游 GR00T 动作头，不是再训练运动跟踪器。

## 工程实践

先做冻结基线，用相同输入、同一跟踪器和相同评测初始条件，再单独比较可微滚动目标。

## 局限与风险

定量收益来自仿真。作者用目标场景 G1 数据适配后以 50 Hz、20 步重规划展示四条真机序列，未报告真机成功率或零样本性能。执行目标覆盖 29 个身体关节，不直接优化 14 个手指通道；物体与接触动力学也不在代理状态中。

## 关联页面

- [方法背景](../methods/vla.md)
- [相关任务](../tasks/loco-manipulation.md)
- [学习路线 Stage 4](../../roadmap/depth-bfm.md)

## 参考来源

- [原文核验与版本归档](../../sources/papers/diffgroot_arxiv_2611_32665.md)


## 推荐继续阅读

- [原文入口](https://arxiv.org/abs/2611.32665v2) · [PDF](https://arxiv.org/pdf/2611.32665v2) · [HTML](https://arxiv.org/html/2611.32665v2)

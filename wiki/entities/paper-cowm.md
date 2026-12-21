---
type: entity
project_id: cowm
arxiv: "2612.28519"
status: complete
updated: 2026-12-21
tags: [paper, robotics, manipulation, world-models]
summary: "按算力预算做动作一致的潜空间规划，将感知或目标表示转为可执行的闭环控制计划。"
original: ../../sources/papers/cowm-arxiv-2612-28519.md
sources:
  - ../../sources/papers/cowm-arxiv-2612-28519.md
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-visual-perception.md
---

# CoWM：按算力预算做动作一致的潜空间规划 / Budget-Adaptive Latent Planning with Action-Coherent World Model

## 一句话定义

共享视觉编码器与 DiT：流匹配动作头从当前及目标观测提案，动作条件潜变量头并行预测候选后果。训练将部分记录动作换成动作头估计，后果目标仍来自记录，且阻断该处梯度。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 将感知和任务条件转为动作 |
| WAM | World Action Model | 将未来预测与动作建模关联 |
| RGB | Red Green Blue | 相机的彩色帧输入 |

## 为什么重要

接口选错时，增加推理预算未必能改善控制。共享视觉编码器与 DiT：流匹配动作头从当前及目标观测提案，动作条件潜变量头并行预测候选后果。训练将部分记录动作换成动作头估计，后果目标仍来自记录，且阻断该处梯度。

## 核心机制

同一组权重有直接执行、并行筛选和少量梯度细化三种方式。调优流积分步数 S、候选数 N、细化步数 K，根据目标硬件测得的完整决策延迟选配置。

```mermaid
flowchart LR
  A["当前和目标图像"] --> B["流匹配提案与潜状态预测"]
  B --> C["按预算选择直接执行筛选或细化"]
  C --> D["执行动作并读新观测"]
  D --> A
```

## 评测与对比

标准基准上 Selection 平均成功率 98.25%；跨四种平台决策延迟相对 LeFlow 快 2.87–9.23 倍。论文的八项任务含标准与扩展任务，98.25% 不代表八项全集。

## 工程实践

先分别记录观测更新、模型决策和命令发送的时间戳，再测试短动作块闭环与长时程成功率；不要用单个模型计时替代整机延迟。性能随硬件、候选池和目标代价变化。延迟拟合用于选配置，不保证尾延迟或电机环时序；没有真机实测结论。

## 局限与风险

性能随硬件、候选池和目标代价变化。延迟拟合用于选配置，不保证尾延迟或电机环时序；没有真机实测结论。 核对时未验证公开可运行实现和配套权重，不把论文或项目演示当作复现。

## 关联页面

- [世界模型](../methods/generative-world-models.md)：区分未来信息与实际执行的动作。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：分清视觉输出、任务坐标和控制输入。

## 参考来源

- [作者论文与补充材料](https://arxiv.org/html/2612.28519v1)
- [一手资料核对笔记](../../sources/papers/cowm-arxiv-2612-28519.md)

## 推荐继续阅读

- [世界模型建模与评测](../methods/generative-world-models.md)

## 结论

标准基准上 Selection 平均成功率 98.25%；跨四种平台决策延迟相对 LeFlow 快 2.87–9.23 倍。论文的八项任务含标准与扩展任务，98.25% 不代表八项全集。

---
type: entity
project_id: spikewam-closed-loop
arxiv: "2612.28804"
project: https://empactlab.github.io/SpikeWAM/
status: complete
updated: 2026-12-21
tags: [paper, robotics, manipulation, world-models]
summary: "用脉冲世界动作模型高效做闭环规划，将感知或目标表示转为可执行的闭环控制计划。"
original: ../../sources/papers/spikewam-closed-loop-arxiv-2612-28804.md
sources:
  - ../../sources/papers/spikewam-closed-loop-arxiv-2612-28804.md
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-visual-perception.md
---

# SpikeWAM：用脉冲世界动作模型高效做闭环规划 / Spiking World-Action Model for Efficient Closed-Loop Planning

## 一句话定义

冻结视觉编码器增量编码新帧；目标条件脉冲逆模型提出动作序列，循环前向模型展开潜状态并给候选评分，固定预算只修改尚未执行的后缀。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 将感知和任务条件转为动作 |
| WAM | World Action Model | 将未来预测与动作建模关联 |
| RGB | Red Green Blue | 相机的彩色帧输入 |

## 为什么重要

接口选错时，增加推理预算未必能改善控制。冻结视觉编码器增量编码新帧；目标条件脉冲逆模型提出动作序列，循环前向模型展开潜状态并给候选评分，固定预算只修改尚未执行的后缀。

## 核心机制

Spike Population Search 用首脉冲采样与膜状态更新重分配搜索；观测迟到时仍可基于当前计划细化，不等于忽略真实观测。

```mermaid
flowchart LR
  A["增量编码观测"] --> B["逆模型提案与前向潜状态评分"]
  B --> C["固定预算只修订未执行后缀"]
  C --> D["执行动作并读新观测"]
  D --> A
```

## 评测与对比

四项 LeWM 目标任务成功率 95.8–100%。相对默认规划器想象转移少 43.9 倍，模型化能耗低 581 倍；不是设备电表数据。

## 工程实践

先分别记录观测更新、模型决策和命令发送的时间戳，再测试短动作块闭环与长时程成功率；不要用单个模型计时替代整机延迟。十步观测延迟下 PushT 与 Reacher 仍有 92.8–93.6% 成功率，局限于作者设置。与 arXiv:2612.09558 同名工作不同；未核实独立可跑的研究代码。

## 局限与风险

十步观测延迟下 PushT 与 Reacher 仍有 92.8–93.6% 成功率，局限于作者设置。与 arXiv:2612.09558 同名工作不同；未核实独立可跑的研究代码。 项目页的 Code 链接指向 [EmPACTLab/SpikeWAM](https://github.com/EmPACTLab/SpikeWAM)，核对时只有静态资源、配置标记和项目网页，并未提供训练或推理实现。

## 关联页面

- [世界模型](../methods/generative-world-models.md)：区分未来信息与实际执行的动作。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：分清视觉输出、任务坐标和控制输入。

## 参考来源

- [作者论文与补充材料](https://arxiv.org/html/2612.28804v1)
- [一手资料核对笔记](../../sources/papers/spikewam-closed-loop-arxiv-2612-28804.md)

## 推荐继续阅读

- [世界模型建模与评测](../methods/generative-world-models.md)

## 结论

四项 LeWM 目标任务成功率 95.8–100%。相对默认规划器想象转移少 43.9 倍，模型化能耗低 581 倍；不是设备电表数据。

---
type: entity
project_id: touchmeter
arxiv: "2612.17163"
project: https://zijian-wu.github.io/TouchMeter/
status: complete
updated: 2026-12-13
tags: [paper, tactile, reinforcement-learning]
original:
  - ../../sources/papers/touchmeter_arxiv_2612_17163.md
sources:
  - ../../sources/papers/touchmeter_arxiv_2612_17163.md
related:
  - ../methods/tactile-impedance-control.md
  - ../methods/reinforcement-learning.md
summary: "用触觉变化和夹爪事件给进度模型补中间监督，减少把机械臂空移动当作任务进展。"
---

# TouchMeter：用物理交互事件监督机器人奖励模型 | TouchMeter: Grounding Robotic Reward Models in Physical Interaction Events

Zijian Wu、Mazeyu Ji、Yuelei Li 等（南京大学、SIMATE、Caltech、复旦大学、南方科技大学、上海交通大学、香港科技大学）。arXiv v1，2026 年 12 月 10 日提交、12 月 11 日列入 cs.RO。

## 一句话定义

用触觉变化和夹爪事件给进度模型补中间监督，减少把机械臂空移动当作任务进展。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| TBE | Tactile Bridge Encoder | 触觉桥接编码器 |

## 为什么重要

时间进度标签可能错过耗时短、动作很小的接触或抓稳时刻。

## 核心机制

对有光学触觉的片段提取接触关键帧，无触觉时用夹爪状态变化作为近似；训练跨模态 Tactile Bridge Encoder，奖励模型联合预测进度、事件与下一事件倒计时。 冻结 TBE 后接入 Qwen3.5-4B。

```mermaid
flowchart LR
    A["视觉、触觉或夹爪状态"] --> B
    B["提取并标记交互事件"] --> C
    C["预训练触觉桥接编码器"] --> D
    D["预测进度与事件"]
```

## 实验与评测

表 4 纯 RGB 的 RBM-EVAL OOD 分类中，VOC-last 0.95、Kendall τₐ 0.74；后一指标度量各轨迹结果质量排序，不是单轨进度误差或控制成功率。 3.84M 操作记录、1.50M 事件索引记录和 5.3M 预训练窗口属于不同统计单位，不能相加或当成触觉采集量。

## 与对照方法比较

有触觉训练与部署依赖触觉是两回事；作者同时报告纯 RGB 推理与光学触觉对小动作抓取的额外帮助。

## 工程实践与局限

夹爪运动只是接触的代理信号。论文承诺发布代码、模型与数据，未核实可运行公开版本。

## 结论

选择奖励模型时要单独评估它能否识别接触进展和终局失败。奖励排序改善后仍需验证策略闭环行为。

## 关联页面

- [Tactile Impedance Control（基于触觉反馈的阻抗控制）](../methods/tactile-impedance-control.md)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)

## 参考来源

- [原文核对归档](../../sources/papers/touchmeter_arxiv_2612_17163.md) · [arXiv v1](https://arxiv.org/abs/2612.17163v1) · [PDF](https://arxiv.org/pdf/2612.17163v1) · [HTML](https://arxiv.org/html/2612.17163v1) · [作者资料](https://zijian-wu.github.io/TouchMeter/)

## 推荐继续阅读

先对照表 4、终点评测协议及模态消融，再检验本地输入、控制接口及测量口径是否与原文一致。

---
type: entity
project_id: vaga
tags: [paper, vla, subtask, annotation, robot-data, world-model]
status: complete
updated: 2026-12-12
arxiv: "2612.13611"
project: https://hu-zijing.github.io/VAGA/
code: https://github.com/hu-zijing/VAGA
summary: "把视频中的动作事件边界用作子任务注释的时间锚，再分别评测标注与下游训练"
original: ../../sources/papers/vaga_arxiv_2612_13611.md
sources:
  - ../../sources/papers/vaga_arxiv_2612_13611.md
  - ../../sources/repos/vaga.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/vla.md
  - ../methods/generative-world-models.md
---

# VAGA：给机器人视频标出动作边界与子任务 | VAGA: Towards Scalable Subtask Supervision for Robot Foundation Models

## 一句话定义

先找夹爪等机器人部位的运动变化边界，再让视觉语言模型根据关键帧聚合动作事件和生成子任务指令。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| VAGA | Visual Action-Grounded subtask Annotation | 使用视觉动作信号的子任务标注 |
| ABD | Action Boundary Detection | 边界检测器，仅输出动作事件 |
| tIoU | temporal Intersection over Union | 时间区间交并比 |

## 为什么重要

整段示范的一句语言标签无法指出哪个动作在什么时候开始；均匀取帧也常错过很短的夹爪开合或手臂转折。

## 核心原理

**机构**：浙江大学、XIRRA AI、南洋理工大学、新加坡国立大学。

图像中提取夹爪与其他机器人部位动作，识别转折并切成事件；从事件边界及邻近时间采样做带时间标记的拼图，让 VLM 归并并命名子任务。VAGA-ABD 是独立学习的多视角边界备选，不等同于全套 VLM 标注，也不需要机械臂动作日志来找这些视频边界。

## 流程总览

```mermaid
flowchart LR
  A[同步多视角机器人视频] --> B[分割细粒度动作事件]
  B --> C[边界关键帧与邻近上下文]
  C --> D[VLM 合并事件并标注子任务]
  D --> E[高层策略和低层 VLA 监督]
  D --> F[独立子任务未来图像预测]
```

## 实验与评测

- 150 段、13 个来源、22 个具身与末端执行器组、712 项人工子任务。Table 1：时间标注 mIoU 64.51%，最佳对照 Flora 54.27%；F1@0.5 为 65.57%，并非机器人成功率。
- Table 2：RoboTwin 50 项任务的 clean/random 合计 500 回合，VAGA 标注训练的策略成功率 39.0%，整段指令为 35.4%。另有世界模型以真实起帧逐个预测子任务末图的实验，不是闭环滚动或真机。

## 与其他工作对比

统一所用 VLM 的标注对照包含直接均匀取帧、Refiner、RoboAtom 和 Flora。VAGA 的干预集中在事件定位与边界关键帧，不是更换评测判定器。

## 源码运行时序图

固定源码实际覆盖的 ABD 路径，参见[代码归档](../../sources/repos/vaga.md)；不含 VLM 聚合：

```mermaid
sequenceDiagram
  participant C as vaga-abd CLI
  participant L as load_model
  participant P as predict_record
  participant B as BoundaryModel
  participant O as save_prediction
  C->>L: 加载 config 和 safetensors
  C->>P: 传主视角及可用腕视角记录
  P->>B: 逐窗口送入含上下文的视频帧与视角掩码
  B-->>P: 保留核心帧的逐帧边界分数
  P-->>C: 完整记录分数
  C->>O: 取超过阈值的局部峰并写事件 JSON 和 NPZ
```

## 工程实践

已公开边界推理与时间标注评测代码；README 仍把视觉动作提取、事件聚合列为待办。不要把 VAGA-ABD 输出的动作事件 JSON 作为已有文字子任务输出，也不要用主干权重替代论文下游模型。

## 局限与风险

边界切法在人工之间也可能有差异；报告的下游提升来自指定仿真协议，不能外推到真机或所有长任务。

## 结论

把视频中的动作事件边界用作子任务注释的时间锚，再分别评测标注与下游训练；应按原论文的输入、评测和运行条件解读。

## 关联页面

- [机器人学习数据链](../methods/robot-learning-data-pipelines.md)
- [视觉语言动作模型](../methods/vla.md)
- [生成式世界模型](../methods/generative-world-models.md)

## 参考来源

- [arXiv:2612.13611v1](https://arxiv.org/abs/2612.13611v1)
- [官方全文归档](../../sources/papers/vaga_arxiv_2612_13611.md)
- [作者项目页](https://hu-zijing.github.io/VAGA/)
- [固定源码归档](../../sources/repos/vaga.md)
- [VAGA-ABD 模型卡](https://huggingface.co/zj-hu/VAGA-ABD) · [VAGA-Bench 数据卡](https://huggingface.co/datasets/zj-hu/VAGA-Bench)

## 推荐继续阅读

- [机器人学习数据链](../methods/robot-learning-data-pipelines.md)
- [论文作者项目页](https://hu-zijing.github.io/VAGA/)

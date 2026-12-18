---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "生成式残差骨干直接回归抓取图；用两倍角的正余弦表达夹爪 180° 等价。"
project_id: gr-convnet
arxiv: "1909.04810"
code: "https://github.com/skumra/robotic-grasping"
original:
  - ../../sources/papers/shenlan-course-gr-convnet.md
sources:
  - ../../sources/papers/shenlan-course-gr-convnet.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/robot-visual-perception.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# GR-ConvNet：生成式残差抓取预测 / Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network

## 一句话定义

生成式残差骨干直接回归抓取图；用两倍角的正余弦表达夹爪 180° 等价。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| GR-ConvNet | Generative Residual Convolutional Neural Network | 带残差骨干的生成式抓取网络 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["RGB-D"]
  N1["残差编码解码"]
  N2["密集质量、角度和宽度"]
  N3["选抓与执行"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

Cornell/Jacquard 的图像矩形命中和真实抓取成功率分开；论文亦报告不同物体组的机器人实验。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

图像分数并不保证三维可达或接触稳定；课程指定项目不是仓库官方实验的同义词。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-gr-convnet.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。

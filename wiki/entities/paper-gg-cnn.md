---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "不对候选矩形逐个打分；生成密集的夹爪抓取图，利用最新腕部观测改动作。"
project_id: gg-cnn
arxiv: "1804.05172"
code: "https://github.com/dougsm/ggcnn"
original:
  - ../../sources/papers/shenlan-course-gg-cnn.md
sources:
  - ../../sources/papers/shenlan-course-gg-cnn.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/visual-servoing.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# GG-CNN：生成式平面抓取与闭环 / Closing the Loop for Robotic Grasping: A Real-time, Generative Grasp Synthesis Approach

## 一句话定义

不对候选矩形逐个打分；生成密集的夹爪抓取图，利用最新腕部观测改动作。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| GG-CNN | Generative Grasping Convolutional Neural Network | 回归密集抓取图 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["腕部深度"]
  N1["每像素质量、朝向、宽度"]
  N2["选优"]
  N3["视觉伺服反复更新"]
  N0 --> N1 --> N2 --> N3
```

## 工程实践

论文报告未见对抗形状物体集 83%、家用物体集 88%、动态杂乱条件 81%；各自是作者设定，不与 Cornell 图像准确率直接对比。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

平面夹爪先验不覆盖任意空间进给角；深度阴影及夹爪碰撞仍需独立检查。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [visual-servoing](../methods/visual-servoing.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-gg-cnn.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。

---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "把颜色和几何在同一个像素位置融合，不把整个实例压成一个全局特征后再融合；最高置信候选经学得的残差更新，而不是必跑 ICP。"
project_id: densefusion
arxiv: "1901.04780"
code: "https://github.com/j96w/DenseFusion"
original:
  - ../../sources/papers/shenlan-course-densefusion.md
sources:
  - ../../sources/papers/shenlan-course-densefusion.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/robot-visual-perception.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# DenseFusion：像素与点云密集融合 / DenseFusion: 6D Object Pose Estimation by Iterative Dense Fusion

## 一句话定义

把颜色和几何在同一个像素位置融合，不把整个实例压成一个全局特征后再融合；最高置信候选经学得的残差更新，而不是必跑 ICP。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RGB-D | Red, Green, Blue and Depth | 已配准的彩色与深度 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["对齐 RGB-D"]
  N1["RGB 像素特征与对应三维点"]
  N2["逐点位姿候选与置信度"]
  N3["迭代更新"]
  N0 --> N1 --> N2 --> N3
```

## 源码运行时序图

按 [固定源码 f7af2d9](https://github.com/j96w/DenseFusion/tree/f7af2d99a38890183fe1c97d84f6bf1488a175f5) 静态核对 `tools/eval_ycb.py；lib/network.py`。这是 YCB 离线评测，未调用真实抓手。

```mermaid
sequenceDiagram
  participant I as 输入和入口
  participant M as 核心处理
  participant O as 结果与输出
  I->>M: 读取 RGB-D 及 PoseCNN 离线掩码/实例区域并反投影
  M->>M: PoseNet 预测四元数、偏移及置信度，取最高置信候选
  M-->>O: PoseRefineNet 默认迭代两次，组合变换并写前后预测 MAT
```

## 工程实践

LineMOD、YCB-Video 的位姿指标和真实机器人清台抓取是不同测试；先做实例分割再估姿。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

同掩码的表 1 比较中，精化使 YCB-Video 的 ADD-S 小于 2 cm 的比例由 93.2% 到 96.8%；AUC 从 93.0 到 93.1。作者在 Toyota HSR 上对五个已知物体各尝试 12 次清台抓取，成功率为 73%，没有单报验证放置效果。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

深度空洞、遮挡和 RGB-D 未对齐会破坏输入；训练与物体模型条件不同于 FoundationPose。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-densefusion.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。

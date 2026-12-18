---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "共享渲染式比较、细化与评分结构；无 CAD 设定利用参考图像建立物体表示，并非无参考输入。跟踪从上一帧估计出发，初始化须比较多候选。"
project_id: foundationpose
arxiv: "2312.08344"
code: "https://github.com/NVlabs/FoundationPose"
original:
  - ../../sources/papers/shenlan-course-foundationpose.md
sources:
  - ../../sources/papers/shenlan-course-foundationpose.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/robot-visual-perception.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# FoundationPose：新物体 6D 初始化与追踪 / FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects

## 一句话定义

共享渲染式比较、细化与评分结构；无 CAD 设定利用参考图像建立物体表示，并非无参考输入。跟踪从上一帧估计出发，初始化须比较多候选。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| CAD | Computer-Aided Design | 已知物体几何的一种来源 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["物体网格或参考视图 + RGB-D"]
  N1["渲染候选"]
  N2["位姿细化与排序"]
  N3["后续帧跟踪"]
  N0 --> N1 --> N2 --> N3
```

## 源码运行时序图

按 [固定源码 a1b694b](https://github.com/NVlabs/FoundationPose/tree/a1b694b83e633c2cb6115b9063d940a687759392) 静态核对 `run_demo.py；estimater.py`。作者有 CAD 的示例，未检查硬件。有效深度点少于四个时走初始化的提前返回分支，不能当可靠姿态。

```mermaid
sequenceDiagram
  participant I as 输入和入口
  participant M as 核心处理
  participant O as 结果与输出
  I->>M: 首帧读彩色、深度和掩码；调用 register
  M->>M: 构造姿态假设，PoseRefinePredictor.predict 后由 ScorePredictor.predict 排序
  M-->>O: 保存 pose_last；后续 track_one 只细化并写 ob_in_cam 文本
```

## 工程实践

论文分别测 model-based 与 model-free，以及检测和追踪；不同模式的频率不能互换。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

无 CAD 分支通常使用 16 张带标定 RGB-D 参考并优化目标自己的神经场；共享位姿网络无需为每物体微调，不等于零参考。RTX 3090 单对象初始化约 1.3 s，成功初始化后的纯细化跟踪约 32 Hz。YCB-Video 的该设定用扰动过的真值框，不是开放场景自动检测结果。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

遮挡丢跟踪时需重定位；运行前要校准深度、内参和物体系，不是开箱即用的抓取控制器。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [robot-visual-perception](../methods/robot-visual-perception.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-foundationpose.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。

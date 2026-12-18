---
type: entity
tags: [robotics, curriculum, manipulation]
status: complete
updated: 2026-12-18
summary: "NBMOD（Noisy Background Multi-Object Dataset）收录 31,500 张 RGB-D 图像、20 类水果；论文用 Rotation Anchor Mechanism（RAM）编码旋转的抓取候选。"
project_id: nbmod
arxiv: "2306.10265"
code: "https://github.com/kmittle/Grasp-Detection-NBMOD"
original:
  - ../../sources/papers/shenlan-course-nbmod.md
sources:
  - ../../sources/papers/shenlan-course-nbmod.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/embodied-agent-benchmarking.md
  - ../overview/shenlan-robot-grasping-manipulation-curriculum.md
---

# NBMOD：有背景干扰的目标抓取数据 / NBMOD: Find It and Grasp It in Noisy Background

## 一句话定义

NBMOD（Noisy Background Multi-Object Dataset）收录 31,500 张 RGB-D 图像、20 类水果；论文用 Rotation Anchor Mechanism（RAM）编码旋转的抓取候选。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| NBMOD | Noisy Background Multi-Object Dataset | 带背景干扰的 RGB-D 抓取数据 |

## 为什么重要

作为课程中的具体对照案例，先确认数据与动作定义，再拿对应的评测做横向比较。

## 核心原理


```mermaid
flowchart LR
  N0["RGB-D、目标与抓取标签"]
  N1["简单单物体、干扰单物体、多目标分组"]
  N2["训练与验证"]
  N0 --> N1 --> N2
```

## 工程实践

应在三组布景各自报告结果；论文中的检测准确率不是实际取物成功率。

## 评测与对比

优先按上述设置理解证据。此处是原文或公开文档的对照笔记，未独立运行代码、仿真或真机。

## 原文核对与使用边界

SSS/NSS/MOS 分别含 13,500／13,000／5,000 张图像。量化测试只用 SSS/NSS 各 500 张；RAGT-3/3 的 99.0% 是两组判矩形命中结果，MOS 无该量化结果，也不是机器人取物成功率。

## 局限与风险

重点核对任务设置、传感输入和执行判据是否与原文相同。

## 结论

水果域、背景扰动、标注方式会左右泛化；不是通用 6DoF 抓取基准。

## 关联页面

- [grasp-pose-estimation](../methods/grasp-pose-estimation.md)
- [embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [一手来源归档与核对范围](../../sources/papers/shenlan-course-nbmod.md)

## 继续阅读

回到[机器人抓取与操作：八章课表](../overview/shenlan-robot-grasping-manipulation-curriculum.md)，比较同一章下的互补方案。

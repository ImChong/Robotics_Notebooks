---
type: entity
project_id: brill-lidar-locomotion
arxiv: "2612.16671"
status: complete
updated: 2026-12-13
tags: [paper, humanoid, locomotion, lidar]
original:
  - ../../sources/papers/brill_lidar_locomotion_arxiv_2612_16671.md
sources:
  - ../../sources/papers/brill_lidar_locomotion_arxiv_2612_16671.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/humanoid-locomotion.md
summary: "把不可靠的地形绝对高度和局部可走几何分开建模，用机载 LiDAR 支撑感知行走。"
---

# BriLL：缩小人形运动中 LiDAR 高度图的仿真与实机差异 | BriLL: Bridging the Perception Gap in LiDAR Height Maps for Humanoid Locomotion

Yiwen Wang、Sicen Li、Xikun Liu 等（浙江大学、云深处科技等）。arXiv v1，2026 年 12 月 10 日提交、12 月 11 日列入 cs.RO。

## 一句话定义

把不可靠的地形绝对高度和局部可走几何分开建模，用机载 LiDAR 支撑感知行走。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| LiDAR | Light Detection and Ranging | 建局部高度图的激光测距 |

## 为什么重要

点云噪声、遮挡和里程计漂移会改变真实高度图，尤其容易影响台阶、障碍与缝隙上的落脚。

## 核心机制

对局部地图减均值以去整体高程偏移，与本体感知历史编码；仿真训练用干净图重建作为辅助任务。机载侧做多帧融合、踏面结构补全与高频位姿对齐。

```mermaid
flowchart LR
    A["多帧 LiDAR 点云"] --> B
    B["建图补全与位姿对齐"] --> C
    C["移除统一高程偏移"] --> D
    D["融合本体历史并控制行走"]
```

## 实验与评测

作者对五种地形分别报告仿真通过率和速度 RMSE；特别指出直接用重建图会在离散障碍和缝隙上退化。全尺寸人形完成多类零样本实机演示，包括积水和夜间。

## 与对照方法比较

理想地图对照、直接重建图与潜表征是三种输入契约，不应拿理想仿真成绩代替真实跑测。

## 工程实践与局限

去均值不能修复局部几何误差或航向漂移。补充视频为示范，未核实公开训练或部署代码。

## 结论

优先把整体高度偏移、局部地图破损和时延分开注入测试；BriLL 针对的是其中不同层级的误差，不是万能地图修正器。

## 关联页面

- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)

## 参考来源

- [原文核对归档](../../sources/papers/brill_lidar_locomotion_arxiv_2612_16671.md) · [arXiv v1](https://arxiv.org/abs/2612.16671v1) · [PDF](https://arxiv.org/pdf/2612.16671v1) · [HTML](https://arxiv.org/html/2612.16671v1) · [作者资料](https://youtu.be/Fq-KC2Ob_04)

## 推荐继续阅读

先对照仿真地形消融、图 5、实机验证，再检验本地输入、控制接口及测量口径是否与原文一致。

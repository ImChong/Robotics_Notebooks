---
type: entity
project_id: d2slam
arxiv: "2211.01538"
venue: "IEEE Transactions on Robotics, 2024"
code: https://github.com/HKUST-Aerial-Robotics/D2SLAM
tags: [paper, slam, multi-robot, hkust, vio]
status: complete
updated: 2026-12-10
summary: "用近场 D²VINS 提高共享视野下的相对定位精度，以远场 D²PGO 维护跨机器人轨迹的全局一致性。"
sources:
  - ../../sources/papers/d2slam-arxiv-2211-01538.md
original: ../../sources/papers/d2slam-arxiv-2211-01538.md
related:
  - ../methods/robot-state-estimation-workflow.md
  - ../methods/visual-3d-reconstruction.md
  - ./paper-kimera-multi.md
---

# D²SLAM：面向多机的分布式协同视觉惯性 SLAM / Decentralized and Distributed Collaborative Visual-Inertial SLAM System for Aerial Swarm

## 一句话定义

用近场 D²VINS 提高共享视野下的相对定位精度，以远场 D²PGO 维护跨机器人轨迹的全局一致性。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| SLAM | Simultaneous Localization and Mapping | 同时定位与建图 |
| VIO | Visual-Inertial Odometry | 视觉惯性里程计 |
| PGO | Pose Graph Optimization | 位姿图优化 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差 |

## 为什么重要

两台机器人的相对误差小，不保证长时间轨迹不会一起漂移；反过来，回环校正后的地图也不能替代短时相对运动估计。D²SLAM 将两种输出分开处理。

## 核心原理与方法

视觉前端保存关键帧和局部特征，为共同可见区域匹配跨机地标。近场 D²VINS 以分布式滑窗优化联合视觉和惯性约束；远场 D²PGO 则通过回环与异步位姿图更新校正轨迹，先作旋转初始化，再细化位姿。TSDF 稠密重建属于论文展示的可选后续模块，不等于主仓默认输出语义网格。

```mermaid
flowchart LR
  A["相机与 IMU"] --> B["视觉前端及关键帧"] --> C["近场 D²VINS 估计"] --> D["远场 D²PGO 全局校正"] --> E["校正轨迹及可选稠密地图"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant L as d2vins/launch/quadcam.launch
    participant F as d2frontend (SuperPoint/NetVLAD/SuperGlue)
    participant V as d2vins_node
    participant C as d2comm (LCM udpm://224.0.0.251:7667)
    participant P as d2pgo (d2pgo.launch)
    L->>F: 启动四目/双目图像前端与 ONNX 特征提取及回环描述子
    F->>V: 发送关键帧与稀疏光流追踪特征进行分布式 VINS 滑动窗口优化
    V->>C: 通过 LCM 组播同步跨机关键帧观测与先验信息
    C->>P: 协同后端分布式位姿图优化输出全局一致多机轨迹
```
上述时序依据 `HKUST-Aerial-Robotics/D2SLAM` 仓库 `d2vins/launch/quadcam.launch` 与 `d2frontend` / `d2comm` / `d2pgo` 模块。

## 工程实践

时序图以官方 quadcam.launch 和 d2vins_node.cpp 等源文件静态核对，省略回调与线程细节，未运行仿真或飞行。README 标注 LGPL-3；所查快照根目录无 LICENSE，第三方模型和数据应单独核对。

```mermaid
sequenceDiagram
  participant S as 相机及 IMU 消息
  participant V as d2vins_node
  participant P as 可选 d2pgo_node
  participant C as 可选 d2comm_node
  S->>V: 输入观测与本地前端处理
  V->>V: 处理关键帧与惯性状态
  V->>P: 发布前端描述并构建协同约束
  P->>C: 在启用通信时交换协同数据
  P-->>V: 发布 swarm_fused 全局估计
```

## 实验与评测

表 II 的 TUM Room 3 前 30 秒共享视野较好，D²VINS 相对位置误差 0.025 m，单机版本 0.055 m。表 IX 的双机 Yaw 实验，D²PGO 的位置 ATE 0.147 m，D²VINS 0.219 m。表 V 的 TUM Corr 5 中，D²SLAM 的位置 ATE 0.275 m，高于 DOOR-SLAM 的 0.068 m；不能理解为所有场景都优于对照。

## 对比

相比 Kimera-Multi，D²SLAM 更突出近场相对误差、远场全局一致性与各自的通信/算力代价，二者适用评测不同。

## 局限与风险

近场性能受共享视野、纹理和外参影响，回环还需有可重复观测。实验覆盖有限数量的机器人，不能外推到任意网络延迟、大编队或碰撞安全。

## 结论

分开测局部 VIO、机间相对误差及全局轨迹误差；如果近场任务用到估计，还应记录失去共享视野时的可用性。

## 关联页面

- [机器人状态估计与定位](../methods/robot-state-estimation-workflow.md)：区分本地估计与多机约束优化。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)：对比轨迹校正与地图产物。
- [Kimera-Multi](./paper-kimera-multi.md)：同类协作定位与建图对照。

## 参考来源

- [原文与代码快照归档](../../sources/papers/d2slam-arxiv-2211-01538.md) · [HKUST-Aerial-Robotics/D2SLAM](https://github.com/HKUST-Aerial-Robotics/D2SLAM/tree/4c33871083e4ae97b97973eb5bd88dc6735359d7)

## 推荐继续阅读

- [HKUST 出版记录](https://researchportal.hkust.edu.hk/en/publications/dsup2supslam-decentralized-and-distributed-collaborative-visual-i/) · [arXiv v4 HTML](https://arxiv.org/html/2211.01538v4)

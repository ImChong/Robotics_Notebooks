---
type: entity
title: "Stereo_VO：双目视觉里程计与滑窗优化 / Stereo Visual Odometry"
project_id: stereo-vo-twin-vo
project: https://tim-hw.github.io/Stereo_VO/
code: https://github.com/Tim-HW/Stereo_VO
repository_owner: Tim-HW
tags: [repo, robotics, ros2, odometry, visual-perception]
status: complete
updated: 2026-12-23
summary: "基于标定双目、KLT/FAST、PnP 和 GTSAM 局部滑窗 BA 的 C++ 视觉里程计与 11 模块课程。"
sources:
  - ../../sources/repos/stereo-vo-twin-vo.md
original:
  - ../../sources/repos/stereo-vo-twin-vo.md
related:
  - ../methods/robot-visual-perception.md
  - ../methods/visual-3d-reconstruction.md
---

# Stereo_VO：双目视觉里程计与滑窗优化 / Stereo Visual Odometry

[GitHub（MIT）](https://github.com/Tim-HW/Stereo_VO) · [官方课程](https://tim-hw.github.io/Stereo_VO/) · [源码归档](../../sources/repos/stereo-vo-twin-vo.md)

## 一句话定义

Tim-HW 的 twin_vo 使用标定双目恢复米制相机运动，通过 GTSAM 局部优化减少累计漂移，并输出 ROS 2 里程计。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VO | Visual Odometry | 视觉里程计 |
| PnP | Perspective-n-Point | 由 3D–2D 对应点估计位姿 |
| BA | Bundle Adjustment | 联合优化位姿、地标 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差 |
| RPE | Relative Pose Error | 相对位姿误差 |

## 为什么重要

视觉里程计将校正、帧间匹配与局部估计连接成可审计的 ROS2 流水线，适合作为学习经典定位以及故障归因的基线。

## 核心机制

双目需校正与相同时间戳：视差 d = uL − uR，深度 Z = fx b / d；误差随距离平方放大。左图时序 KLT 跟踪点，FAST 补点、正反向跟踪拒绝错误；上一帧有深度点与当前像素做 PnP+RANSAC，失败用常速预测而非真值。当前帧补点后匹配右图，再将观测和 PnP 初值交给最近 10 帧固定滞后平滑器，新增地标至少两个有效观测、鲁棒 stereo 因子，旧变量边缘化。输出位姿、协方差等；没有全局回环。

```mermaid
flowchart LR
  I["校正双目图"] --> T["左图 KLT / FAST"]
  T --> P["上帧深度 + 当前像素 PnP"]
  P --> M["当前帧双目匹配 / 新深度"]
  M --> B["GTSAM 滑窗 BA"]
  B --> O["米制轨迹 / Odometry / TF"]
```

## 源码运行时序图

固定提交中 ROS 节点配对左右图、worker 调用 StereoOdometry::process，过程输出 FrameResult；独立离线 kitti_runner 复用核心，不依赖 ROS2。

```mermaid
sequenceDiagram
  autonumber
  participant I as StereoVoNode
  participant V as StereoOdometry
  participant P as PnPMotion
  participant B as SlidingWindowBA
  I->>V: process(left,right)
  V->>P: estimate(previous 3D,current pixels)
  P-->>V: relative pose or failure
  V->>V: topUp and stereo match
  V->>B: addFrame
  B-->>V: optimized pose and covariance
  V-->>I: FrameResult
  I->>I: publish Odometry and TF
```

## 评测与指标

官方 README 的 KITTI odometry 00：4541 帧、约 3.7 km、4 核 AMD Ryzen AI 7 350；PnP 单独 1.73% 平移漂移、ATE 14.8 m，滑窗 BA 后 0.98%、ATE 4.7 m。离线 55 FPS；ROS JPEG 输入 10 Hz 时每帧约 24 ms，非 55 Hz ROS 输入。KITTI 01 高速路失败：40.8% 漂移、145/1101 帧未获得 PnP 运动。官方结果未独立复现。

## 工程实践

课程 0–10 模块带 C++ 实验：位姿链、双目几何、FAST、KLT、匹配、PnP/RANSAC、评测、因子图、滑窗 BA、ROS2 真相机、Schur 消元。真实相机应读校正后 P 矩阵而非原始 K，基线 −P[0,3]/fx，ROS optical 与 body 坐标通过安装外参协调。原生输出是相机 odom，不自动获得 map 全局定位。远处少纹理/重复结构和同步错误会失效；先做数据集和传感器标定验收。

## 局限与风险

没有全局回环，重复纹理会令 PnP 失败，常速外推也不提供绝对定位。

## 结论

用于经典 VO/ROS2 和可解释失效分析；不能将单条 KITTI 优秀结果视为全场景可靠，更不能把数据集速度当实际机器人控制频率。

## 关联页面

- [机器人视觉感知](../methods/robot-visual-perception.md)
- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [导航纵深 Stage 1](../../roadmap/depth-navigation.md)

## 参考来源

- [官方仓库和课程归档](../../sources/repos/stereo-vo-twin-vo.md)

## 推荐继续阅读

- [11 模块课程](https://tim-hw.github.io/Stereo_VO/)

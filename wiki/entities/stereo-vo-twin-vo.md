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
  - ../../sources/sites/stereo-vo-twin-vo.md
original:
  - ../../sources/repos/stereo-vo-twin-vo.md
  - ../../sources/sites/stereo-vo-twin-vo.md
related:
  - ../methods/robot-visual-perception.md
  - ../methods/visual-3d-reconstruction.md
  - ../queries/robot-perception-stack-selection-loop.md
---

# Stereo_VO：双目视觉里程计与滑窗优化 / Stereo Visual Odometry

## 一句话定义

Tim-HW 的 twin_vo 使用标定双目恢复米制相机运动，通过 GTSAM 局部优化减少累计漂移，并输出 ROS 2 里程计。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VO | Visual Odometry | 视觉里程计 |
| TF | Transform | ROS 2 坐标变换 |
| PnP | Perspective-n-Point | 由 3D–2D 对应点估计位姿 |
| BA | Bundle Adjustment | 联合优化位姿、地标 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差 |
| RPE | Relative Pose Error | 相对位姿误差 |

## 为什么重要

一个核心库同时支持离线跑分和 ROS 2 回放。可以先在同一序列上比较 PnP 与滑窗 BA，再检查时序、坐标系和弱纹理怎样影响里程计。

## 核心机制

- 已校正的双目图像中，基线 `b` 和视差 `d = uL − uR` 给出米制深度 `Z = fx b / d`。同等视差误差下，深度误差随距离平方增长。KITTI 配置默认剔除超过 80 m 的点。
- `FeatureTracker` 在相邻左图间做 KLT 光流和往返检查。上一帧缓存的三维点与当前左图像素进入 PnP + RANSAC，匹配不足时沿用上一帧间运动做常速预测。随后用 FAST 补点，`StereoMatcher` 用左右往返光流、行差和视差门限生成当前帧深度。
- GTSAM 的 `IncrementalFixedLagSmoother` 使用默认 10 帧的滞后参数，以预测位姿为初值，加入帧间运动约束和带 Huber 鲁棒核的双目重投影因子。新地标要有两次有效双目观测，既有地标若重投影残差超过阈值则停止接收新观测。旧变量边缘化，历史约束以先验保留在局部问题中。系统没有全局回环。

```mermaid
flowchart LR
  L["当前左图"] --> T["左图时序 KLT"]
  T --> P["PnP / 常速预测"]
  H["上一帧缓存的双目三维点"] --> P
  P -->|保留的跟踪点| M["FAST 补点与当前双目匹配"]
  R["当前右图"] --> M
  P --> B["GTSAM 固定滞后 BA"]
  M --> B
  M -->|缓存至下一帧| H
  B -->|位姿与协方差| O["FrameResult / ROS 2 输出"]
  P -->|关闭 BA| O
```

## 源码运行时序图

以下对应 [e5363042 的运行入口](../../sources/repos/stereo-vo-twin-vo.md#官方入口)。KITTI ROS 2 回放和离线跑分共享 `twin_vo_core`。

```mermaid
sequenceDiagram
  autonumber
  participant K as kitti_reader
  participant N as stereo_vo_node
  participant D as kitti_runner
  participant V as StereoOdometry
  participant T as FeatureTracker
  participant P as PnpMotion
  participant M as StereoMatcher
  participant B as SlidingWindowBA
  alt ROS 2 回放
    K->>N: 发布同时间戳的左右图
    N->>N: 精确配对并送入处理队列
    N->>V: worker 调用 process
  else 离线回放
    D->>V: 读取灰度图并调用 process
  end
  opt 已有上一帧
    V->>T: track 上一帧特征
    V->>P: estimate 上一帧三维点和当前像素
    P-->>V: 返回相对位姿或失败
  end
  opt 特征数量不足
    V->>T: topUp 补充 FAST 角点
  end
  V->>M: match 当前双目观测
  M-->>V: 视差与三维点
  opt 启用 BA
    V->>B: addFrame 预测位姿与当前观测
    B-->>V: 优化后的位姿与协方差
  end
  V->>V: 规范化旋转并缓存帧状态
  alt ROS 2 回放
    V-->>N: FrameResult
    N->>N: 发布 Odometry 和可选 TF
  else 离线回放
    V-->>D: FrameResult
    D->>D: TrajectoryWriter 写出轨迹
  end
```

## 评测与指标

下表为项目方报告的 KITTI 00 全序列离线结果（4541 对双目帧，真值路径约 3.724 km）。KITTI 漂移在 100–800 m 路段统计。ATE 为刚体对齐后的位置 RMSE，不拟合尺度，端点误差则按起始帧对齐后计算。

| 配置 | 平移漂移 | 旋转漂移（°/100 m） | ATE（m） | 端点误差（m） |
|---|---:|---:|---:|---:|
| PnP，`--no-ba` | 1.73% | 0.65 | 14.8 | 24.7 |
| PnP + 滑窗 BA | 0.98% | 0.39 | 4.7 | 5.1 |

- 项目方的默认配置对照使用不同的 RANSAC 像素门限，关闭 BA 时为 0.5 px，开启时为 2 px。以 2 px 匹配门限比较，纯 PnP 的平移漂移为 2.38%。课程前 1200 帧的另一个实验中，单帧相对平移误差约 2.2–2.3 cm，800 帧跨度则从 14.275 m 降到 10.660 m。
- BA 配置估计路径 3706 m，约为真值的 0.995。项目方在 AMD Ryzen AI 7 350 的 4 个 CPU 核上报告离线 55 帧/s。ROS 2 以 10 Hz 播放 JPEG 图像时报告约 24 ms/帧、0.97% 平移漂移。
- KITTI 01 原先在第 307 帧崩溃。据项目方记录，连续 60 帧 PnP 失败使常速外推反复组合带有数值误差的旋转，最后出现非有限位姿。该提交用 `Rot3::ClosestTo` 将传到下一帧的位姿和相对运动的旋转投影回合法旋转，另在离线及 ROS 入口接入逐序列标定。修复后 01 跑完全程，但 1101 帧中仍有 145 帧未获得 PnP 运动，估计路径短约三分之一，平移漂移 40.8%。项目方归因于护栏立柱重复与远处有效深度不足。

这些精度和速度来自上游测量。本次独立运行了课程链接与引用数值检查。上游 CI 还编译学生练习、运行参考解，并复核 KITTI 00 前 1200 帧等实验产生的数值。CI 没有复跑完整的 00/01 测评、ROS 2 回放或真机。本次也未执行这些实验。

## 工程实践

- **开放与运行条件。** 项目页公开课程与源码。C++17 核心依赖 OpenCV、GTSAM 4.3，ROS 集成以 ROS 2 Jazzy 为基线。Linux 上可用 Docker 和 `./run.sh`，完整 KITTI 下载约 22–23 GB。无头回放用 `display:=false`。代码和课程文字为 MIT，KITTI 数据及衍生素材适用独立许可。
- **标定与同步。** [课程模块 9](https://tim-hw.github.io/Stereo_VO/lessons/0010-ros2-own-camera.html)给出接入流程。先校正左右图并同步曝光，从左 `CameraInfo.P` 取校正后的内参，从右 `P` 算基线 `−P[0,3]/P[0,0]`，填入 `calibration_path` 对应的 YAML。KITTI 离线入口发现序列 `calib.txt` 时从 `P0/P1` 覆盖 YAML 内参与基线。ROS launch 将该文件路径作为 `kitti_calib_path` 传入。
- **ROS 2 输出。** `stereo_vo_node` 对 `Image` 或 `CompressedImage` 做精确时间戳配对，处理队列超限时丢弃旧帧。默认发布 `/stereo_vo/odometry`（`nav_msgs/Odometry`）与 `odom → camera_optical` TF。原点与轴取首帧相机光学坐标，接入车体时用已知安装外参正确换算位姿并配置 TF 树。KITTI 真值只用于显示和评分。
- **课程。** 11 个约 30 分钟的模块覆盖位姿链、双目几何、FAST、KLT、匹配、PnP/RANSAC、评测、因子图、滑窗 BA、ROS 2 相机接入与 Schur 消元。每节含 C++ 实验和自动检查。课程用 `course/tools/fetch_kitti.py` 获取约 600 MB 的 KITTI 00 样本，第 10 号实验另需 `glass-core` 子模块。

## 局限与风险

KITTI 01 能跑完后仍显著漂移，验证部署条件时可同时记录 PnP 失败率、可用立体深度、丢帧数和累计轨迹误差。README 报告 BA 原始位姿协方差在 00 和 08 上偏乐观，实际位置误差最高约为其 1σ 的 16 倍。`covariance_scale: 50` 来自这两条序列上的拟合，换数据或接入滤波器时需重新验证。关闭 BA 时位姿协方差为零，输出不填充速度协方差。

## 关联页面

- [机器人视觉感知](../methods/robot-visual-perception.md)
- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 对照双目标定与位姿输出在导航感知链路中的作用。
- [导航纵深 Stage 1](../../roadmap/depth-navigation.md)

## 参考来源

- [官方仓库与运行文档归档](../../sources/repos/stereo-vo-twin-vo.md)
- [官方项目页与课程归档](../../sources/sites/stereo-vo-twin-vo.md)

## 推荐继续阅读

- [11 模块课程](https://tim-hw.github.io/Stereo_VO/)

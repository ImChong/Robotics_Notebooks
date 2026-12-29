---
type: entity
project_id: hyvigs-slam
arxiv: "2612.41122"
project: https://geneta2580.github.io/HyViGS-SLAM.io/
tags: [paper, slam, vio, 3dgs, mapping, perception]
status: complete
updated: 2026-12-28
summary: "把经典稀疏视觉惯性估计、DA3 稠密几何预测与按批高斯建图异步分离，降低定位与地图更新的耦合开销。"
original: ../../sources/papers/hyvigs-slam-arxiv-2612-41122.md
sources:
  - ../../sources/papers/hyvigs-slam-arxiv-2612-41122.md
  - ../../sources/sites/hyvigs-slam.md
related:
  - ../methods/robot-state-estimation-workflow.md
  - ../methods/visual-3d-reconstruction.md
---

# HyViGS-SLAM：视觉惯性定位与高斯稠密建图 | HyViGS-SLAM: Hybrid Gaussian Splatting SLAM with Classical Visual-Inertial Estimation and Geometric Foundation Model

## 一句话定义

经典 VIO 给出高频米制位姿，几何基础模型在关键帧批次预测深度，低频地图线程优化三维高斯，不必把所有 GPU 工作塞进定位回路。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VIO | Visual-Inertial Odometry | 视觉惯性里程计 |
| GFM | Geometric Foundation Model | 几何基础模型 |
| 3DGS | 3D Gaussian Splatting | 三维高斯表示 |
| PGO | Pose Graph Optimization | 位姿图优化 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Junxiang Pang、Lipu Zhou（北京航空航天大学） |
| 日期 | 2026-12-24 |
| 原文 | [arXiv v1](https://arxiv.org/abs/2612.41122v1)，9 页 |
| 开放状态 | [项目页](https://geneta2580.github.io/HyViGS-SLAM.io/)；GitHub 按钮无地址，官方实现待发布 |

## 为什么重要

用于机器人反馈的相机位姿要求高频与可用性，逼真的地图则可以异步更新。稠密深度推理可为地图提供几何先验，但不必阻塞每帧状态估计，也不等于地图已经可供碰撞规划。

## 核心原理

1. PyVINS（论文描述为 Python + GTSAM）在滑窗优化姿态、位置、速度、加速度计/陀螺仪偏置与逆距离特征点；联合 IMU 预积分残差与 Huber 鲁棒 bearing 视觉残差。
2. 对候选关键帧按最小间隔和相对平移/旋转取子集，将非重叠批次输入 pose-conditioned Depth Anything 3（DA3），输出深度、置信度与相机位姿。预测相机中心与 VIO 中心做 Umeyama 相似变换，只取批次尺度乘深度，然后用 VIO 位姿与预处理后的相机内参反投影。
3. 按深度范围与置信度抽样初始化 Gaussians，位置与颜色由点和 RGB 决定，邻点距设初始等方尺度。整批关键帧的 Gaussian 先全部插入再联合优化，在固定相机位姿与内参下以 RGB、逆深度、法线、多视图和等方正则损失更新地图；每轮采样历史帧缓解遗忘。
4. 密度调整依据连续进度 p(b,k)=b+k/Topt 的阈值，而非固定迭代间隔，因而提高优化预算不必同比增长 clone/split/prune 数量。
5. SALAD 检索候选回环、PnP 几何验证，异步 PGO 更新位姿；每个 Gaussian 保留其初始化关键帧归属，并应用对应刚体校正（VIO 已给尺度）。

## 流程总览

```mermaid
flowchart LR
  A["单目图像与 IMU"] --> B["PyVINS：稀疏状态估计"]
  B --> C["高频米制相机位姿"]
  C --> D["关键帧批次与 DA3"]
  D --> E["深度置信与尺度对齐"]
  C --> E
  E --> F["批量插入和优化 3DGS"]
  B --> G["回环检测与 PGO"]
  G --> C
  G --> F
  F --> H["稠密地图与渲染"]
```

## 评测与结果

| 指标 | 作者报告 |
|---|---|
| 跟踪 | ORI / Oxford Spires / Hilti 2026 各 5 序列均完成；均值 ATE 0.163 / 0.611 / 0.556 m |
| 渲染 | 在完成每套全部序列的对照中，平均 PSNR、SSIM、LPIPS 最优；与 VIGS-SLAM 共同有效 11 序列 PSNR 略低（22.23 vs 22.28 dB），SSIM 与 LPIPS 更好 |
| ORI R03–R05（表 V） | 10.76 tracking FPS、10.32 system FPS、8.91 GiB、204.52K Gaussians、13.91 MB 地图 |
| 对照 | VINGS-Mono/VIGS-SLAM 的 system FPS 4.37/3.42、峰值显存 21.15/31.64 GiB；本文系统速度分别 2.36/3.02 倍 |
| R03 线程耗时（表 IV） | 88.57 ms/frame 跟踪，654.93 ms/batch GFM、11.40 s/batch 建图，每批 10 个关键帧 |

实验用 Intel Xeon Platinum 8580、RTX PRO 5000 48GB。文中 system FPS 从序列输入至最终地图导出；跟踪 FPS 不代表地图同频刷新。Topt 从 100 增到 200，PSNR 仅再升 0.21 dB、系统 7.42 FPS、地图 drain time 从 10.83s 涨至 174.14s。

## 与其他工作对比

VINGS-Mono 与 VIGS-SLAM 的系统速度按序列输入到最终地图导出的时间比较。渲染质量另看共同有效序列上的结果。单目视觉与视觉惯性轨迹使用不同对齐（Sim(3) 对 SE(3)）。

## 结论

异步分离将密集地图优化从定位关键路径移出，但地图进度仍由低频线程和算力决定。

- 分开记录 pose update、系统总 FPS、地图滞后、终止后排空时间。
- 检查尺度对齐退化与相机标定；不能只看 PSNR。
- 保持里程计坐标系和回环校正版本一致。
- 把可渲染地图与占据、可通行性、避障验收分开。

## 源码运行时序图

**不适用**：2026-12-28 官方页面列出待发布代码，未核实可运行实现；流程图基于论文而非源码。

## 工程实践

先按 ORI R03–R05 的固定时间戳与相机标定重建实验条件；分别测每帧跟踪时延、关键帧队列滞后、总耗时及 GPU 峰值。现无官方可运行代码，无法验证实机调度或复现帧率。

## 局限与风险

仅真实数据序列评估，无实时机器人导航/避障验收。8.91 GiB 为指定序列平均峰值，不能推断 8GB RTX 3070 能直接运行。项目页的 Oxford 导览采用离线细化地图，表 II 的在线渲染另计。当前缺少作者可运行代码，无法独立复核完整配置和时钟调度。

## 关联页面

- [状态估计流程](../methods/robot-state-estimation-workflow.md)：低延迟定位与估计输入。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)：地图几何与渲染。
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)：在三维建图层分别评估定位更新、地图刷新和算力预算。
- [导航纵深](../../roadmap/depth-navigation.md)：Stage 1。

## 参考来源

- [论文原文归档](../../sources/papers/hyvigs-slam-arxiv-2612-41122.md)
- [项目页归档](../../sources/sites/hyvigs-slam.md)

## 推荐继续阅读

- [论文全文](https://arxiv.org/html/2612.41122v1)

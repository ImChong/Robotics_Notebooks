---
type: entity
tags: [repo, semantic-slam, vio, mit, spark]
status: complete
updated: 2026-12-12
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ../entities/orb-slam3.md
  - ../comparisons/lidar-slam-lio-vio-selection.md
  - ../methods/robot-state-estimation-workflow.md
  - ../methods/robot-sensor-integration.md
original:
  - ../../sources/repos/kimera.md
sources:
  - ../../sources/repos/kimera.md
summary: "Kimera 是 MIT SPARK 语义 SLAM 套件：Kimera-VIO、Kimera-RPGO、Kimera-Semantics 模块化组合。"
---

# Kimera

**Kimera** 将 **视觉-惯性里程计、鲁棒位姿图与语义网格** 组合为度量-语义地图。

## 一句话定义

Kimera 将视觉惯性里程计、图优化和网格／语义网格映射拆成可组合的模块，输出带度量尺度的三维环境表示。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图 |
| VIO | Visual-Inertial Odometry | 视觉-惯性里程计，融合相机与 IMU 估计位姿 |
| IMU | Inertial Measurement Unit | 惯性测量单元，提供加速度与角速度 |
| LiDAR | Light Detection and Ranging | 激光雷达，地形感知与建图主传感器 |
| LIO | LiDAR-Inertial Odometry | 激光-惯性里程计 |

## 为什么重要

- **语义 SLAM 代表**：同时输出几何与语义标签。
- **模块化**：各子仓可独立升级与替换。

## 核心机制

| 子项目 | 说明 |
|--------|------|
| **Kimera-VIO** | 立体+IMU 前端 |
| **Kimera-RPGO** | 回环与鲁棒优化 |
| **Kimera-Semantics** | 3D 语义重建 |

## 机制与架构图

```mermaid
flowchart LR
    Sens["同步立体相机 + IMU 输入"] --> VIO["Kimera-VIO (视觉-惯性里程计前端)"]
    VIO --> RPGO["Kimera-RPGO (回环检测与鲁棒位姿图优化)"]
    VIO --> Sem["Kimera-Semantics (3D 语义重建)"]
    RPGO --> Sem
    Sem --> Map["度量-语义三维网格地图"]
```

## 常见误区或局限

- **复杂度高**：集成与调参成本高于单一 VIO 库。
- **硬件**：立体+IMU 同步要求高。
- **上游维护状态（2026-11-25 复核）**：`MIT-SPARK/Kimera` 索引仓自 2021 年起冻结，仅 `Kimera-VIO`（2026-08）与 `Kimera-RPGO`（2026-10）仍有少量维护更新，`Kimera-Semantics` 自 2023-12 后无新提交。

## 源码运行时序图

**不适用**（`MIT-SPARK/Kimera` 为项目索引仓，仓内无可运行源码）：核查 `MIT-SPARK/Kimera`（`master` 分支）完整目录树后，仓库内仅包含 `README.md`、`LICENSE.BSD` 与 `docs/media/` 下的示意图/动图文件，不包含任何 C++、Python 或 ROS 可执行代码与构建入口。各模块的实际可运行源码均托管在独立子仓库（`README.md` 索引的 [MIT-SPARK/Kimera-VIO](https://github.com/MIT-SPARK/Kimera-VIO)、[MIT-SPARK/Kimera-RPGO](https://github.com/MIT-SPARK/Kimera-RPGO)、[MIT-SPARK/Kimera-Semantics](https://github.com/MIT-SPARK/Kimera-Semantics)），不以本索引仓冒充单仓源码时序。

## 工程实践

**固定版本核对。** [fc337606](https://github.com/MIT-SPARK/Kimera/tree/fc33760636068ea0b2dca5e9d7958ee9a03888b1)：索引列出四个模块但实际分布在三个代码仓：VIO 和 Mesher 同在 Kimera-VIO，RPGO 和 Semantics 各自独立。组装环境、对齐相机/IMU 并确认回环后端后才有可复现的 SLAM 栈。该索引没有单仓运行入口。

## 参考来源

- [sources/repos/kimera.md](../../sources/repos/kimera.md)
- [MIT-SPARK/Kimera](https://github.com/MIT-SPARK/Kimera)

## 关联页面

- [ORB-SLAM3](../entities/orb-slam3.md)
- [LiDAR / LIO / VIO 选型](../comparisons/lidar-slam-lio-vio-selection.md)

- [机器人状态估计与定位](../methods/robot-state-estimation-workflow.md)：了解传感融合、定位与漂移。
- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：对照相关方法与适用场景。

## 推荐继续阅读

- [机器人论文阅读笔记：Kimera](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/Kimera__Open-Source_Library_for_Real-Time_Metric-Semantic_Localization_and_Mapping/Kimera__Open-Source_Library_for_Real-Time_Metric-Semantic_Localization_and_Mapping.html)
- https://arxiv.org/abs/1910.02490

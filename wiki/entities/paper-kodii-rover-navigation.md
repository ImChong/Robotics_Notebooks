---
type: entity
title: "轮式漫游车视觉导航栈（MSU Rover Team）"
project_id: kodii-rover-navigation
arxiv: "2611.08100"
doi: https://doi.org/10.48550/arXiv.2611.08100
project: https://msuroverteam.org/
code: https://github.com/KodII-rover/MSUROVERTEAM-SLAM
dataset: https://www.kaggle.com/datasets/prttyflvck00/msuroverteam-cv-dataset
weights: https://huggingface.co/StrongUzumaki/rover-navigation-stack-yolov8n
summary: "Lancer Evo 1 通过箭头和路锥生成地图目标，串联 RGB-D SLAM、Nav2、任务行为树和 STM32 四轮独立转向底盘。"
topic: [navigation]
tags: [navigation, ros2, slam, nav2, wheeled-rover]
status: complete
updated: 2026-12-22
original:
  - ../../sources/papers/kodii-rover-navigation.md
sources:
  - ../../sources/papers/kodii-rover-navigation.md
  - ../../sources/sites/kodii-rover-navigation.md
  - ../../sources/repos/kodii-rover-navigation.md
related:
  - navigation2.md
  - ../methods/robot-navigation-workflow.md
  - ../methods/robot-state-estimation-workflow.md
---

# 轮式漫游车视觉导航栈（MSU Rover Team）

## 一句话定义

这套 ROS 2 系统让四轮独立转向的 Lancer Evo 1 沿视觉箭头行驶、到达路锥后返回起点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| ROS 2 | Robot Operating System 2 | 连接车载感知、导航与底盘的中间件 |
| RGB-D | Red, Green, Blue and Depth | 用于建图的彩色与深度信息 |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图 |
| EKF | Extended Kalman Filter | 融合轮式里程计与惯性姿态 |
| BT | Behavior Tree | 调度进站、搜索和返航 |
| HAL | Hardware Abstraction Layer | 将运动指令转换为底盘特定控制量 |
| mAP | Mean Average Precision | 对类别的平均精度取均值 |

## 为什么重要

视觉标记承担任务引导，深度相机承担局部障碍建图。两者量程不同，约 10 m 处可见的目标可能落在尚未观测的栅格里。这个案例展示了目标、地图、规划和车辆运动约束如何接到一起，以及为什么必须分别验证行驶和原地搜索。

| 核心信息 | 内容 |
| --- | --- |
| 题名 | An Integrated Open-Source Stack for Vision-Based Autonomous Navigation of Wheeled Rovers |
| 作者 | Iaroslav Kolomiets、Iaroslav Sheipak、Mikhail Reppo、Vsevolod Egorov、Viktor Chertopolokhov、Isaac Chairez |
| 机构 | 莫斯科国立大学漫游车队、俄罗斯人民友谊大学脑发育与峰值表现研究所、蒙特雷科技大学瓜达拉哈拉校区可持续制造先进材料研究所 |
| 版本 | [arXiv:2611.08100v2](https://arxiv.org/pdf/2611.08100v2)，2026-11-09，RiTA 2026 接收 |

## 核心原理

- **路标观测。** Lucid Triton 全局快门相机的图像进入 Jetson Orin NX。YOLOv8n 检测箭头板和橙色路锥。箭头左右由二值图的质量不对称、主轴方向的宽度变化、外凸包端部锐度投票决定。测距使用按类别标定的框宽或框高查表，在 1–10 m 标定点之间插值。水平像素偏移除以焦距后取反正切得到方位角。
- **定位与地图。** EKF 融合 20 Hz 轮式里程计和 WT901 姿态。RTAB-Map 使用 D435i RGB-D 和融合里程计，输出占据栅格及 `map → odom` 校正。代价地图用这个栅格和膨胀层约束行驶。
- **目标与搜索。** 任务树对十条消息做距离与角度一致性筛选，按观测距离减 2.1 m 生成地图位姿，通过 `NavigateToPose` 获取反馈、处理取消或重发。到站后停车并预置车轮，按箭头方向原地转动直到下一路标进入 ±9° 视角范围。到达路锥后倒退 0.15 m，再请求导航到记下的起点。
- **路径与执行。** Smac Hybrid 采用可倒车的 Reeds–Shepp 模型和 1.0 m 最小规划转弯半径。P 插件以 1.0 m 前视的横向偏差调转向，并按航向误差调线速度，配置上限 0.2 m/s。底盘将转向分量解释为曲率，将速度和曲率变成各轮转角与轮速，再通过串口交给 STM32。原地转动有独立的四轮转向模式，行驶跟踪使用 Ackermann 模式。

## 流程总览

```mermaid
flowchart LR
    vision["Lucid Triton → YOLOv8n 与几何后处理"] -->|"类别、方向、距离、方位和置信度"| mission["任务行为树"]
    feedback["轮式里程计 + WT901"] --> ekf["EKF"]
    ekf --> slam["RTAB-Map"]
    rgbd["RealSense RGB-D"] --> slam
    slam -->|"map → odom"| mission
    slam -->|"占据栅格与定位"| planner["Nav2 代价地图与 Smac Hybrid"]
    mission -->|"地图位姿动作"| planner
    planner -->|"可行路径"| track["P 路径跟踪"]
    track -->|"运动指令"| hal["转向几何与串口驱动"]
    mission -->|"原地搜索命令"| hal
    hal -->|"轮速与转角"| mcu["STM32 执行"]
    mcu -->|"编码器反馈"| feedback
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Cam as arena_camera_node
    participant CV as nav_simple_cv.py
    participant Loc as EKF 与 RTAB-Map
    participant BT as eureka_bt 与 BasicNavigator
    participant Nav as Nav2 与 P 插件
    participant Inv as eureka_inverse
    participant Hal as ackermann_3 与 usb_movement_2
    participant MCU as STM32 main.c
    Note over Loc,Nav: nav2tune.launch.py 启动定位建图、Nav2 与 eureka_inverse
    Note over BT: strategy.launch.py 启动 eureka_bt 并以 10 Hz tick tree.xml
    Note over Hal,MCU: eureka_movement_usb_launch.py 启动底盘 ROS 2 节点
    Cam->>CV: /arena_camera/images
    CV->>CV: NavigationDetector 推理和几何后处理
    CV-->>BT: JointState 需要显式对齐话题
    Loc-->>BT: TF 提供 map 到 base_link
    Loc-->>Nav: 地图与定位
    alt 到站或返航
        BT->>Nav: NavigateToPose
        Nav-->>BT: 动作反馈与结果
        Nav->>Inv: /custom_cmd_vel
        Inv->>Hal: /cmd_vel
    else 寻找下一路标
        BT->>Hal: 转向与停车命令 cmd_vel
    end
    Hal->>MCU: 串口转角与轮速目标
    MCU-->>Hal: 转角与轮速反馈
```

图中导航与底盘启动入口可在[代码归档](../../sources/repos/kodii-rover-navigation.md)定位。公开 CV 发布 `navigation_detection`，任务树订阅 `/arrow_detection`，虚线表示接入前要处理的接口差异。导航速度经过公开的 `eureka_inverse`，搜索命令直接走底盘输入。图依据源码静态核对，现场部署快照与公开版本之间的差异尚未复现。

## 工程实践

- **车辆及环境。** Lancer Evo 1 为四轮摇臂悬架、各轮独立转向，105 × 105 × 53 cm，约 30 kg。Jetson Orin NX 运行感知，Ryzen 5 5500U 小主机运行导航，经以太网共享 ROS 2 Humble 域。D435i 负责 RGB-D 建图，外置 WT901 提供惯性姿态。Gazebo 用仿真深度、惯性与里程计先联调同一组主要算法，再转实车。
- **量程联调。** 室内无效远距深度曾被画成障碍，约 3 m 之外的目标无法进入规划。作者以深度截断处理，项目报告写 3 m，公开 launch 中 `Grid/RangeMax` 为 4.0 m，实际试验阈值未归档。被截断的区域仍未观测，允许路径进入这类区域会让可见路标先产生目标，也保留了近距离再发现障碍的可能。
- **控制参数。** 公开 `nav2.yaml` 的比例增益为 2.0，插件 README 给出 1，试验采用值未归档。对接新底盘还需核对速度与曲率的单位、零速转换、原地转动模式，以及 Nav2 控制器退出后谁持有速度话题。
- **开放状态。** [官网](../../sources/sites/kodii-rover-navigation.md)和[项目源码](../../sources/repos/kodii-rover-navigation.md)公开导航、感知、插件、驱动和固件。主仓标有 MIT 与 Russian Open License，部分跨仓依赖仅有许可占位。另有公开[数据](../../sources/datasets/kodii-rover-navigation.md)、[评估权重及检测日志](../../sources/models/kodii-rover-yolov8n.md)和现场目标点日志。公开代码的旧权重与被评估的 checkpoint 需分别识别。

## 评测结果

### 路标检测

论文 v2 用 6,147 张图像，训练／验证／测试划分 4,298／1,371／478，同一视频的帧放在同一划分。以论文表 2–3 为准。模型卡列出不同的样本数，尚无逐张清单解释差异。

| 评测口径 | 报告结果 |
| --- | --- |
| Ultralytics 检测评估 | 验证集 mAP@0.5 / mAP@0.5:0.95 为 0.826 / 0.612，独立测试集为 0.720 / 0.532 |
| Jetson Orin NX，TensorRT INT8 | 推理 22 ms，包含前后处理 25 ms |
| 近距静态样本 | 198 帧，距离 0.8–0.95 m，检测框抖动 ±1.8 px。方向分类准确率、全量程测距和方位误差未独立量化。 |

### 实车任务

每块箭头的任务要求是半径 2 m 的停留区，至少半车在区内持续 10 s，随后沿箭头搜索。两场测试各约 2 h，其中共记录三次完整自主任务。规程记载三次均抵达路锥、返航，均无碰撞、恢复行为或人工运动指令。

| 任务 | 场地与距离 | 加权验收表 |
| --- | --- | --- |
| M1，2025-11-25 | 室内有尘，气温超过 25°C，路标 ≤3 m | 96% |
| M2，2025-12-04 | 野外不平地面、草叶和细雨，最远约 10 m | 99% |
| M3，2025-12-04 | 同一室外试验场，换起点与路标布局。目标点折线约 17 m | 100% |

M3 的 17 m 来自目标点及返航的折线。验收表的扣分来自可复用地图条目。返航由 Nav2 按地图位姿容差 0.4 m、0.5 rad 判定，现场物理终点残差未测。

## 与基线对比

### 路标检测与 OpenCV 基线对比

在同一测试集上，以共同的贪心 IoU 0.5 匹配器计算逐类 AP@0.5。YOLOv8n 的箭头与路锥 AP 分别为 0.68、0.68，手工 OpenCV 基线分别为 0.23、0.05。上节的 Ultralytics mAP 对应另一套匹配口径。

### 底盘跟踪控制

论文在低速下定性比较了 P 跟踪与一次 MPPI 配置。控制器选型还需要同路线的重复对照与横向误差、终点误差数据。

## 结论

三次记录验证了特定路标任务的端到端集成，定量证据主要覆盖检测器。

- 比较检测器时统一匹配器和数据划分，另用标定场测量方向、距离和方位。
- 先测试相机量程与地图未知区策略，再用远处视觉目标验证路径能否随障碍观测更新。
- 复用 Nav2 时分别检查曲率接口、控制器低速可用范围和底盘转动几何。
- 将正常行驶和原地搜索分开验收，尤其要检查转动时整车扫掠区域。
- 用外部参照和连续轨迹量化返航误差，并以重复试验比较控制器与任务成功率。

## 局限与风险

任务树的原地搜索直接发速度指令，绕开 Nav2 代价地图的碰撞检查。三次任务工况有限，室外试验没有布置人工障碍，停留区合规按规程定性记录。换车移植尚未验证，具体传感器、相机标定、话题和底盘适配仍需联调。

## 关联页面

- [Navigation2（Nav2）](navigation2.md) — 规划、跟踪与恢复的通用框架。
- [机器人导航工作流](../methods/robot-navigation-workflow.md) — 从输入话题和坐标系逐层定位失败。
- [机器人状态估计与定位](../methods/robot-state-estimation-workflow.md) — 对照轮式里程计和 IMU 的融合，与 SLAM 的地图坐标校正。
- [导航纵深路线 Stage 2](../../roadmap/depth-navigation.md#stage-2-经典导航栈nav2-与路径规划) — 将此案例用于对照导航栈与底盘接口。

## 参考来源

- [论文原文 v2 归档](../../sources/papers/kodii-rover-navigation.md)
- [车队项目与实车材料](../../sources/sites/kodii-rover-navigation.md)
- [多仓源码、运行入口和许可](../../sources/repos/kodii-rover-navigation.md)
- [数据集](../../sources/datasets/kodii-rover-navigation.md) · [权重与检测评估发布](../../sources/models/kodii-rover-yolov8n.md)

## 推荐继续阅读

- [Smac Hybrid 官方配置](https://docs.nav2.org/configuration/packages/smac/configuring-smac-hybrid.html)

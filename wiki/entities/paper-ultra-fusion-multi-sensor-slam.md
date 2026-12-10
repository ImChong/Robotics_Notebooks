---
type: entity
tags:
  - paper
  - slam
  - multi-sensor-fusion
  - lidar
  - vio
  - gnss
  - state-estimation
  - its
  - localization
  - bit
  - sjtu
  - npu
  - cqu
  - scu
status: complete
updated: 2026-11-22
arxiv: "2606.21223"
venue: "arXiv 2026"
related:
  - ../concepts/sensor-fusion.md
  - ../concepts/state-estimation.md
  - ../comparisons/lidar-slam-lio-vio-selection.md
  - ../overview/hub-state-estimation.md
  - ../overview/navigation-slam-autonomy-stack.md
  - ./fast-lio.md
sources:
  - ../../sources/papers/ultra_fusion_arxiv_2606_21223.md
  - ../../sources/repos/ultra_fusion.md
  - ../../sources/repos/m3dgr.md
original:
  - ../../sources/papers/ultra_fusion_arxiv_2606_21223.md
summary: "Ultra-Fusion（arXiv:2606.21223）：统一滑窗估计器内融合 WIO/VIO/LIO/LVIO 与可选轮速/GNSS；可观测性感知初始化、因子级可靠性调度与在线时空标定，在 M3DGR 等基准上对 60+ SLAM 系统做退化与标定扰动评测。"
---

# Ultra-Fusion（韧性多传感器融合 SLAM）

**Ultra-Fusion**（Tian et al., arXiv:2606.21223，[项目页](https://sjtuyinjie.github.io/ultrafusion-web/)，[代码](https://github.com/sjtuyinjie/Ultra-Fusion)）由 **Yihong Tian、Junjie Zhang、Liuyang Li、Deteng Zhang、Yunfei Zuo、Jie Yin**（北京理工大学 / 重庆大学 / 四川大学 / 西北工业大学 / 上海交通大学）提出，面向 **智能交通系统（ITS）** 中的 **轮式、腿式与低空 UAV** 定位，提出 **紧耦合、可配置传感器栈** 的统一 SLAM 框架。核心是在 **单一滑窗因子图** 内按时间戳排序异构测量，支持 **WIO / VIO / LIO / LVIO** 及可选 **轮速 / GNSS**，并通过 **可观测性感知初始化**、**因子级可靠性调度（FRS）** 与 **在线 LiDAR–IMU 时空标定（OSC）** 应对 **传感器退化**（弱光、LiDAR 退化、打滑、GNSS 拒止）与 **时空标定扰动**。论文在 **M3DGR、M2DGR-Plus、KAIST、GrandTour、MARS-LVIG** 上对 **60+** 开源 SLAM 系统做系统评测，并扩展 M3DGR 仿真退化轨迹。

## 一句话定义

**把 WIO/VIO/LIO/LVIO 及轮速/GNSS 放进同一滑窗优化器，用可观测性引导启动、因子级门控抑制退化量测，并在线估计时间偏移与外参，使 ITS 多平台在退化与标定误差下仍保持可用定位。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ultra-Fusion | Ultra-Fusion SLAM Framework | 本文统一多传感器紧耦合定位框架 |
| ITS | Intelligent Transportation Systems | 智能交通系统；含自动驾驶、配送机器人、巡检 UAV |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图 |
| LVIO | LiDAR-Visual-Inertial Odometry | 激光-视觉-惯性融合里程计 |
| LIO | LiDAR-Inertial Odometry | 激光-惯性里程计 |
| VIO | Visual-Inertial Odometry | 视觉-惯性里程计 |
| WIO | Wheel-Inertial Odometry | 轮速-惯性里程计 |
| FRS | Factor-Wise Reliability Scheduling | 因子级可靠性调度，退化感知门控/降权 |
| OSC | Online Spatiotemporal Calibration | 在线时空标定（时间偏移 + 外参） |
| GNSS | Global Navigation Satellite System | 全球导航卫星系统，可选全局锚定 |
| ATE | Absolute Trajectory Error | 绝对轨迹误差（常与 RMSE 一并报告） |

## 为什么重要

- **传感器栈不统一：** ITS 车队从 **乘用车、园区轮式机器人** 到 **四足配送** 与 **低空巡检 UAV**，难以为每种组合维护独立 SLAM 管线；Ultra-Fusion 用 **共享状态与边缘化接口** 覆盖多种配置。
- **退化是常态而非边角：** 城市峡谷、隧道、夜间、长廊几何退化、轮速打滑与 GNSS 拒止会同时出现；**固定置信度融合** 易引入偏置或跟踪丢失，需要 **图内** 可靠性控制而非子系统硬切换。
- **时空标定不能只做离线：** 大平台振动、温漂与异步触发使 **时间偏移与外参误差** 在运行中持续存在；在线标定若缺乏 **可观测性与可靠性门控** 会放大漂移。
- **评测缺口：** 论文扩展 **M3DGR** 并对比 **60+** 系统，提供退化、标定注入与跨平台（轮式/腿式/空中）的 **系统性鲁棒性画像**，对 [LiDAR/VIO 选型](../comparisons/lidar-slam-lio-vio-selection.md) 有参考价值。

## 核心信息

| 字段 | 内容 |
|------|------|
| 作者 | Yihong Tian¹, Junjie Zhang², Liuyang Li³, Deteng Zhang⁴, Yunfei Zuo¹, Jie Yin⁵（通讯） |
| 机构 | ¹北京理工大学 · ²重庆大学 · ³四川大学 · ⁴西北工业大学 · ⁵上海交通大学 |
| 出处 | arXiv:2606.21223 |
| 项目 | <https://sjtuyinjie.github.io/ultrafusion-web/> |
| 代码 | <https://github.com/sjtuyinjie/Ultra-Fusion> |
| 基准数据 | [M3DGR](https://github.com/sjtuyinjie/M3DGR)（IROS 2025） |

## 核心机制与方法结构

| 模块 | 作用 |
|------|------|
| **统一滑窗估计器** | 时间戳排序 → 可选因子（LiDAR 点残差、视觉重投影、IMU 预积分、轮速、GNSS）→ 联合非线性优化与边缘化 |
| **可观测性感知初始化** | 按当前传感器可观测性选择引导模式，缩短启动延迟并稳定前 20 s 轨迹 |
| **因子级可靠性调度（FRS）** | 对各模态残差做退化检测、门控与降权，抑制低置信测量进入优化 |
| **在线时空标定（OSC）** | 在激励充分且传感器可靠时估计 **IMU–LiDAR 时间偏移** 与 **旋转外参** |
| **建图扩展** | 优化位姿支撑 **彩色点云** 与 **LiDAR 引导 3D Gaussian Splatting** 稠密重建 |

```mermaid
flowchart TB
  subgraph sensors [ 异步传感器流 ]
    cam[ 相机 ]
    lid[ LiDAR ]
    imu[ IMU ]
    whl[ 轮速 可选 ]
    gps[ GNSS 可选 ]
  end
  order[ 时间戳排序<br/>统一测量队列 ]
  obs[ 可观测性感知初始化 ]
  osc[ 在线时空标定 OSC<br/>时间偏移 + 外参 ]
  frs[ 因子级可靠性调度 FRS<br/>门控 / 降权 ]
  win[ 统一滑窗因子图<br/>WIO / VIO / LIO / LVIO ]
  map[ 定位 + 建图<br/>点云 / 3DGS ]
  sensors --> order --> obs --> osc --> frs --> win --> map
```

## 工程实践

- **官方发布形态（2026-11 实查）：** [`sjtuyinjie/Ultra-Fusion`](https://github.com/sjtuyinjie/Ultra-Fusion)（`9235a960`）以 **预编译 Debian 包与 Docker** 形式分发——提供 **ROS1 Noetic（v0.1.3，含 Ultra-Fusion-Omni UFO 360° 相机 + LiDAR）** 与 **ROS2 Humble（v0.2.2）** 镜像（`ultrafusion_0.1.3_amd64.deb` / `ultrafusion-ros2_0.2.2_amd64.deb`），统一通过 `uf_node` + YAML 切换 WIO / VIO / LIO / LVIO 与轮速/GNSS 开关。
- **实机部署核查点：** 在启动自定义硬件前，先核实 YAML 内相机内参/外参、GNSS 开关与时间偏移初始边界，并按需开启 PCD 地图导出标志。

## 源码运行时序图

**不适用**（`sjtuyinjie/Ultra-Fusion@9235a960` 仅公开 `Dockerfile`、`Dockerfile.ros2`、`README.md` 与 `scripts/`，并分发预编译 `.deb` 二进制；估计器核心 C++ 源码当前闭源未公开，无法绘制可靠源码级函数调用时序）。

## 实验与评测（论文报告摘要）

| 基准 / 场景 | 配置亮点 | 论文结论（相对强基线） |
|-------------|----------|------------------------|
| **M3DGR** | WIO / VWIO / LWIO / **LVWIO** 分组 | 各兼容传感器组内综合排名前列；如 **Dark01** 夜间 ATE **0.08 m**；**Corridor01** 长廊退化 **0.02 m**（Rank 1） |
| **M2DGR-Plus** | 校园轮式 **LVWIO** | 平均漂移 **0.59% / 0.24 m**；FAST-LIVO2 **2.32% / 1.48 m**；Ground-Fusion++ 多序列失败 |
| **Isaac Sim 退化** | 隧道 / 野外几何弱约束 | 相对 FAST-LIVO、R3LIVE 等在 **Tunnel** 序列 RMSE 降至 **分米级** |
| **KAIST Urban 29** | 高速城市场景（峰值 **>29 km/h**） | 全 KAIST 平均漂移约 **0.38%**；长时 GNSS 辅助可降低漂移 |
| **GrandTour** | 四足 **LVIO** | **SPX-2 / SNOW-2 / EIG-1** 等序列 RTE **厘米级** 且多序列 Rank 1 |
| **MARS-LVIG** | 低空 UAV | 平均 rank / RMSE **1.5 / 1.47**；机场、岛屿等高空稀疏结构稳定 |
| **标定扰动** | 注入 IMU 时间偏移、外参旋转 | **±300 ms** 延迟下全模型仍 **~4 cm** 级；**10°** 外参扰动下优于 FAST-LIVO2 数个数量级 |
| **运行时** | i9-14900K，实时滑窗配置 | 每步优化 **5.48–10.73 ms** |

**消融：** FRS 对 LiDAR / 视觉 / 轮速分别带来显著 ATE 下降；**自适应初始化** 将平均启动延迟从 **4.642 s** 降至 **0.153 s**。

## 与其他工作对比

| 维度 | [FAST-LIO](./fast-lio.md) | FAST-LIVO2 | Ground-Fusion++ | Ultra-Fusion（本文） |
|------|------|------------|-----------------|--------------|
| 传感器栈 | 3D LiDAR + IMU（轻量 LIO） | 固定 CIL（相机-IMU-LiDAR） | CIDWGL，GNSS 可选，子系统模式绑定 | **CIDWGL，同一滑窗可配置 WIO/VIO/LIO/LVIO + 轮速/GNSS** |
| 耦合方式 | 紧耦合 IEKF | 紧耦合，固定栈 | 子系统级可靠性 | **统一滑窗因子图，图内因子级可靠性调度（FRS）** |
| 在线标定 | 无在线时空联调 | 有限 | 主要空间外参 | **在线时空标定（OSC：时间偏移 + 旋转外参）+ 可靠性门控** |
| 退化与扰动实测 | 几何退化场景易飘移 | M2DGR-Plus 平均漂移 `2.32% / 1.48 m`；10° 外参扰动下误差 `940 m` | M2DGR-Plus 多序列失败 | M2DGR-Plus LVWIO 平均漂移 **`0.59% / 0.24 m`**；±300 ms 延迟 `~4 cm` 级；10° 外参扰动保持稳定 |
| 评测规模与适用边界 | 经典 3D LIO 轻量基线 | 常规多传感器基准 | M3DGR 等地面序列 | **60+ 系统 + Isaac Sim 隧道退化 + 跨平台（轮/腿/UAV）**；极简 3D LIO 场景下全栈复杂度不划算 |

## 结论

**Ultra-Fusion 的取舍是「一个可配置估计器覆盖多平台」：与其为每种传感器组合维护一条管线，不如把 WIO/VIO/LIO/LVIO 放进同一滑窗，用图内门控而非子系统硬切换来对付退化。**

- 三个机制各对应一类失效：**可观测性感知初始化** 压缩启动延迟（平均 **4.642 s → 0.153 s**）；**FRS** 在因子层对退化模态门控降权（消融中对 LiDAR / 视觉 / 轮速分别带来显著 ATE 下降）；**OSC** 在线估时间偏移与外参（**±300 ms** 延迟下仍 ~4 cm 级，**10°** 外参扰动下优于 FAST-LIVO2 数个数量级）。
- 覆盖面是它的主要证据：M3DGR 夜间 **0.08 m**、长廊退化 **0.02 m**，M2DGR-Plus 平均漂移 **0.59% / 0.24 m**，GrandTour 四足 RTE 厘米级，MARS-LVIG 低空平均 rank/RMSE **1.5 / 1.47**；实时滑窗每步优化 **5.48–10.73 ms**。
- 适用边界：面向 **多模态 ITS 平台**（轮式 / 腿式 / 低空 UAV）；若只做极简 3D LIO，全模态 LVWIO + 在线标定的复杂度并不划算，[FAST-LIO](./fast-lio.md) 仍是更合适的轻量基线。
- 不要把结论外推成「传感器全开更好」：视觉在弱纹理 / 夜间仍会失效，LVIO 不必然优于 LIO，选型要回到 [LiDAR/VIO 选型对比](../comparisons/lidar-slam-lio-vio-selection.md)。
- 工程侧：代码与项目页已公开，M3DGR 提供退化与多模态评测数据；但真机落地仍需自行验证标定、时间同步与算力预算，ROS 2 / Nav2 衔接不在论文覆盖范围。

## 常见误区或局限

- **误区：「多传感器融合 = 把所有传感器永远全开」。** 本文强调 **可靠性调度**；退化模态应 **降权或门控**，而非硬融合。
- **误区：「LVIO 一定优于 LIO」。** 视觉在弱纹理/夜间仍可能失效；需结合 [选型对比](../comparisons/lidar-slam-lio-vio-selection.md) 与平台传感器配置判断。
- **局限：** 真机部署仍需 **传感器标定、时间同步与算力预算** 验证；ROS 2 工程集成与 Nav2 衔接需自行评估。
- **局限：** 与 [FAST-LIO](./fast-lio.md) 等 **轻量 LIO** 相比，全模态 LVWIO + 在线标定 **复杂度更高**，适合 **多模态 ITS 平台** 而非极简 3D LIO 场景。

## 关联页面

- [里程计与激光雷达融合定位](../methods/lidar-odometry-fusion.md) — 统一窗口按可靠性调度不同模态约束，需分别检查退化检测、初始化与时空标定。
- [Gauss-Newton（高斯-牛顿法）](../methods/gauss-newton.md) — 联合非线性残差的求解需结合可观测性理解，收敛不等于所有外参都被可靠辨识。

- [Calibrex](./calibrex.md) — 基于录包逐轴检查外参及可观测性，可作为多传感器部署前后的补充工具。

- [Sensor Fusion（概念）](../concepts/sensor-fusion.md) — 多模态融合与退化感知的一般语境
- [State Estimation（概念）](../concepts/state-estimation.md) — 位姿/速度估计在控制栈中的位置
- [LiDAR SLAM / LIO / VIO 选型](../comparisons/lidar-slam-lio-vio-selection.md) — 开源系统横向对照；本文提供 **退化与标定扰动** 维度的补充证据
- [导航·SLAM 栈总览](../overview/navigation-slam-autonomy-stack.md) — Nav2 上游里程计/SLAM 分层
- [状态估计知识链汇总](../overview/hub-state-estimation.md) — 纵深入口
- [FAST-LIO（实体）](./fast-lio.md) — 3D LIO 轻量基线对照

## 参考来源

- [ultra_fusion_arxiv_2606_21223.md](../../sources/papers/ultra_fusion_arxiv_2606_21223.md)
- [ultra_fusion.md](../../sources/repos/ultra_fusion.md)
- [m3dgr.md](../../sources/repos/m3dgr.md)
- Tian et al., *Ultra-Fusion: A Resilient Tightly-Coupled Multi-Sensor Fusion SLAM Framework under Sensor Degradation and Spatiotemporal Perturbation for Intelligent Transportation Systems*, arXiv:2606.21223, 2026 — <https://arxiv.org/abs/2606.21223>

## 推荐继续阅读

- [Ultra-Fusion 项目页](https://sjtuyinjie.github.io/ultrafusion-web/) — 交互点云/3DGS demo 与分场景视频
- [Ultra-Fusion 代码仓库](https://github.com/sjtuyinjie/Ultra-Fusion)
- [M3DGR 数据集仓库](https://github.com/sjtuyinjie/M3DGR) — 退化与多模态 ITS 评测数据
- Zheng et al., *FAST-LIVO2* — 固定 CIL 紧耦合 LVIO 强基线（<https://github.com/hku-mars/FAST-LIVO2>）
- Yin et al., *Ground-Fusion / Ground-Fusion++* — 同一团队 IROS 路线，对比 **统一估计器** 的演进

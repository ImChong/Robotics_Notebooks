---
type: task
tags: [drone-racing, quadrotor, uav, trajectory-optimization, reinforcement-learning, sim2real, navigation]
status: complete
updated: 2026-11-30
related:
  - ../concepts/quadrotor-differential-flatness.md
  - ../entities/paper-swift-drone-racing.md
  - ../entities/paper-monorace-champion-level-drone-racing.md
  - ../entities/paper-diffdreamer-quadrotor.md
  - ../comparisons/rl-vs-geometric-control.md
  - ../entities/flightmare.md
  - ../entities/betaflight.md
  - ../methods/trajectory-optimization.md
  - ../methods/reinforcement-learning.md
  - ../concepts/state-estimation.md
  - ../../roadmap/depth-drone-racing.md
sources:
  - ../../sources/papers/hanover_2024_autonomous_drone_racing_survey.md
  - ../../sources/papers/foehn_2021_time_optimal_quadrotor_cpc.md
  - ../../sources/papers/kaufmann_2023_swift_drone_racing.md
  - ../../sources/papers/monorace_arxiv_2601_15222.md
original:
  - ../../sources/papers/hanover_2024_autonomous_drone_racing_survey.md
  - ../../sources/papers/foehn_2021_time_optimal_quadrotor_cpc.md
  - ../../sources/papers/kaufmann_2023_swift_drone_racing.md
  - ../../sources/papers/monorace_arxiv_2601_15222.md
summary: "自主无人机竞速（ADR）：在强机体系推力饱和、非线性质阻力与有限算力传感器约束下，驾驶高推重比四旋翼沿空间门框序列实现时间最优穿行并达到人类世界冠军级的极端敏捷飞行任务。"
---

# 自主无人机竞速（Autonomous Drone Racing, ADR）

**自主无人机竞速（Autonomous Drone Racing）** 要求高推重比多旋翼仅凭机载算力与传感器（单目/双目相机、IMU、可选事件相机），在 50–100+ km/h、超过 4–5g 的极端过载下依次穿越三维赛道门框并最小化完赛总时间。系统入口见 [AI 竞速无人机纵深路线](../../roadmap/depth-drone-racing.md)。

## 一句话定义

> 自主无人机竞速是在单桨推力上下界、高频气动阻力、视觉运动模糊与机载计算时延同时逼近极限的条件下，求解并闭环执行“最快穿过三维赛道门框序列”的时间最优物理智能任务。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ADR | Autonomous Drone Racing | 自主无人机竞速，本任务页主题 |
| TWR | Thrust-to-Weight Ratio | 总推重比；竞速机通常达到 3–5 甚至更高 |
| CTBR | Collective Thrust and Body Rate | 总推力与机体系三轴角速度指令（主流外环动作空间） |
| CPC | Complementary Progress Constraints | 互补进度约束时间最优规划（Foehn et al., Sci. Rob. 2021） |
| VIO | Visual-Inertial Odometry | 视觉–惯性里程计，无 GPS/动捕时的机载状态估计基座 |
| BEM | Blade Element Momentum | 叶素动量空气动力理论；高速下取代简单线性阻力模型 |

## 为什么重要

- **空中敏捷物理智能的极限试金石：** 与低速巡检或悬停不同，竞速机把推进系统、结构姿态角、视觉帧间视差与飞控带宽全部推至饱和边界。
- **里程碑清晰可量化：** 从 **2016 年 IROS 首届自主无人机竞速赛**（~2 m/s）、**2019 AlphaPilot**（TU Delft 11 s / UZH 15 s vs 人类顶尖 6 s）、**2021 CPC**（动捕时间最优轨迹首度跑赢职业飞手）、**2023 [Swift](../entities/paper-swift-drone-racing.md)**（Nature 纯机载感知 + RL 首度 15/25 击败三位世界冠军）到 **2025 A2RL [MonoRace](../entities/paper-monorace-champion-level-drone-racing.md)**（纯单目卷积+500 Hz 直接电机输出破 100 km/h），直接衡量学术栈与人类顶尖体能–神经反应极限的距离。
- **技术外溢显著：** 驱动了微分平坦限界分析、高速残差空气动力辨识、异步事件视觉（[SSLA](../entities/paper-sa-2603-06228-low-latency-event-based-object-detection-with.md)）与高频 Sim2Real 工具链发展。

## 核心原理

```mermaid
flowchart LR
  Cam["单目 / 双目 / 事件相机"] --> Gate["门框分割与角点检测"]
  IMU["高频 IMU (16g+ 限幅监控)"] --> EKF["VIO / 状态估计 Kalman 滤波"]
  Gate --> EKF
  Model["17 维动力学 + BEM/残差气动"] --> EKF
  EKF --> Route{"控制范式两条路线"}
  Route -->|"经典分治栈"| Plan["时间最优规划 (CPC / HERMITE) -> NMPC / DFBC"]
  Route -->|"深度 RL 端到端进度优化"| Pol["PPO 策略 (100 Hz CTBR 或 500 Hz 直接电机)"]
  Plan --> FC["Betaflight / PX4 底层混控与电调"]
  Pol --> FC
```

### 1. 动力学特征与 17 维状态空间

Hanover 等（IEEE T-RO 2024）指出高敏捷竞速四旋翼标准状态空间为 \(\mathbf{x} = [\mathbf{p}, \mathbf{q}, \mathbf{v}, \boldsymbol{\omega}, \boldsymbol{\Omega}] \in \mathbb{R}^{17}\)，其中电机转速 \(\boldsymbol{\Omega} \in \mathbb{R}^4\) 的一阶滞后必须显式计入；高速飞行中线性阻力不再成立，需要叶素动量（**BEM**）或数据驱动 **NeuroBEM** 补偿诱导入流与压差阻力；OTC 高倍率 LiPo 电池（50–120C）在大油门段出现的电压跌落也必须辨识或在线自适应。

### 2. 两条技术演进路线对比

| 维度 | 经典规划–跟踪分治栈 | 深度 RL 端到端过门控制 |
|------|---------------------|------------------------|
| **代表系统** | CPC (Sci. Rob. 2021) + NMPC / [MIGHTY](../entities/paper-mighty-hermite-spline-trajectory-planning.md) | [Swift](../entities/paper-swift-drone-racing.md) (Nature 2023)、[MonoRace](../entities/paper-monorace-champion-level-drone-racing.md) (Sci. Rob. 2026)、[DiffDreamer](../entities/paper-diffdreamer-quadrotor.md) |
| **优化目标** | 预先求解无时间分配先验的时间最优轨迹 + 跟踪几何/NMPC | 直接针对“过门进度与最短耗时”优化期望回报，不强绑定参考轨迹 |
| **感知–控制耦合** | 假设估计器稳态较准，对 VIO 突变与大延迟需外环额外补偿 | 可在仿真中显式注入 VIO 漂移、角点像素误差与端到端通信延迟分布 |
| **动作输出接口** | 常见为全姿态设定点或 CTBR | CTBR（100 Hz，Swift）或绕过姿态内环直出 500 Hz 电机指令（MonoRace） |

## 工程实践

- **动作空间选型优先 CTBR，慎用直接电机：** 参见 [RL vs 几何控制对比](../comparisons/rl-vs-geometric-control.md) 与 [Betaflight](../entities/betaflight.md)；CTBR 由硬件陀螺仪 4–8 kHz 闭环，容忍机体重心偏移与螺旋桨更换；MonoRace 级 500 Hz 直接电机命令必须配套高频 IMU 饱和保护（超过 16g 时以动力学模型预测替代饱和加速度计读数）和严格系统辨识。
- **高并行仿真必须物理–渲染解耦：** 采用 [Flightmare](../entities/flightmare.md)（C++ 物理高达 200,000 Hz + Unity 按需渲染）或 Isaac Lab 做百万级采样，并像 Swift 一样接入真实飞行日志辨识残差阻力与感知延迟分布，而非只做盲目大范围噪声扰动。
- **相机外参赛道现场标定：** TPU 减振云台极易在轻微擦碰后偏折数度，导致已知门框几何重投影错位；可用机载分割掩码 IoU 与贝叶斯优化在赛道安全试飞一圈后自动化微调外参（MonoRace 实飞 ~1° 级恢复精度）。

## 局限与风险

- **门框赛道先验强假设：** 目前击败世界冠军的系统均预先知道赛道门框大致三维地图用于门序列匹配与滤波收敛；未知无图竞速与强动态障碍仍属开放前沿。
- **高速视觉极端失效：** 强逆光、镜头油污与 50+ km/h 下的运动模糊会让滚动快门特征与门框分割率剧跌，造成状态估计发散。
- **安全与撞机代价极高：** 碳纤维机体在 100 km/h 下发生硬碰撞会损毁传感器与电调，测试前务必走完 [Sim2Real 检查清单](../queries/sim2real-checklist.md) 并加设可控截停冗余。

## 关联页面

- [AI 竞速无人机纵深路线](../../roadmap/depth-drone-racing.md) — 本任务的 Stage 0–6 完整学习与实验路线
- [四旋翼微分平坦](../concepts/quadrotor-differential-flatness.md) — 解析轨迹规划何时成立、何时被单桨饱和打破
- [轨迹优化](../methods/trajectory-optimization.md) — 从 B-spline / Hermite 到 CPC 的时间最优方法体系
- [强化学习](../methods/reinforcement-learning.md) — PPO 与端到端敏捷策略训练基础
- [Flightmare](../entities/flightmare.md) / [Betaflight](../entities/betaflight.md) / [PX4 Autopilot](../entities/px4-autopilot.md) — 仿真与飞控底座
- [自主赛车竞速](./autonomous-car-racing.md) — 陆地高速极限控制与空中竞速的方法学对照

## 参考来源

- [hanover_2024_autonomous_drone_racing_survey.md](../../sources/papers/hanover_2024_autonomous_drone_racing_survey.md) — Hanover et al., *Autonomous Drone Racing: A Survey* (IEEE T-RO 2024, arXiv:2301.01755)
- [foehn_2021_time_optimal_quadrotor_cpc.md](../../sources/papers/foehn_2021_time_optimal_quadrotor_cpc.md) — Foehn et al., *Time-Optimal Planning for Quadrotor Waypoint Flight* (Science Robotics 2021)
- [kaufmann_2023_swift_drone_racing.md](../../sources/papers/kaufmann_2023_swift_drone_racing.md) — Kaufmann et al., *Champion-level drone racing using deep reinforcement learning* (Nature 2023)
- [monorace_arxiv_2601_15222.md](../../sources/papers/monorace_arxiv_2601_15222.md) — Bahnam et al., *MonoRace* (Science Robotics 2026 / arXiv:2601.15222)

## 推荐继续阅读

- [Swift 论文深度实体页](../entities/paper-swift-drone-racing.md)
- [MonoRace 论文实体页](../entities/paper-monorace-champion-level-drone-racing.md)
- [MIGHTY 五次 Hermite 样条规划器](../entities/paper-mighty-hermite-spline-trajectory-planning.md)
- [RL vs 几何控制公平比较指南](../comparisons/rl-vs-geometric-control.md)

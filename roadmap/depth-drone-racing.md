# AI 竞速无人机（Autonomous Drone Racing）

**首屏导读**：

- **为谁**：想让高推重比四旋翼在仅依赖机载相机、IMU 与算力的条件下，高速穿过连续门框并挑战人类 FPV 世界冠军极限的研究者与工程师。
- **路径**：Stage 0–3 完成动力学、感知、规划与跟踪。用跟踪控制器直接进入 Stage 5，或先做 Stage 4 的竞速 RL。两条分支共用飞控接口与接管检查，Stage 6 选学多机仿真。
- **纵深路线**：衔接[运动控制主路线](motion-control.md)的 L2（动力学与状态估计）与 L4–L5（轨迹优化/RL），并与[火箭回收控制](depth-rocket-landing.md)、[传统控制](depth-classical-control.md)、[Sim2Real](depth-sim2real.md) 共用刚体最优控制与延迟辨识框架；起点里程碑为 **2016 年首届 IROS 自主无人机竞速赛**。

## 按目标选读

<a id="study-guide"></a>

- **起步**　熟悉刚体运动与反馈控制后，读[四旋翼微分平坦性](../wiki/concepts/quadrotor-differential-flatness.md)，从一段平滑参考检查加速度、推力方向与姿态之间的关系。
- **任务选读**　带 Stage 3 跟踪器直达[仿真接管测试](#lab-d21)（T3）。七门赛道上模拟指令断流，执行过期动作或接管超时均判失败。要训练竞速策略再读 Stage 4。
- **研究复现**　参考[学习控制与几何控制对照](../wiki/entities/paper-rl-vs-gc.md)，两组使用相同的前馈信息、轨迹和推理时限。加入相同观测延迟后，过门率与跟踪误差的差异还在吗？
- **带回主线**　向 [M08](motion-control.md#module-m08) 交过门记录、超时计数与接管时间线。仿真、拆桨台架和受控实飞分别报告。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>动力学与平坦极限<br/><em>17维状态 / 单桨饱和 / BEM</em>"]
  S1["<b>Stage 1</b><br/>高速机载感知与估计<br/><em>VIO / 门角点 / 事件视觉</em>"]
  S2["<b>Stage 2</b><br/>时间最优轨迹规划<br/><em>Hermite vs MINCO vs CPC</em>"]
  S3["<b>Stage 3</b><br/>跟踪控制选型与分界<br/><em>DFBC / NMPC vs PPO</em>"]
  S4["<b>Stage 4</b><br/>竞速 RL 仿真<br/><em>Swift / MonoRace / DiffDreamer</em>"]
  S5["<b>Stage 5</b><br/>飞控接口与接管<br/><em>仿真回归 / Sim2Real</em>"]
  S6["<b>Stage 6</b><br/>多机竞速仿真与安全边界<br/><em>SwarmNxt / 编队 / CBF</em>"]

  S0 --> S1 --> S2 --> S3
  S3 -->|轨迹跟踪| S5
  S3 -->|竞速 RL| S4 --> S5
  S5 -->|选学| S6
  S5 -->|选做| Bench["台架标定与接管测试"] -->|通过后选做| Flight["受控首飞"]
  S5 -.->|残差气动与延迟日志回流| S0
  S4 -.->|非凸极值策略启发轨迹| S2
  S6 -.->|多机冲突降速重规划| S2

  classDef stage fill:#142a3a,stroke:#0d9488,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5,S6 stage
```

## 这条路径怎么用

- **适用人群：** 做**敏捷无人机穿越、机载单目/双目竞速、高速轨迹优化或空中 RL Sim2Real** 的研究者，以及需要理解「什么时候解析几何控制足够、什么时候必须上采样优化或 RL」的控制工程师。
- **前置要求**　熟悉刚体运动学、状态估计、反馈控制与 Python。轨迹跟踪分支按需补轨迹优化，训练竞速策略再补 PyTorch 与 PPO。
- 通过 Stage 5 的仿真接管测试即可完成 **[T3 仿真](motion-control.md#practice-evidence)**。台架和受控首飞均为选做，接管记录按测试环境分别带回[主线 L6](motion-control.md#l6-sim2real-chain)。
- 复现前核对论文的控制接口、仿真器版本和源码开放范围。缺少原始权重时注明替代方案，另报自训结果。

**与相邻路线的分工：**
- **vs [火箭回收控制](depth-rocket-landing.md)：** 火箭回收同样求解强推力约束 6-DoF 时间/燃料最优规划并跟踪姿态内环，但其核心是变质量着陆与 LCvx/SCvx 凸化；无人机竞速面向高 TWR 多旋翼连续多门框穿过、高速气动阻力与高帧率机载视觉漂移。
- **vs [导航（Navigation）](depth-navigation.md)：** 通用导航关注未知陌生空间的几何探索与长期 SLAM；竞速无人机假设赛道门框拓扑已知（或半已知），把全部传感器与算力预算压进 `5–10+ g` 的极致时间压缩。

---

## Stage 0 四旋翼动力学、微分平坦与执行器极限

**别再用「悬停线性化 + 均匀线性阻力」理解竞速机：一旦超过 10 m/s，单桨推力饱和、电机一阶滞后、BEM 气动阻力与高压降 LiPo 电池会同时接管物理特性。**

### 核心问题
- 为什么竞速无人机标准状态空间通常需要 **17 维** \(\mathbf{x} = [\mathbf{p}, \mathbf{q}, \mathbf{v}, \boldsymbol{\omega}, \boldsymbol{\Omega}] \in \mathbb{R}^{17}\)？其中四桨实际转速 \(\boldsymbol{\Omega}\) 为什么不能简单视为瞬时响应？
- **四旋翼微分平坦性**如何通过位置及其四阶导数（Snap）+ 偏航代数反解姿态与角速度？为什么一碰到单桨边界 \(T_i \in [T_{\min}, T_{\max}]\) 和强弯道耦合滚转（如 Split-S），最小 Snap 多项式就不再是真正的时间最优？
- 什么是叶素动量理论（**BEM**）与数据驱动 **NeuroBEM**？OTC 高倍率电池（50–120C）电压跌落如何随飞行进程削弱同一油门下的净推重比？

### 推荐读什么
- [四旋翼微分平坦（Quadrotor Differential Flatness）](../wiki/concepts/quadrotor-differential-flatness.md) — 本阶段核心理论基石
- [Autonomous Drone Racing: A Survey（Hanover 等, IEEE T-RO 2024）](../sources/papers/hanover_2024_autonomous_drone_racing_survey.md) — §II 详细梳理 17 维模型、BEM 与电池放电特性
- [单位四元数与 SO(3)](../wiki/formalizations/unit-quaternion-so3.md) · [SO(3) 旋转表示对比](../wiki/comparisons/so3-rotation-representations.md) · [李群与刚体运动](../wiki/formalizations/lie-group-rigid-body-motions.md) — 避开万向节锁是大角度倒飞与高速俯仰翻转的前提
- [多旋翼仿真—规划—飞控开源栈总览](../wiki/overview/multirotor-simulation-planning-control-stack.md) — 快速对齐四旋翼社区主流分层架构

### 推荐做什么
- 用 Python 编写 17 维竞速四旋翼刚体数值积分器（包含一阶电机时间常数 \(\tau_m \approx 20\text{–}35\,\text{ms}\) 与单桨 \([T_{\min}, T_{\max}]\) 饱和截断），对比“理想瞬时推力”与“带电机滞后 + 线/二次阻力”在同一阶跃滚转下的实际角速率响应差距。

### 学完输出什么
- 一份完整标注真实推进系统边界与气动阻力项的四旋翼动力学仿真内核，可供后续规划和 RL 训练通用。

---

## Stage 1 高速视觉–惯性感知、门框检测与事件相机

**超过 50–100 km/h 时，普通相机面临剧烈运动模糊、滚动快门果冻畸变与反向逆光过曝；同一时间，高达 7g 的过载震动还会直接打满 16g IMU 量程。**

### 核心问题
- 纯机载方案为什么必须把 **门框视觉识别 + 高频 IMU + 机体物理运动学模型** 放进滤波器，而不是仅靠视觉 PnP 或纯 VIO 积分？
- 全局快门相机（如 Swift）与低成本滚动快门 CMOS（如 MonoRace）各自的失真模式是什么？摔机擦碰造成 TPU 相机座偏转后，如何在现场免棋盘格快速找回亚度级外参？
- 为什么大推力与高速切门可能触发 IMU 加速度饱和？[MonoRace](../wiki/entities/paper-monorace-champion-level-drone-racing.md) 如何用“动力学模型预测替代饱和加速度计读数”把真机完赛率从 50% 拉升到 100%？
- 面对极端暗光与超高速相对运动，异步事件相机与稀疏线性注意力网络（[SSLA](../wiki/entities/paper-sa-2603-06228-low-latency-event-based-object-detection-with.md)）如何实现 10 µs 级单事件推理？

### 推荐读什么
- [状态估计（State Estimation）](../wiki/concepts/state-estimation.md) · [传感器融合（Sensor Fusion）](../wiki/concepts/sensor-fusion.md)
- [IMU 原理、算法与相机同步](../wiki/concepts/imu-principles-algorithms-camera-sync.md) — 硬件帧同步、曝光时间与滚动快门校正关键细节
- [扩展卡尔曼滤波（EKF）](../wiki/formalizations/ekf.md) · [ORB-SLAM3](../wiki/entities/orb-slam3.md) — 经典 VIO 紧耦合工程框架
- [SSLA-Det：空间稀疏线性注意力事件检测](../wiki/entities/paper-sa-2603-06228-low-latency-event-based-object-detection-with.md) — 低延迟异步事件目标检测前沿
- [FLAP：主动视野感知与敏捷导航](../wiki/entities/paper-flap-fov-active-perception-3d-navigation.md) — 兼顾相机 FOV 指向门框的轨迹–偏航协调方法

### 推荐做什么
- 复现一份基于门框分割重投影 IoU 的无标定板相机外参优化脚本（40 轮贝叶斯优化微调 pitch/roll/yaw 偏移）；体验 VIO 在纯快速滚转纹理稀疏段如何漂移并依赖门框先验拉回收敛。

### 学完输出什么
- 一条“前视门框角点/掩码检测 + IMU 饱和保护 + EKF 融合状态器”软件原型，具备外参标定与异常帧（RANSAC）剔除能力。

---

## Stage 2 时间最优轨迹规划与非凸推力边界

**把轨迹时间分配硬死成“固定分段时长”，相当于自动放弃了弯前重刹与弯心极限拉满推重比的可能性。**

### 核心问题
- 均匀 B-spline（[EGO-Planner](../wiki/entities/ego-planner-swarm.md)）、MINCO 与五次 **Hermite 样条（[MIGHTY](../wiki/entities/paper-mighty-hermite-spline-trajectory-planning.md)）** 在平坦空间时空联合优化中如何取舍高阶局部控制权与光滑度（Scaled Knot Derivatives）？
- 互补进度约束 **CPC**（[Foehn 等, Science Robotics 2021](../sources/papers/foehn_2021_time_optimal_quadrotor_cpc.md)）如何做到无须事先规定“第几秒穿过第几扇门”，而是直接在 `[T_min, T_max]` 单桨非凸约束下算出全场最短单圈时间？
- 为什么 CPC 算出来的离线极限轨迹耗时约 40 分钟无法在线重解，且实飞仍出现 ~0.7 m RMSE？如何衔接在线重规划器或强化学习策略吸收实时误差？

### 推荐读什么
- [轨迹优化（Trajectory Optimization）](../wiki/methods/trajectory-optimization.md) · [最优控制（Optimal Control）](../wiki/concepts/optimal-control.md)
- [MIGHTY（五次 Hermite 样条规划器）](../wiki/entities/paper-mighty-hermite-spline-trajectory-planning.md) — 兼具局部导数直接可控性与实时重规划速度的开源 ROS 2 方案
- [EGO-Planner Swarm](../wiki/entities/ego-planner-swarm.md) — 对比理解 B-spline 软约束集群规划定位
- [CPC 论文归档（uzh-rpg/rpg_time_optimal）](../sources/papers/foehn_2021_time_optimal_quadrotor_cpc.md) — 研读互补进度约束方程 \(\mu_k^j (\|\mathbf{p}_k - \mathbf{p}_{w_j}\|^2 - \nu_k^j) = 0\) 与 7 门 Vicon 实飞实验（TWR 3.30 跑出 6.12 s vs 人类 6.99 s）

### 推荐做什么
- 分别运行 `mit-acl/mighty`（平坦 Hermite 软约束避障与动态障碍）与 `uzh-rpg/rpg_time_optimal`（`example/optimization.py` 求解 7 门非凸时间最优轨迹），对比两者在穿门姿态滚转角峰值与求解耗时上的量级差。

### 学完输出什么
- 一组涵盖“高速避障平坦在线轨迹（MIGHTY）”与“绝对极限门框最小时间参照（CPC）”的定量基准曲线。

---

## Stage 3 高速轨迹跟踪：几何控制、NMPC 与 RL 的边界

**文献中很多「RL 远超经典几何控制」的对比其实拿未调参悬停增益或砍掉平坦前馈的 PID 当靶子；先把对称比较协议对齐，再决定跟踪外环用什么。**

### 核心问题
- 级联 PID、LQR、\(SE(3)\) 微分平坦几何控制（DFBC）、基于 [acados](../wiki/entities/acados.md) 的 **NMPC** 以及端到端 **RL** 在跟踪高速参考时各自的延迟、瞬态与约束处理特性是什么？
- UPenn GRASP [RL vs GC](../wiki/entities/paper-rl-vs-gc.md)（RSS 2025）揭示的**三大对比不对称（目标函数、任务同分布数据、前馈航点 \(H=10\)）** 是什么？对齐三项后两类方法真实差异落在哪里？
- 为什么稳态近零误差精跟踪仍常用几何控制/NMPC，而一阶电机滞后严重、域随机化跨度大或急需猛烈瞬态拉回时 PPO 更突出？

### 推荐读什么
- [PID 控制](../wiki/methods/pid-control.md) · [LQR](../wiki/formalizations/lqr.md)
- [模型预测控制（MPC）](../wiki/methods/model-predictive-control.md) · [非线性 MPC（NMPC）](../wiki/methods/nonlinear-model-predictive-control.md) · [acados](../wiki/entities/acados.md)
- [RL vs GC（论文实体）](../wiki/entities/paper-rl-vs-gc.md) · [RL vs 几何控制（选型对比）](../wiki/comparisons/rl-vs-geometric-control.md) · [MPC vs RL](../wiki/comparisons/mpc-vs-rl.md)

### 推荐做什么
- 在七门仿真赛道上跑通一个轨迹跟踪控制器，固定初态和赛道，分别记录正常输入与加入视觉延迟后的过门率和指令超时次数。保留失败回放，供 Stage 4 或 Stage 5 复测。
- 克隆并运行 `PratikKunapuli/rl-vs-gc`，对照打开/关闭未来前馈航点 `trajectory_horizon` 与一阶电机滞后（Table VII：`RL-Simple` vs `RL-Realistic`）对 Lissajous 高速跟踪回报的剧烈影响。

### 学完输出什么
- 可复现的跟踪基线与控制选型表。按速度等级列出仿真中的跟踪误差、约束违反次数和延迟，标明所用仿真器与控制器。

---

## Stage 4 深度 RL 与冠军级端到端竞速

**竞速 RL 分支**　用 Stage 3 的轨迹跟踪基线检验直接奖励过门进度的效果。只做轨迹跟踪时可跳到 Stage 5。

### 核心问题
- **[Swift（Nature 2023）](../wiki/entities/paper-swift-drone-racing.md)** 如何解决纯盲大范围域随机化跑不快的问题？（残差气动辨识 + 实测非参数 VIO/角点误差与延迟注入 + 100 Hz CTBR PPO 策略，正面 15/25 击败三位人类世界冠军，最快 17.47 s / >100 km/h / 5g）
- **[MonoRace（Sci. Rob. 2026）](../wiki/entities/paper-monorace-champion-level-drone-racing.md)** 在仅用消费级滚动快门单目 CMOS 且无外部定位下，如何用轻量网络 **500 Hz 直接输出四桨电机指令** 夺得 2025 A2RL 冠军（最高 28.23 m/s）？直出电机命令比 CTBR 多冒哪些风险？
- 当赛道门框自身高速运动时（动态门竞速），**[DiffDreamer](../wiki/entities/paper-diffdreamer-quadrotor.md)** 如何将学习外部动态的 **RSSM 世界模型** 与 **可微刚体仿真物理梯度（BPTT）** 拼接起来（Stop-Gradient 保护隐状态）？

### 推荐读什么
- [自主无人机竞速（任务总览页）](../wiki/tasks/autonomous-drone-racing.md)
- [强化学习（RL）](../wiki/methods/reinforcement-learning.md) · [PPO](../wiki/methods/ppo.md)
- [Swift（Nature 2023）](../wiki/entities/paper-swift-drone-racing.md) — 机载感知融合 + 残差标定 + 100 Hz CTBR 标杆
- [MonoRace（Sci. Rob. 2026）](../wiki/entities/paper-monorace-champion-level-drone-racing.md) — 单目滚动快门 + IoU 自标定 + IMU 饱和容错 + 500 Hz 电机输出
- [DiffDreamer（RA-L）](../wiki/entities/paper-diffdreamer-quadrotor.md) — 世界模型预测动态门与可微物理联合训练

### 推荐做什么
- 在七门仿真赛道上用 PPO 训练策略，奖励接近下一扇门和成功过门，惩罚角速度突变。记录总推力与机体角速度指令（CTBR）的时间戳、单位和超时判据。
- **研究对照**　给跟踪基线与进度奖励策略施加相同的视觉延迟（如 20 ms）和检测噪声，分别报告完赛率与完赛圈耗时，保留漏门和中途退出记录。

### 学完输出什么
- 训练与扰动配置、过门率、指令超时次数及 CTBR 接口日志。标明仿真或在环测试所用的软硬件，本阶段无需实飞。

---

## Stage 5 仿真器、飞控软件栈与真机 Sim2Real

**先验证失联时谁接管。** 使用 Stage 3 的跟踪控制器或 Stage 4 的竞速策略，先做仿真回归。实飞前还须完成飞控标定和台架接管测试。

### 核心问题
- **[Flightmare](../wiki/entities/flightmare.md)** 的 ZeroMQ 解耦双引擎（200,000 Hz Flightlib + 230 Hz Unity）与 **[gym-pybullet-drones](../wiki/entities/gym-pybullet-drones.md)** 各自该用在竞速项目哪个阶段？
- 真机底层飞控选择 **[Betaflight](../wiki/entities/betaflight.md)**（Acro 陀螺内环接收伴机 CTBR）还是 **[PX4 Autopilot](../wiki/entities/px4-autopilot.md)**（uXRCE-DDS + `vehicle_rates_setpoint` / Offboard）？Blackbox 滤波与 PID 延迟怎么直接写进仿真器闭环？
- 系统辨识（[System Identification](../wiki/concepts/system-identification.md)）、[域随机化](../wiki/concepts/domain-randomization.md)与控制延迟建模该如何组合，才能不牺牲极速包络又实现可靠 [Sim2Real](../wiki/concepts/sim2real.md)？

### 推荐读什么
- [Flightmare](../wiki/entities/flightmare.md) · [gym-pybullet-drones](../wiki/entities/gym-pybullet-drones.md)
- [Betaflight](../wiki/entities/betaflight.md) · [PX4 Autopilot](../wiki/entities/px4-autopilot.md)
- [系统辨识（System Identification）](../wiki/concepts/system-identification.md) · [域随机化（Domain Randomization）](../wiki/concepts/domain-randomization.md) · [控制环路延迟建模](../wiki/formalizations/control-loop-latency-modeling.md)
- [Sim2Real](../wiki/concepts/sim2real.md) · [Sim2Real 检查清单](../wiki/queries/sim2real-checklist.md)

<a id="lab-d21"></a>

### 推荐做什么
- **仿真回归**　用已有 Blackbox / ULog 数据或仿真参数设置内环滞后与指令延迟，注明来源。复测七门赛道，只在仿真中注入断流，检查超时指令是否被拒绝、备用控制是否按预设时限接管。
- **台架与首飞（选做）**　仿真通过后，参照 [Sim2Real 检查单](../wiki/queries/sim2real-checklist.md)，先在拆桨台架上完成飞控标定、通道映射和人工接管复测。接管失败或状态异常即停止。通过后才考虑在获准的隔离场地按平台规程受控首飞。

### 学完输出什么
- **T3 仿真**　提交基线、扰动及失败回放，列出过门率、指令超时次数与接管延迟。执行过期指令或接管超时均判失败。
- **T4 实测（选做）**　写明机型、固件与保护配置。台架提交标定及接管复测记录，实飞另交带时间戳的飞控与接管日志。仅有台架数据时，结论限于台架。

---

## Stage 6 多机竞速、动态避障与安全边界

**当两台以上竞速无人机同时冲向同一扇门框时，空气动力下洗扰动、分布式轨迹交互与硬安全屏障瞬间取代单机最优变成第一优先级。**

### 核心问题
- 多机竞速中每架机如何低延迟地与邻机分享意图表征，并在通信丢包下保持安全半径（参考 [SwarmNxt](../wiki/entities/paper-swarmnxt.md) 的 ROS 2 `domain_bridge` + HDSM 规划 + 100 Hz `acados` MPC，以及 [Quad-Swarm-RL](../wiki/entities/quad-swarm-rl.md) 的多机 MARL 避碰）？
- 如何在微小型多旋翼群（如 [Crazyswarm2](../wiki/entities/crazyswarm2.md)）与全算力自主机体（如 OmniNxt/SwarmNxt）间选型测试双机/六机对抗赛道？
- 当底层神经网络输出极度激进动作甚至感知突发错误时，如何引入[控制障碍函数（CBF）](../wiki/concepts/control-barrier-function.md)或[安全强化学习（Safe RL）](../wiki/methods/safe-rl.md)防止机间相撞或冲破场地护网？

### 推荐读什么
- [SwarmNxt：开源敏捷空中蜂群平台](../wiki/entities/paper-swarmnxt.md) — 基于 OmniNxt 的 Ansible 部署 + HDSM + `acados` 自适应 MPC 6 机零碰撞真机全栈
- [Crazyswarm2](../wiki/entities/crazyswarm2.md) · [Quad-Swarm-RL](../wiki/entities/quad-swarm-rl.md) — 轻量微四轴与多机互避 RL 对照
- [控制障碍函数（CBF）](../wiki/concepts/control-barrier-function.md) · [安全强化学习（Safe RL）](../wiki/methods/safe-rl.md) — 约束保障与安全护栏机制

### 推荐做什么
- 完成 Stage 5 仿真接管测试后，用 `SwarmNxt` 或 `Quad-Swarm-RL` 在仿真中测试两机或四机过门避让。只在仿真中注入 10–30 ms 通信延时与 1% 丢包，对比仅靠局部观察和使用轨迹广播与 CBF 滤波时的碰撞率。

### 学完输出什么
- 一套完整的多机竞速与场内围栏安全守护设计说明，涵盖通信超时回退策略、安全距离阈值与急停触发逻辑。

---

## 领域里程碑编年史

| 年份 | 代表事件 / 论文 | 核心技术突破 |
|------|---------------|--------------|
| 2016 | **首届 IROS 自主无人机竞速赛** | 确立视觉门框赛道规范；早期依赖光学流与保守航点飞行 |
| 2019 | **Lockheed Martin AlphaPilot** | 真机高速大场赛道检验（TU Delft 11 s / UZH 15 s vs 人类 6 s），揭露感知–控制延迟鸿沟 |
| 2020 | **Flightmare（CoRL 2020）** | 开源物理（200 kHz）与 Unity 渲染（230 Hz）解耦四旋翼 RL 仿真基础设施 |
| 2021 | **CPC（Science Robotics 2021）** | 求解出非凸单桨约束下真实时间最优多门轨迹（6.12 s vs 人类 6.99 s，动捕室内） |
| 2023 | **[Swift](../wiki/entities/paper-swift-drone-racing.md)（Nature 2023）** | **纯机载视觉融合 + 残差校准 PPO 策略**以 **15/25** 正式赛绩首度击败三位人类世界冠军 |
| 2025–2026 | **[MonoRace](../wiki/entities/paper-monorace-champion-level-drone-racing.md)（A2RL 2025 / Sci. Rob. 2026）** | **单目滚动快门 + 500 Hz 直接电机控制 + 16g IMU 饱和补偿**在 A2RL 突破 100 km/h 夺冠 |

---

## 常见高频翻车点排障清单

| 故障症状 | 最可能根因 | 对症排查入口 |
|---------|-----------|--------------|
| 真机进入 Split-S 大俯仰角时滤波瞬间发散撞门 | 机体系高频震动叠加高推力打满 IMU 量程上限（~16g） | 加入 [MonoRace](../wiki/entities/paper-monorace-champion-level-drone-racing.md) 式模型预测加速度替补与位置方差膨胀机制 |
| 轻微擦碰后同一视觉算法突然连串漏门 | TPU 云台偏斜数度导致已知门框地图重投影错位 | 运行基于分割掩码 IoU 的 40 步贝叶斯外参在线微调 |
| 仿真里跑极快但上真机高频震荡甚至炸电调 | 训练中未建电机一阶滞后、Betaflight 滤波延迟或直接用刚体 Bang-Bang 动作 | 参见 [RL vs GC](../wiki/entities/paper-rl-vs-gc.md) 一阶电机模型与 [Betaflight](../wiki/entities/betaflight.md) Blackbox 调参 |
| 比较经典几何控制时觉得它远逊 RL，换高前馈轨迹还是跟不住 | 未向几何控制器下发基于微分平坦性的高阶前馈 \(\ddot{\mathbf{p}}_d, \boldsymbol{\omega}_d, \dot{\boldsymbol{\omega}}_d\)（对应加速度、Jerk 与 Snap）或仍用悬停手调 PD | 参见 [四旋翼微分平坦](../wiki/concepts/quadrotor-differential-flatness.md) 与 [RL vs 几何控制对比](../wiki/comparisons/rl-vs-geometric-control.md) |

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 17 维动力学、微分平坦与执行器界 | [四旋翼微分平坦](../wiki/concepts/quadrotor-differential-flatness.md) · [多旋翼栈总览](../wiki/overview/multirotor-simulation-planning-control-stack.md) |
| Stage 1 | 机载高速视觉、IMU 同步与事件感知 | [状态估计](../wiki/concepts/state-estimation.md) · [SSLA-Det](../wiki/entities/paper-sa-2603-06228-low-latency-event-based-object-detection-with.md) |
| Stage 2 | 平坦时空联合规划 vs 非凸时间最优 CPC | [MIGHTY](../wiki/entities/paper-mighty-hermite-spline-trajectory-planning.md) · [轨迹优化](../wiki/methods/trajectory-optimization.md) |
| Stage 3 | 几何控制 / NMPC / RL 对称选型 | [RL vs 几何控制](../wiki/comparisons/rl-vs-geometric-control.md) · [acados](../wiki/entities/acados.md) |
| Stage 4 | 竞速 RL 仿真与跟踪基线对照（选学） | [Swift](../wiki/entities/paper-swift-drone-racing.md) · [MonoRace](../wiki/entities/paper-monorace-champion-level-drone-racing.md) · [DiffDreamer](../wiki/entities/paper-diffdreamer-quadrotor.md) |
| Stage 5 | 飞控与接管验证，实测选做 | [Flightmare](../wiki/entities/flightmare.md) · [Betaflight](../wiki/entities/betaflight.md) · [Sim2Real](../wiki/concepts/sim2real.md) |
| Stage 6 | 多机避碰仿真（选学） | [SwarmNxt](../wiki/entities/paper-swarmnxt.md) · [控制障碍函数](../wiki/concepts/control-barrier-function.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（完整目录见[路线总览](motion-control.md#depth-optional-index)）：
  - [AI 竞速赛车纵深](depth-car-racing.md) — 地面高机动极限控制对照（抓地优化 vs 漂移控制与轮胎摩擦饱和）
  - [火箭回收控制](depth-rocket-landing.md) — 航天 6-DoF 约束最优制导与嵌入式凸优化对照
  - [传统模型控制](depth-classical-control.md) — MPC、LQR 与非线性最优控制通用底座
  - [Sim2Real](depth-sim2real.md) — 系统辨识、域随机化与执行器延迟校准深度展开
  - [安全控制](depth-safe-control.md) — CBF 与安全滤波器保障硬安全边界
  - [导航（Navigation）](depth-navigation.md) — 未知环境 SLAM 与通用局部规划对照
  - [双/多机器人协作](depth-multi-robot-collaboration.md) — Stage 6 多机竞速避碰（SwarmNxt / Quad-Swarm-RL / Crazyswarm2）的多主体协作底座

## 参考来源

- [hanover_2024_autonomous_drone_racing_survey.md](../sources/papers/hanover_2024_autonomous_drone_racing_survey.md) — Hanover et al., *Autonomous Drone Racing: A Survey* (IEEE T-RO 2024, arXiv:2301.01755)
- [foehn_2021_time_optimal_quadrotor_cpc.md](../sources/papers/foehn_2021_time_optimal_quadrotor_cpc.md) — Foehn, Romero, Scaramuzza, *Time-Optimal Planning for Quadrotor Waypoint Flight* (Science Robotics 2021, `uzh-rpg/rpg_time_optimal`)
- [kaufmann_2023_swift_drone_racing.md](../sources/papers/kaufmann_2023_swift_drone_racing.md) — Kaufmann et al., *Champion-level drone racing using deep reinforcement learning* (Nature 2023)
- [monorace_arxiv_2601_15222.md](../sources/papers/monorace_arxiv_2601_15222.md) — Bahnam et al., *MonoRace* (Science Robotics 2026 / arXiv:2601.15222)
- [diffdreamer_arxiv_2610_31617.md](../sources/papers/diffdreamer_arxiv_2610_31617.md) — Li et al., *DiffDreamer* (arXiv:2610.31617)
- [leveling_playing_field_rl_vs_gc_arxiv_2506_17832.md](../sources/papers/leveling_playing_field_rl_vs_gc_arxiv_2506_17832.md) — Kunapuli et al., *Leveling the Playing Field* (RSS 2025)
- [mighty_arxiv_2511_10822.md](../sources/papers/mighty_arxiv_2511_10822.md) · [swarmnxt_arxiv_2609_11382.md](../sources/papers/swarmnxt_arxiv_2609_11382.md) · [ssla_arxiv_2603_06228.md](../sources/papers/ssla_arxiv_2603_06228.md)
- [flightmare_arxiv_2009_00563.md](../sources/papers/flightmare_arxiv_2009_00563.md) · [gym_pybullet_drones_arxiv_2103_02142.md](../sources/papers/gym_pybullet_drones_arxiv_2103_02142.md) · [betaflight.md](../sources/repos/betaflight.md) · [px4_autopilot.md](../sources/repos/px4_autopilot.md)
- 起点里程碑：2016 首届 IROS Autonomous Drone Racing Competition（IEEE IROS，2016，见 Hanover 等 IEEE T-RO 2024 Survey §I）

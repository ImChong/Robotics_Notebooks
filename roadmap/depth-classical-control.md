# 传统模型控制（Classical Control）

**首屏导读**：

- **为谁**：想用基于模型的传统控制栈驱动人形机器人的人。
- **路径**：Stage 0–4 · 动力学与优化基础 → LIP/ZMP → DCM → Centroidal 轨迹优化 → MPC → TSID / WBC 与真机落地。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支。

## 按目标选读

<a id="study-guide"></a>

- **起步**　带上状态估计和关节反馈，先用[线性倒立摆](../wiki/concepts/lip-zmp.md)画出质心与支撑区的关系，再看速度如何影响下一步落点。
- **任务选读**　先用 CPU 做[单步时序](#lab-d05)。提前切换支撑或落脚后未停稳均保留失败帧。T3 验冲击时换用带接触动力学的仿真，再接 Stage 4 全身控制。
- **研究复现**　从固定落脚点走到[可捕获性约束的足步规划](../wiki/entities/paper-capturability-footstep-mpc.md)。固定走廊、推扰序列和求解时限，允许调整落点后，恢复率与超时率如何变化？
- **带回主线**　给 [M05](motion-control.md#module-m05) 交足端参考、实际触地时刻和未恢复回合，区分运动学回放与接触仿真。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>动力学与优化基础<br/><em>浮动基动力学 / QP</em>"]
  S1["<b>Stage 1</b><br/>简化模型步态<br/><em>LIP/ZMP / DCM</em>"]
  S2["<b>Stage 2</b><br/>Centroidal 与轨迹优化<br/><em>接触力锥约束</em>"]
  S3["<b>Stage 3</b><br/>MPC 实时规划<br/><em>凸 MPC / NMPC</em>"]
  S4["<b>Stage 4</b><br/>TSID / WBC 落地<br/><em>HQP + 状态估计</em>"]

  S0 --> S1 --> S2 --> S3 --> S4

  classDef stage fill:#142a3a,stroke:#9b59b6,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4 stage
```

## 这条路径怎么用

- 目标读者是想系统掌握 model-based 人形控制主干、而非直接上 RL 的工程师或研究者
- 需要线性代数、基础动力学直觉；凸优化会随路线逐步补
- 已会估计和关节反馈的读者可以先做 [Stage 1 单步练习](#lab-d05)，把同一份接触时序交给 Stage 2 的轨迹优化和 Stage 4 的全身控制。

**和主路线的关系：**
- 本路线就是主路线 L2–L4 的"传统控制主干"纵深展开版：主路线求广度，本路线求把每一层写成可运行的控制器
- 如果你走 [RL 纵深](depth-rl-locomotion.md) 到 Stage 3 需要和 MPC/WBC 结合，本路线是对应的理论与工程补给线
- 学完本路线，再看 [WBC vs RL](../wiki/comparisons/wbc-vs-rl.md) 和 [MPC vs RL](../wiki/comparisons/mpc-vs-rl.md) 会有完全不同的判断力

---

## Stage 0 动力学与优化基础

### 前置知识
- 线性代数（矩阵运算、最小二乘）
- 刚体力学基本直觉（力、力矩、惯量）
- Python 熟练

### 核心问题
- 浮动基（floating-base）动力学和固定基机械臂动力学差在哪
- 为什么现代人形控制器几乎都归结为解 QP
- 最优控制问题的标准形式长什么样

### 推荐读什么

- [RoboVellum](../wiki/entities/robovellum.md) — 在入门阶段用 PID 与有限时域 LQR 交互算例练习误差、终端代价与验收口径，不替代多刚体动力学。
- [Floating-Base Dynamics](../wiki/concepts/floating-base-dynamics.md)
- [单位四元数与 SO(3)](../wiki/formalizations/unit-quaternion-so3.md) — Stage 0 姿态状态、世界系/本体系误差、角速度积分与欧拉奇异区验证（附 Zane Hub 工程案例勘误）
- [MPC 预测模型完整推导](../wiki/formalizations/mpc-prediction-model-from-floating-base-dynamics.md) — Stage 0 从单摆虚功、点雅可比推导浮动基动力学，为 Stage 3 预测模型建立物理基础
- [Quadratic Programming](../wiki/formalizations/quadratic-programming.md)
- [Optimal Control](../wiki/concepts/optimal-control.md)
- [LQR](../wiki/formalizations/lqr.md)
- [Modern Robotics 教材](../wiki/entities/modern-robotics-book.md) — Chapter 8（动力学）
- [Query：Pinocchio 快速上手](../wiki/queries/pinocchio-quick-start.md)
- [建模与求解（控制问题框架）](../wiki/concepts/modeling-and-solving-for-control.md) — 先确定状态/输入/动力学与约束，再选 QP/MPC/iLQR/RL 等求解器，是 Model-based 与 Learning-based 的共同上游

### 推荐做什么
- 用 [Pinocchio](../wiki/entities/pinocchio.md) 加载一个人形 URDF，计算质心、惯量矩阵和重力项
- 用 CVXPY 手写一个小 QP（例如带约束的最小二乘），理解约束激活的含义

### 学完输出什么
- 能写出浮动基动力学方程 \(M\dot v + h = S^\top\tau + J_c^\top f_c\) 并解释每一项
- 能把一个简单控制问题手工转成 QP 标准形式

---

## Stage 1 简化模型步态（LIP/ZMP → DCM）

### 核心问题
- 为什么人形步行可以先用线性倒立摆（LIP）近似
- ZMP 稳定判据到底在说什么、什么时候失效
- Capture Point / DCM 相比 ZMP 多解决了什么问题

### 推荐读什么
- [LIP / ZMP](../wiki/concepts/lip-zmp.md)
- [ZMP-LIP 形式化](../wiki/formalizations/zmp-lip.md)
- [Capture Point / DCM](../wiki/concepts/capture-point-dcm.md)
- [Locomotion 任务地图](../wiki/tasks/locomotion.md) 与 [Footstep Planning](../wiki/concepts/footstep-planning.md)
- [SLIP + VMC（弹簧负载倒立摆与虚拟模型控制）](../wiki/methods/slip-vmc.md) — LIP 之后、WBC 之前的中间简化层：弹簧腿近似支撑相 + 虚拟阻抗力映射到关节力矩
- [Overleap：双自由度弹跳腿分阶段力矩控制](../wiki/entities/overleap.md) — 可运行的 2-DOF 工程案例：下蹲/收腿关节 PD，蹬地 sin² 期望足端力经 Jᵀ 映射电机力矩；注意它不是 GRF 闭环
- Kajita et al., *Biped Walking Pattern Generation by using Preview Control of ZMP* (2003)

### 推荐做什么
- 实现一维 LIP 模型，用 ZMP preview control 生成质心轨迹
- 加入 DCM 反馈，观察推一把（push recovery）后落脚点如何调整

### 学完输出什么
- 能推导 LIP 动力学并解释 ZMP 与支撑多边形的关系
- 能生成一段能跟踪的质心 + 落脚点参考轨迹

<a id="lab-d05"></a>

### 单步练习 · 从落脚点到触地事件

从[主线 M03 的状态估计](motion-control.md#module-m03)和 [M04 的关节反馈](motion-control.md#module-m04)出发，先走一步再停稳。在仓库根目录运行 `python3 examples/roadmap/run.py`，用[共用 CPU 样例](../examples/roadmap/README.md)的 `runs/roadmap/steps.csv` 对齐支撑状态、左右足位置与质心参考。样例按给定的运动学约束摆脚，滑移量只检查支撑足是否保持原位。触地冲击需要另用带接触动力学的仿真器验证。

1. **排时序。** 固定模型、地面坐标系、初态、控制周期和左右脚初始位置。先双支撑，再左脚支撑、右脚摆动，右脚确认触地后回到双支撑。逐拍记录计划与实际支撑脚，分别标出离地、计划触地和检测触地的时刻。
2. **生成参考。** 把离地到计划触地的时间归一化为 `u ∈ [0, 1]`。在水平地面上，用 `s = 10u³ − 15u⁴ + 6u⁵` 从起点插值到落脚点，足底高度取 `16h u²(1−u)²`，其中 `h` 是抬脚高度。核对两端位置和零速度、摆动中点高度，再检查足尖在预先指定的越障区间内的最小净空。不要把起落两端的零高度算成擦碰。
3. **接入反馈。** 在接触仿真中仅改变落脚面高度，分别使触地提前和延后。沿用同一触地判据和确认时长，记录触地时差（检测值减计划值）与接触力峰值。提前触地时停止下压并重算支撑约束，延迟时保持原支撑，未确认前不向摆动足分配支撑力。超出预设等待时限则中止并保存回放。

**带回 [M05](motion-control.md#module-m05)。** 交足端位置与速度参考、接触时间表和正常、提前、延后三组结果。逐组列出支撑足滑移、质心跟踪误差、支撑约束残差和停稳状态。误切支撑、擦碰、约束越界或超时均记失败。简化模型未模拟的量标为未验证，不能填零。进阶对照可在相同地形上比较固定时序与触地事件切换的冲击和跌倒率。

**把估计误差带回反馈控制。** 运行[状态估计的接触融合实验](depth-state-estimation.md#lab-n1)，在 `runs/roadmap/n1/metrics.csv` 选 `controller=feedback`。按相同种子配对 `fixed` 和 `weighted`，对照正常、滑移、掉线三组的速度估计误差、速度跟踪误差和限幅占比。回到 `steps.csv` 找首次接触置信度下降和控制请求被修正的时刻。提前失稳须列出发生时间，不能仅比较幸存回合均值。

---

## Stage 2 Centroidal 动力学与轨迹优化

### 核心问题
- Centroidal dynamics 为什么是"全身动力学"和"简化模型"之间的最佳折中
- 接触力锥（friction cone / contact wrench cone）约束怎么进优化
- 轨迹优化（TO）和实时控制的分工是什么

### 推荐读什么
- [Centroidal Dynamics](../wiki/concepts/centroidal-dynamics.md)
- [Contact Wrench Cone](../wiki/formalizations/contact-wrench-cone.md)
- [Friction Cone](../wiki/formalizations/friction-cone.md)
- [Trajectory Optimization](../wiki/methods/trajectory-optimization.md)
- Orin et al., *Centroidal dynamics of a humanoid robot* (2013)
- [SE(3) 切空间浮动基轨迹优化](../wiki/entities/paper-se3-tangent-to.md) — 同一 Ipopt 配点设定下对比欧拉/四元数/SE(3) 切空间参数化，G1 后空翻与 Go2 侧空翻只有切空间翻成功
- [AHMP](../wiki/entities/paper-ahmp.md) — 在 SE(3) 切空间 TO 之外加一层 CEM-MD 接触序列发现，Talos 扶手走廊 20/20 可行；与上一条同属 Patras LAR 谱系

### 推荐做什么
- 用 [Crocoddyl](../wiki/entities/crocoddyl.md) 或手写 DDP 求解一个 centroidal 轨迹优化问题
- 对比有 / 无摩擦锥约束时优化出的接触力差异

### 学完输出什么
- 能写出 centroidal momentum 动力学并解释角动量项的作用
- 能对一段步态离线求解出物理可行的质心 + 接触力轨迹

---

## Stage 3 MPC 实时规划

### 核心问题
- 把 Stage 2 的优化放进实时循环需要牺牲什么（模型精度 vs. 求解频率）
- 凸 MPC 和 NMPC 各适合什么场景
- LQR / iLQR 和 MPC 是什么关系

### 推荐读什么
- [Model Predictive Control (MPC)](../wiki/methods/model-predictive-control.md)
- [Nonlinear MPC](../wiki/methods/nonlinear-model-predictive-control.md)
- [SRBD + 凸 MPC + WBC](../wiki/concepts/srbd-convex-mpc-wbc.md) — 单刚体近似质心运动的凸 MPC 分层架构，人形实时行走的工程主流折中
- [Centroidal NMPC + WBC 栈](../wiki/methods/centroidal-nmpc-wbc-stack.md) — 质心动力学 + 非线性 MPC，比凸 SRBD-MPC 更高保真的传统控制顶层
- [磁场感知四足控制](../wiki/entities/paper-magnet-aware-legged-control.md) — 将姿态相关外力旋量同时纳入质心 MPC 和 WBC，对照完整物理仿真与 HIL 数值注入的证据边界。
- [LQR / iLQR](../wiki/methods/lqr-ilqr.md)
- [CBWBT](../wiki/entities/cbwbt-heuristic-whole-body-tracking.md) — 200 Hz 状态观测、50 Hz iLQR 滚动规划与接触规则；以 14 种本体仿真案例核对模型准确度、延迟和参考可行性。
- [MPC vs RL](../wiki/comparisons/mpc-vs-rl.md)
- [Query：MPC 求解器选型](../wiki/queries/mpc-solver-selection.md) 与 [Query：MPC 调参指南](../wiki/queries/mpc-tuning-guide.md)
- [可捕获性约束的安全走廊足步规划](../wiki/entities/paper-capturability-footstep-mpc.md) — 针对狭窄动态走廊的双足安全足步规划，比较线性可达集 / MIP 与可捕获性感知 MPC 的算力与可行域权衡
- [μMPC](../wiki/entities/paper-micrompc.md) — 离线编译 Koopman 提升动态的控制到输出映射，分开比较优化器与整机时延。
- Di Carlo et al., *Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control* (2018)

### 推荐做什么
- 实现一个基于简化模型（LIP 或 single rigid body）的凸 MPC，在仿真里跟踪速度指令
- 调 horizon 长度和求解频率，观察对稳定性和计算量的影响

### 学完输出什么
- 能解释 receding horizon 的工作方式和 warm start 的意义
- 一个能在仿真里实时跑的简化模型 MPC 步态控制器

---

## Stage 4 TSID / WBC 与真机落地

### 核心问题
- MPC 输出的质心/接触计划怎么变成每个关节的力矩
- TSID 和 HQP 任务分层怎么设计（接触约束 > 质心跟踪 > 姿态 > 正则化）
- 真机上状态估计误差和接触检测误差怎么处理

### 推荐读什么
- [TSID](../wiki/concepts/tsid.md) 与 [TSID 形式化](../wiki/formalizations/tsid-formulation.md)
- [Whole-Body Control](../wiki/concepts/whole-body-control.md)
- [HQP](../wiki/concepts/hqp.md)
- [零空间控制](../wiki/concepts/null-space-control.md) — 7 轴显式投影；HQP 是其不等式升级
- [MPC-WBC 集成](../wiki/concepts/mpc-wbc-integration.md)
- [hunter_bipedal_control｜双足 SQP-MPC + WBC](../wiki/entities/cn-os-hunter-bipedal-control.md) — 以 EC-Hunter80-V01 为例追踪 OCS2 MPC、Kalman 状态估计、WeightedWbc 与 Gazebo/MuJoCo/真机 ROS1 接口
- [State Estimation](../wiki/concepts/state-estimation.md) 与 [Contact Estimation](../wiki/concepts/contact-estimation.md)
- [SG-ODOM：稳定性门控 + 事件驱动本体里程计](../wiki/entities/paper-sg-odom-2611-20710.md) — ANYmal/Spot/G1 的 InEKF/Fixed-Lag 对照；区分触地、稳定接触及 IMU-only 更新上限，适合本 Stage 真机状态估计复现
- [Kinetics Observer：接触力—质心动力学紧耦合 MEKF](../wiki/entities/paper-kinetics-observer-2406-13267.md) — RHP Friends / HRP-5P 以 IMU、wrench 联合校正接触滑移与外扰；与 SG-ODOM 的稳定接触调度互补
- [Query：WBC 实现指南](../wiki/queries/wbc-implementation-guide.md) 与 [Query：WBC 调参指南](../wiki/queries/wbc-tuning-guide.md)
- [重力补偿](../wiki/concepts/gravity-compensation.md) — 真机落地前的悬空 $\tau=g(q)$ 验收
- [G1 Confined-Space WBP](../wiki/entities/paper-g1-confined-space-wbp.md) — 三阶段全身规划（环境 TO→可微 SCA→全阶动力学）+ 残差 RL 跟踪，Unitree G1 真机穿越超 NIST 狭窄环境；代码未开源

### 推荐做什么
- 用 TSID（或 [Drake](../wiki/entities/drake.md) / 自研 QP）实现一个站立平衡 WBC，接上 Stage 3 的 MPC 输出
- 复用[单步练习](#lab-d05)的时间表与足端参考，把支撑足固定和力矩限幅写成约束，把摆动足跟踪写成任务。对照计划与实际接触切换，标出最先超限的约束和对应控制周期。
- 给仿真加观测噪声与接触延迟，验证估计器 + WBC 的鲁棒性

### 学完输出什么
- 一条"MPC → WBC → 关节力矩"的完整仿真控制链
- 能解释任务优先级冲突时 HQP 的行为，并知道真机部署时先查哪些信号

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 动力学与 QP 基础 | [Floating-Base Dynamics](../wiki/concepts/floating-base-dynamics.md) |
| Stage 1 | 简化模型步态 | [LIP / ZMP](../wiki/concepts/lip-zmp.md) |
| Stage 2 | Centroidal 与 TO | [Centroidal Dynamics](../wiki/concepts/centroidal-dynamics.md) |
| Stage 3 | 实时 MPC | [Model Predictive Control](../wiki/methods/model-predictive-control.md) |
| Stage 4 | TSID / WBC | [Whole-Body Control](../wiki/concepts/whole-body-control.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [安全控制](depth-safe-control.md) — 把 CLF/CBF 嵌进 WBC/MPC 的约束层
  - [RL 运动控制](depth-rl-locomotion.md) — 与 model-based 主干对照、可组合
  - [力矩电机设计](depth-torque-motor-design.md) — WBC 输出的关节力矩由这条路线的力矩闭环兑现
  - [整机硬件设计](depth-humanoid-hardware-design.md) — 质心高度、摆动惯量与力矩延迟这些模型参数由那里定
  - [AI 竞速赛车](depth-car-racing.md) — NMPC/MPCC 轮廓控制与平衡流形漂移中的实时优化对照
  - [AI 竞速无人机](depth-drone-racing.md) — $SE(3)$ 几何跟踪（DFBC）、NMPC 与 RL 的高推重比空中对照
  - [机器人建模与数字孪生](depth-robot-modeling-digital-twin.md) — 刚体动力学、Pinocchio / URDF / MuJoCo 物理建模与辨识底座
  - [火箭回收控制](depth-rocket-landing.md) — 推力矢量化 6-DoF 在线凸规划 / SCP 与控制障壁安全滤波的同源对照
- 关联知识页：
  - [Optimal Control](../wiki/concepts/optimal-control.md)
  - [LIP / ZMP](../wiki/concepts/lip-zmp.md)
  - [Centroidal Dynamics](../wiki/concepts/centroidal-dynamics.md)
  - [Model Predictive Control](../wiki/methods/model-predictive-control.md)
  - [Whole-Body Control](../wiki/concepts/whole-body-control.md)
  - [零空间控制](../wiki/concepts/null-space-control.md)
  - [WBC vs RL 对比](../wiki/comparisons/wbc-vs-rl.md)

## 参考来源

- [LIP / ZMP](../wiki/concepts/lip-zmp.md)
- [Centroidal Dynamics](../wiki/concepts/centroidal-dynamics.md)
- [Model Predictive Control](../wiki/methods/model-predictive-control.md)
- [TSID 形式化](../wiki/formalizations/tsid-formulation.md)
- Kajita et al., *Biped Walking Pattern Generation by using Preview Control of ZMP* (2003)
- Di Carlo et al., *Convex Model-Predictive Control for Quadruped Locomotion* (2018)
- [Modern Robotics 教材](../wiki/entities/modern-robotics-book.md)

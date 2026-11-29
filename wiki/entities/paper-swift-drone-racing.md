---
type: entity
project_id: swift-drone-racing
doi: "10.1038/s41586-023-06419-4"
venue: "Nature 2023"
institutions: [uzh, intel]
tags: [paper, drone-racing, quadrotor, reinforcement-learning, ppo, sim2real, visual-perception, nature]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-drone-racing.md
  - ./paper-monorace-champion-level-drone-racing.md
  - ./flightmare.md
  - ./betaflight.md
  - ../methods/ppo.md
  - ../concepts/sim2real.md
  - ../concepts/state-estimation.md
  - ../concepts/quadrotor-differential-flatness.md
  - ../../roadmap/depth-drone-racing.md
sources:
  - ../../sources/papers/kaufmann_2023_swift_drone_racing.md
  - ../../sources/papers/hanover_2024_autonomous_drone_racing_survey.md
original:
  - ../../sources/papers/kaufmann_2023_swift_drone_racing.md
summary: "Swift（Nature 2023，UZH-RPG & Intel）：结合机载门框角点检测 + VIO 卡尔曼滤波与基于残差物理+实测感知噪声辨识的 PPO 策略（100 Hz CTBR），在真实竞速赛道对决中以 15/25 胜率首次击败三位人类 FPV 世界冠军。"
---

# Swift（Nature 2023：Deep RL 击败人类世界冠军的自主竞速无人机）

**Swift**（*Champion-level drone racing using deep reinforcement learning*，Nature 2023）由苏黎世大学（UZH-RPG）与 Intel Labs 联合提出，是史上首个仅靠**纯机载单目相机与 IMU 感知—状态估计 + 仿真训练强化学习控制**，在真实物理赛道正面淘汰赛中击败人类 FPV 世界冠军的自主飞行系统。

## 一句话定义

> Swift 用“机载视觉–惯性状态估计（VIO + 门框角点检测卡尔曼融合）＋ 以真实飞行残差动力学及感知失真数据校准高保真仿真训练的 100 Hz PPO CTBR 策略”，跨过了传统最优控制对理想状态与显式轨迹的依赖，正面击败三位人类冠军。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VIO | Visual-Inertial Odometry | 视觉–惯性里程计，融合高频 IMU 与全局快门图像估计高速运动 |
| CTBR | Collective Thrust and Body Rate | 总推力加三轴机体角速度目标（Swift 策略向 Betaflight 下发的 100 Hz 控制指令） |
| PPO | Proximal Policy Optimization | 用于直接优化过门时间进度目标的在策略强化学习算法 |
| SysID | System Identification | 系统辨识，此处专指通过真机飞行日志拟合空气动力残差模型与感知误差分布 |

## 为什么重要

- **物理智能的历史性突破：** 此前 2021 CPC 虽在动捕室内以离线轨迹打破人类单圈记录，但依赖昂贵外部 Vicon 红外定位；Swift 摆脱全部场外追踪依赖，在 75 × 35 m 真实机库赛场实现端到端自主竞技与超车级稳定一致性。
- **指明 Sim2Real 精准路径：** Swift 没有盲目堆砌超大范围盲域随机化（那会导致策略偏保守、跑不快），而是用实测真机数据做“名义模型 + 残差气动辨识 + 实测非参数感知延迟/噪声分布校准”，在保留激进极限性能的同时直接零样本真机上跑。

## 核心原理

```mermaid
flowchart LR
  subgraph Onboard ["真机机载闭环 (无外部动捕)"]
    Cam["全局快门前视相机 + 同步 IMU"] --> Corner["CNN 门框角点检测与可见性估计"]
    Cam --> VIO["机载 VIO 里程计"]
    Corner & VIO --> KF["卡尔曼状态融合 [p, R, v, omega]"]
    KF --> Policy["PPO MLP 策略 (100 Hz CTBR)"]
    Policy --> FC["Betaflight 飞控内环 + 电机"]
  end
  subgraph Offline ["仿真训练与真实残差对齐"]
    Log["真机试飞遥测与感知误差日志"] --> Res["辨识气动阻力残差 + 延迟/漏检噪声模型"]
    Res --> Sim["高保真并发仿真环境"]
    Sim -->|"进度 + 最短时间 + 门中心安全奖励"| Policy
  end
```

### 1. 感知—估计—控制模块划分（非图像端到端）

- **门框感知与状态融合：** 训练独立卷积网络从前视图像识别即将穿越门框的二维像素角点；再借助赛道全局门框已知几何先验，由 Kalman 滤波器融合 VIO 高频增量与角点重投影观测，从而输出紧凑物理状态向量给轻量化策略网络。
- **为什么不直接像素端到端输出 CTBR？** 通过显式几何角点与 VIO 状态解耦，仿真训练无须以百万张高真实度贴图渲染每一帧像素（只需向状态空间注入实测辨识到的检测漂移、丢帧率与 VIO 漂移噪声分布），训练效率与数据质量大幅提升。

### 2. 直接优化“过门进度与最短总耗时”的 RL 目标

- 相比“先离线算好固定多项式再跟踪”的传统两阶段管线，Swift 训练期奖励由每步沿着下一扇门中心的几何进度增量、过门通过奖赏与角速度平滑惩罚组成——这意味着当感知有突发小扰动或前扇门过偏时，策略能在动作空间即时重构下一门切入线，自然演化出紧贴门内缘与紧凑 Split-S 的激进飞行姿态。

## 实验与评测

在瑞士 Dübendorf 机库（75 × 35 m 空间、7 扇双向高难度三维立体门、3 圈连续竞速）与三位人类 FPV 世界冠军（Alex Vanover、Thomas Bitmatta、Marvin Schaepper）同硬件条件正面对决：
- **对抗战绩：** Swift 共赢得 **15 / 25** 场淘汰赛正式胜局；
- **单圈极限与运动包络：** Swift 跑出全场最快单圈 **`17.47 s`**（对比人类飞手现场最快 **`17.99 s`**），极速突破 **`100 km/h`**，敏捷过弯机动法向加速度高达 **`5g`** 以上。
- **典型失利原因分析：** 论文忠实记录多起退赛或败北源于环境阳光眩光造成视觉门框漏检、VIO 突发漂移以及起步前两秒人类极限超低贴地启动的灵活反应。

## 结论

**Swift 证明了“解耦结构化状态估计 + 基于真实残差与感知失真校准的强化学习策略”足以在真机全自主条件下面对面胜过顶尖人类竞速飞手。**

1. **高上限离不开精确残差对齐** — 纯靠巨大域随机化会把极限贴弯包络压慢；用真机日志拟合残差气动和实际视觉误差分布，才能逼出 5g 级最优切线。
2. **RL 端到端优化赛道进度而非跟踪固定轨迹** — 消除独立外环规划重规划滞后，让过门误差自适应转化为后续弯道走线补偿。
3. **感知与状态估计解耦大幅加速训练** — 视觉网络负责输出角点，策略在精确统计噪声模型上每秒采样数万步，兼顾可部署性与样本吞吐。
4. **CTBR 动作空间是 Sim2Real 黄金平衡点** — 交由成熟高带宽飞控内环稳定底层电调波动，策略专注外环最优姿态加速度配比。
5. **仍保留赛道几何先验前提** — 已知门框大致世界坐标用于三角化匹配与滤波，未知无图临时赛道泛化仍是后续工作（如 [MonoRace](./paper-monorace-champion-level-drone-racing.md) 针对低成本硬件与滚动快门的演进方向）。

## 源码运行时序图

**不适用：** Nature 2023 正文 Code Availability 明确说明 Swift 完整策略训练代码与机载竞争软件未开源，因此没有可验证的官方源码调用入口；底层基础仿真框架可参考同团队开源仓 `uzh-rpg/flightmare`（[Flightmare](./flightmare.md)）及开源敏捷控制平台 `uzh-rpg/agilicious`。

## 与其他工作对比

| 系统 | 感知与定位输入 | 控制范式与输出频率 | 对决基准与主要特点 |
|------|---------------|-------------------|--------------------|
| **CPC** (Sci. Rob. 2021) | 外部 Vicon 红外动捕（真值状态） | 离线非凸优化 + 跟踪 NMPC | 证明时间最优轨跑赢飞手（~40 min 离线，动捕受限） |
| **Swift** (Nature 2023) | **全机载**全局快门单目 + VIO + Kalman | **PPO 策略 @ 100 Hz CTBR** | 残差物理+感知误差校准，**15/25 击败人类世界冠军** |
| **[MonoRace](./paper-monorace-champion-level-drone-racing.md)** (Sci. Rob. 2026) | **全机载**滚动快门单目 + IMU（16g 饱和容错） | **轻量化网络 @ 500 Hz 直接电机** | 胜出 2025 A2RL，最高 28.23 m/s，新增 IoU 外参自校准 |

## 工程实践

- **传感器选型基准：** Swift 依托**全局快门（global shutter）相机 + 硬同步高频 IMU** 将高速滚动快门果冻畸变与图像–IMU 时戳偏差压到最小；若受成本限制必须换用消费级滚动快门 CMOS，应参考 [MonoRace](./paper-monorace-champion-level-drone-racing.md) 增加离线掩码重投影外参校准与 16g IMU 饱和模型替补机制。
- **复现路线建议：** 使用 [Flightmare](./flightmare.md) 搭建门框竞速环境 → 按 [RL vs GC](./paper-rl-vs-gc.md) 对齐 CTBR 一阶电机响应与通信延迟（15–30 ms）→ 训练基于相对门坐标进展奖励的 PPO 策略 → 先于动捕室内做残差辨识再迁移至纯 VIO 闭环。

## 局限与风险

- **代码与模型权重未公开：** 研究者需自行在 Flightmare / Isaac Lab 上重建残差对齐与门框角点估计模块。
- **强依赖赛道先验地图：** 滤波收敛需要预先输入门框顺序与大致布局，赛道突发人为挪动超过视野范围或无门框自然环境无法直接使用该套管道。
- **逆光与视觉遮挡风险：** 大角度滚转或正对强光时门框角点 CNN 易失效，高速度下数十毫秒盲飞即可撞毁机体。

## 关联页面

- [自主无人机竞速（任务页）](../tasks/autonomous-drone-racing.md) — ADR 任务全栈地图
- [MonoRace](./paper-monorace-champion-level-drone-racing.md) — 同赛道的纯单目滚动快门 + 500 Hz 直接电机后继冠军方案
- [Flightmare](./flightmare.md) — 同团队高并发解耦物理+Unity 渲染仿真器
- [Betaflight](./betaflight.md) — 竞速机常用的底层高速角速度内环固件
- [PPO](../methods/ppo.md) — 策略核心训练算法
- [Sim2Real](../concepts/sim2real.md) — 残差动力学与感知噪声标定迁移方法
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 高速机载视觉感知链路选型对照

## 参考来源

- [kaufmann_2023_swift_drone_racing.md](../../sources/papers/kaufmann_2023_swift_drone_racing.md) — Kaufmann et al., *Champion-level drone racing using deep reinforcement learning* (Nature 2023, doi:10.1038/s41586-023-06419-4)
- [hanover_2024_autonomous_drone_racing_survey.md](../../sources/papers/hanover_2024_autonomous_drone_racing_survey.md) — Hanover et al., *Autonomous Drone Racing: A Survey* (IEEE T-RO 2024)

## 推荐继续阅读

- [AI 竞速无人机纵深路线（depth-drone-racing）](../../roadmap/depth-drone-racing.md)
- [四旋翼微分平坦概念页](../concepts/quadrotor-differential-flatness.md)
- [DiffDreamer 世界模型 + 可微物理四旋翼控制](./paper-diffdreamer-quadrotor.md)

---
type: task
tags: [car-racing, autonomous-racing, mpc, drifting, reinforcement-learning, f1tenth, sim2real]
status: complete
updated: 2026-11-30
related:
  - ../concepts/vehicle-tire-dynamics-friction-circle.md
  - ../concepts/autonomous-drifting-control.md
  - ../comparisons/grip-racing-vs-drifting-control.md
  - ../entities/paper-gt-sophy.md
  - ../entities/f1tenth-gym.md
  - ../entities/barc.md
  - ../entities/drift-drl.md
  - ../entities/xcar-rlgpu.md
  - ../methods/mppi.md
  - ../methods/time-optimal-path-parameterization.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/papers/betz_2022_autonomous_racing_survey.md
  - ../../sources/papers/liniger_2015_mpcc_autonomous_racing.md
  - ../../sources/papers/wurman_2022_gt_sophy.md
  - ../../sources/papers/cai_2020_drift_drl.md
original:
  - ../../sources/papers/betz_2022_autonomous_racing_survey.md
  - ../../sources/papers/liniger_2015_mpcc_autonomous_racing.md
  - ../../sources/papers/wurman_2022_gt_sophy.md
  - ../../sources/papers/cai_2020_drift_drl.md
summary: "自主赛车竞速（Autonomous Car Racing）：在轮胎非线性摩擦圆与强不确定路面约束下，覆盖高附着无滑移「抓地竞速（不漂移）」与大侧偏角饱和「极限漂移控制」两大动力学状态空间的最短时间闭环行车与多车对抗博弈任务。"
---

# 自主赛车竞速（Autonomous Car Racing）

**自主赛车竞速（Autonomous Car Racing）** 研究如何驾驶四轮地面车辆（从 1:43 / 1:10 缩比车到 290 km/h 级 IAC 全尺寸方程式赛车）在轮胎附着饱和边缘跑出最短单圈并安全完成多车贴身博弈超车，完整涵盖**不漂移抓地竞速**与**大侧偏角漂移控制**两大操控范式。学习路线见 [AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md)。

## 一句话定义

> 自主赛车竞速是在非线性轮胎摩擦圆与动态载荷转移约束下，协同控制转向、驱动与制动以极小化赛道完赛时间（同时在多车对抗下遵守安全超车边界）的地面极端敏捷控制任务，包含小滑移**抓地（Grip）**与大侧滑**漂移（Drift）**两类动力学稳定工作域。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MPCC | Model Predictive Contouring Control | 轮廓预测控制；在预测时域同时优化轨迹进度与路径贴合 |
| LMPC | Learning Model Predictive Control | 基于历史安全集与价值函数迭代压缩圈速的学习预测控制 |
| TOPP-RA | Time-Optimal Path Parameterization by Reachability Analysis | 沿固定几何路径高效求取动力学可行最高速曲线的方法 |
| MPPI | Model Predictive Path Integral | 无导数 GPU 并行采样式预测控制，天然适配越野与漂移非光滑代价 |
| F1TENTH | 1:10 Scale Autonomous Racing Platform | UPenn 发起的开源 1/10 自主竞速硬件与仿真生态标准 |
| IAC | Indy Autonomous Challenge | 时速可达 ~290 km/h 的全尺寸多机自主方程式实车大赛 |

## 为什么重要

- **“不漂移”与“漂移”的双域统一试验场：** 抓地竞速把常规道路车辆控制推向凸/非线性最优规划（MPCC / LMPC）极端；而雨雪、砂石、极急发卡弯或避障失稳边界又把控制推向必须主动维持不稳定过度转向平衡点的漂移域（[自主漂移控制](../concepts/autonomous-drifting-control.md)）——两者统一揭示了一般移动机器人在摩擦饱和极限下的全部控制原理。
- **跨尺度可复现阶梯完备：** 既有低成本室内 [F1TENTH Gym](../entities/f1tenth-gym.md) / [BARC](../entities/barc.md)（Sim2Real 圈速误差可压至 0.61%），又有高逼真物理模拟器下的超人类多车对抗里程碑 [GT Sophy](../entities/paper-gt-sophy.md) 与全尺寸实车 [AutoRally](../../sources/papers/williams_2018_mppi_autorally.md) / Stanford MARTY。

## 核心原理

```mermaid
flowchart LR
  Sensor["2D/3D LiDAR · 相机 · RTK-GPS · IMU"] --> Loc["高速定位与锥桶/赛道建图"]
  Loc --> Planner["全局赛车线 (最小曲率/时间最优) 或端到端观测"]
  Planner --> Regime{"轮胎工况与目标判别"}
  Regime -->|"正常高附着路面 (不漂移抓地)"| Grip["MPCC / LMPC / NMPC / TOPP-RA<br/>小侧偏角稳定性与极限刹车切弯"]
  Regime -->|"松散泥沙 / 极急弯 / 甩尾对抗 (漂移)"| Drift["平衡点解耦 / 平衡映射 NMPC / MPPI / SAC<br/>大反打转向 + 后轮摩擦圆推力控制"]
  Grip & Drift --> Sim["F1TENTH / BARC / CARLA / 实车电调舵机"]
```

### 1. 五级硬件测试体系（Betz 等 2022 Survey）

| 平台尺度 | 代表系统 | 典型车速 | 主要研究重心 |
|---------|---------|---------|-------------|
| **1:43** | ETH ORCA | ~3–5 m/s | 高频 QP/MPCC、博弈论双车走廊超车 |
| **1:10** | [F1TENTH](../entities/f1tenth-gym.md)、[BARC](../entities/barc.md) | 8–15 m/s | LiDAR SLAM、LMPC 圈速自进化、RL Sim2Real |
| **1:5** | Georgia Tech AutoRally | ~20–27 m/s | 越野泥沙大侧滑漂移、GPU [MPPI](../methods/mppi.md) |
| **0.6–1:1** | Formula Student Driverless (FSD) | ~100–120 km/h | 锥桶视觉+LiDAR 融合与最小曲率快速发车 |
| **1:1** | Roborace / IAC / BMW M3 / Stanford MARTY | **250–290 km/h** | 下压力气动效应、EPS 力矩上限与全尺度漂移稳定 |

### 2. 三大规划与控制主线

1. **抓地最优控制（不漂移主线）：** 先在赛道中心线–内外路肩间求出 **最小时间全局赛车线**（Betz 等展示相对最短路径圈速从 36.98 s 降到 32.69 s），再在低层采用 **MPCC** 在线推进进度或 **LMPC** 利用多圈样本安全集持续压榨每米路面附着力（详见 [抓地竞速 vs 漂移控制](../comparisons/grip-racing-vs-drifting-control.md)）。
2. **极限漂移控制：** 当侧偏角进入 \(|\beta| \approx 20^\circ\text{–}45^\circ\) 不稳定鞍点区，控制器必须打破前轮单纯“指哪打哪”直觉，转为通过合成横摆率或平衡流形显式稳定大滑移（详见 [自主漂移控制](../concepts/autonomous-drifting-control.md)）。
3. **强化学习与多车博弈：** 在超多智能体近距离贴身缠斗、尾流（drafting）利用与非完整几何奖励塑形下，[GT Sophy](../entities/paper-gt-sophy.md) 等分布式 QR-SAC 与 [drift_drl](../entities/drift-drl.md) SAC 展现出无需手工拆分状态机的无缝切线与过弯表现。

## 工程实践

- **按目标划分训练/仿真基础设施：**
  - 验证 MPC/LMPC/2D LiDAR 抓地与 Sim2Real → 首选 [F1TENTH Gym](../entities/f1tenth-gym.md) 或 [BARC](../entities/barc.md)（可先用 CMA-ES `TunerCar` 辨识角刚度与摩擦系数）；
  - 训练四轮独立驱动（IWD）或大规模 GPU 并行漂移策略 → 首选 [xcar-rlgpu](../entities/xcar-rlgpu.md)；
  - 需要三维光影与复杂城市/赛道路肩视觉交互 → 首选 [CARLA](../entities/carla.md) + [drift_drl](../entities/drift-drl.md)。
- **别忽视量产转向电机带宽与扭矩上限：** BMW M3 实车 NMPC 漂移研究指出，普通 ADAS 电动助力转向（EPS）约 ~30 Nm 上限在高速大侧滑时可能无法克服前轮自回正力矩——真机设计前必须核算转向电机扭矩速度包络。
- **单圈极限必须配算力与感知延迟补偿：** 高速（>20 m/s）下即便 20 ms 控制时延也会转化为米级刹车点偏移，必须在预测模型或状态增广中显式建模延迟。

## 局限与风险

- **在线摩擦估计极难：** 同一条赛道的干净柏油、橡胶轮胎灰、洒水湿滑区与路肩摩擦系数可差一倍以上，固定 Pacejka 参数极易导致弯中突然推头（understeer）或甩尾冲出（spin-out）。
- **多车对抗下的安全形式化困难：** 传统静态参考线或静态安全集（如标准 LMPC）在对抗车突然变线阻挡时失去可行性保证，必须叠加博弈预测走廊或 [CBF](../concepts/control-barrier-function.md) 安全滤波。
- **全尺寸实车测试门槛高：** 高速试验风险远高于 1:10 实验室平台，强烈依赖硬件安全看门狗与分阶段限速验证。

## 关联页面

- [AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) — 覆盖不漂移抓地到极限漂移的 Stage 0–6 完整学习路线
- [车辆轮胎动力学与摩擦圆](../concepts/vehicle-tire-dynamics-friction-circle.md) — 理解抓地与漂移共同源头的物理底层
- [自主漂移控制](../concepts/autonomous-drifting-control.md) — 大侧偏角鞍点稳定与四大漂移控制范式
- [抓地竞速 vs 漂移控制](../comparisons/grip-racing-vs-drifting-control.md) — “何时不该漂移、何时必须漂移”的定量与工程选型对照
- [时间最优路径参数化](../methods/time-optimal-path-parameterization.md) — TOPP-RA 全局速度剖面生成底座
- [MPPI](../methods/mppi.md) — GPU 采样式预测控制在高速滑移越野赛车的核心应用
- [GT Sophy](../entities/paper-gt-sophy.md) — 超越世界冠军的多车强化学习竞速标杆

## 参考来源

- [betz_2022_autonomous_racing_survey.md](../../sources/papers/betz_2022_autonomous_racing_survey.md) — Betz et al., *Autonomous Vehicles on the Edge: A Survey on Autonomous Vehicle Racing* (IEEE OJ-ITS 2022)
- [liniger_2015_mpcc_autonomous_racing.md](../../sources/papers/liniger_2015_mpcc_autonomous_racing.md) — Liniger et al., *Optimization-Based Autonomous Racing of 1:43 Scale RC Cars* (OCAM 2015)
- [wurman_2022_gt_sophy.md](../../sources/papers/wurman_2022_gt_sophy.md) — Wurman et al., *Outracing champion Gran Turismo drivers with deep reinforcement learning* (Nature 2022)
- [cai_2020_drift_drl.md](../../sources/papers/cai_2020_drift_drl.md) — Cai et al., *High-Speed Autonomous Drifting with Deep Reinforcement Learning* (ICRA 2020)

## 推荐继续阅读

- [F1TENTH Gym 实体页](../entities/f1tenth-gym.md) · [BARC 实体页](../entities/barc.md)
- [赛车与漂移 RL 开源景观总览](../overview/racing-drift-rl-open-source-landscape.md)
- [自主无人机竞速（对照空中极限）](./autonomous-drone-racing.md)

---
type: concept
tags: [drifting, autonomous-drifting, vehicle-control, mpc, mppi, reinforcement-learning, car-racing]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-car-racing.md
  - ./vehicle-tire-dynamics-friction-circle.md
  - ../comparisons/grip-racing-vs-drifting-control.md
  - ../methods/mppi.md
  - ../entities/drift-drl.md
  - ../entities/xcar-rlgpu.md
  - ../entities/barc.md
  - ../methods/nonlinear-model-predictive-control.md
  - ../methods/sac.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/papers/goh_2018_marty_automated_drifting.md
  - ../../sources/papers/meijer_2024_nmpc_automated_drifting.md
  - ../../sources/papers/williams_2018_mppi_autorally.md
  - ../../sources/papers/cai_2020_drift_drl.md
original:
  - ../../sources/papers/goh_2018_marty_automated_drifting.md
  - ../../sources/papers/meijer_2024_nmpc_automated_drifting.md
  - ../../sources/papers/williams_2018_mppi_autorally.md
  - ../../sources/papers/cai_2020_drift_drl.md
summary: "自主漂移控制是在轮胎后峰饱和区稳定开环不稳定的大侧偏角（约 20°–45°）反打转向平衡流形，同时精确沿着弯曲赛道走廊追踪路径并驱动后轮摩擦圆推力的非线性极限控制技术。"
---

# 自主漂移控制（Autonomous Drifting Control）

**自主漂移控制（Autonomous Drifting Control）** 研究如何主动把车辆导入并稳定在“车身保持 \(20^\circ\text{–}45^\circ\) 大侧偏角 \(\beta\)、前轮反向转向（countersteering）、后轮高滑移率持续产生纵向—侧向矢量推力”的不稳定动力学平衡分支，在急发卡弯、松散越野砂石或失稳极速救车场景下实现安全沿着预设轨迹的高机动控制。

## 一句话定义

> 自主漂移控制是通过协同前轮大角度反打转向与后轮饱和摩擦圆推力控制，精确跟踪弯道路径并闭环镇定（stabilize）本来开环随时会甩尾打转的过弯大侧滑鞍点平衡态的极端控制方法。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Countersteer | Countersteering | 车头指向弯心内侧、前轮转角却向弯外反打以平衡绕质心过大的横摆矩 |
| \(\beta\) | Sideslip Angle | 速度矢量相对车身纵轴夹角；漂移常态典型值达 \(-20^\circ\) 至 \(-45^\circ\) |
| EPS | Electric Power Steering | 量产乘用车电动助力转向电机，高速漂移反打时的实际扭矩物理瓶颈 |
| IT-MPC / MPPI | Information-Theoretic MPC | 基于 GPU 采样的无导数随机最优控制（AutoRally 泥地漂移基座） |
| SAC-APP | SAC with Autonomous Drift Emergence | `drift_drl` 中不给专家滑移参考而在急弯自发涌现漂移的 RL 变体 |

## 为什么重要

- **突破常规小滑移域控制奇异性：** 常规汽车轨迹跟踪器假设小侧偏角且侧向力随转角正向单调增长，一旦后轮突发打滑进入负斜率饱和区就会反向输出转向指令直接导致失控打转（spin-out）。
- **实际安全与特殊赛场硬刚需：** 在低摩擦冰雪、松散拉力赛泥土（AutoRally 超过 1700 圈高速沙土）、超急直角变线紧急避障、以及漂移竞速赛事本身中，可控漂移能够压缩极小弯道回转角或挽救已突破抓地极限的车身姿态。

## 核心原理

```mermaid
flowchart LR
  State["状态 [v_x, v_y, r, beta, path_err]"] --> Path["速度矢量旋转角率规划<br/>phi_dot = beta_dot + r"]
  State --> Yaw["滑移稳定内环 / NMPC / 采样式策略"]
  Path --> Steer["反算前轮力 -> 大反打转角 delta<br/>(注意 EPS 回正力矩极限)"]
  Yaw --> Rear["后轮摩擦圆推力角控制 gamma<br/>或直接后轮轮速/扭矩配比"]
  Steer & Rear --> Vehicle["高度非线性饱和车辆动力学<br/>(|beta| ~ 20-45 deg, 稳定不打转)"]
```

经过十年工程演进，学术界与工业界形成了**四条清晰技术路线**：

| 控制范式 | 核心机理 | 代表工作 | 核心实测性能与边界 |
|---------|---------|---------|---------------------|
| **1. 物理严格解耦控制** | 将**路径追踪**映射到速度矢量角速度 \(\dot{\phi} = \dot{\beta} + r\) 分配给前轮转角；用**合成横摆率 \(r_{\text{syn}}\)** 与后轮摩擦圆推力角 \(\gamma = \arctan(F_{yr}/F_{xr})\) 稳定 \(\beta\) | Stanford DDL **MARTY**（Goh 等, AVEC 2018） | 全尺寸电动 DeLorean 实车连续 S 弯：侧偏角达 **`-40°`**、横向误差 **RMS = `0.18 m`**、\(\beta\) **RMS = `2.4°`**；假设强结构单车 Fiala 精确参数 |
| **2. 平衡点索引 NMPC** | 离线用含完整 MF 5.2 模型求出平衡流形 \(\mathbf{x}_{\text{eq}}\)，在线用动态曲率修正索引并由 ACADO 50 Hz 求解 SQP | **BMW + TU Delft**（Meijer 等, 2024） | 标准量产 **BMW M3 Competition** 干/湿试验场 **`30°`** 稳定漂移；发现量产 ADAS **EPS ~30 Nm 上限** 无法克服高回正力矩 |
| **3. 采样式随机预测控制** | GPU 并行展开上千条前向 NN/基函数轨道，加指数权重更新并用 Savitzky-Golay 滤波平滑控制量 | Georgia Tech **AutoRally**（Williams 等, T-RO 2018） | 1:5 越野泥沙车 **40 Hz** 实跑 **>1700 圈 / >100 km**；显式侧倾边界 \(|\zeta| \le 42^\circ\) 与滑动入弯 |
| **4. 深度强化学习 DRL** | 采用相对误差 + 多步前瞻几何表达（42 维）+ 非对称低通滤波平抑油门/舵角震荡；或 GPU 4-IWD 并行仿真训练 | **[drift_drl](../entities/drift-drl.md)**（Cai 等, ICRA 2020）、**[xcar-rlgpu](../entities/xcar-rlgpu.md)** | CARLA 中实现未见车型/摩擦系数零样本泛化至 **`128.07 km/h` / `45.03°`**；SAC-APP 无专家标签可自发漂移 |

## 工程实践

- **把“转向速度与执行器扭矩上限”写进硬约束：** BMW M3 实车研究表明，漂移从左甩切向右侧甩尾（transition drift）时，前轮必须在 0.3–0.5 s 内大幅反向旋转并抵抗极强轮胎自回正力矩（\(>30\text{ Nm}\)）；设计实车/硬件选型时必须先测算转向电机速度与峰矩，并在 MPC/RL 里给 \(\dot{\delta}\) 加硬约束与动作一阶低通。
- **使用相对误差+前瞻状态而非全局地图坐标：** 按 `drift_drl` 经验证实，用横向偏差 `cte`、向量场导向角偏差 VFG `hea`、本体滑移状态和前方曲率点作为策略输入，并把 \(\mathbf{K}_1 = \operatorname{diag}(0.1, 0.3)\) 加到动作滤波里，策略就能在未见地图与未知摩擦上保持平稳反打。
- **训练漂移策略时避免在无漂移区乱甩尾：** 若使用 RL 训练通用过弯策略，推荐在低摩擦急弯区给予进度效率优势或在奖励里混合参考平衡点正则，必要时由混合架构判别“是否已过或接近稳态侧滑极限”（见 [抓地竞速 vs 漂移控制](../comparisons/grip-racing-vs-drifting-control.md)）。

## 局限与风险

- **平衡流形与路面强相关：** 基于离线查表的控制器若面对积水—干柏油交替路面，事先算好的稳态 \(\beta_{\text{eq}}\) 会瞬间失去平衡；需搭配在线路面摩擦估计或高频随机采样控制（MPPI）做即时兜底。
- **轮胎磨损极快且产生热衰减：** 真实车辆连续漂移时后轮橡胶温度急升导致摩擦系数分钟级剧变，实车必须考虑闭环对 \(\mu\) 下跌的容忍度。
- **高风险翻车与结构过载：** 越野高重心车辆在大侧向力突然重新抓地（snap oversteer / high-side）瞬间最容易翻车，必须引入像 AutoRally 那样的姿态稳定角惩罚/护栏。

## 关联页面

- [抓地竞速 vs 漂移控制（对比页）](../comparisons/grip-racing-vs-drifting-control.md) — 系统界定漂移与不漂移在圈速、可控性、架构与路面适应上的清晰分界
- [车辆轮胎动力学与摩擦圆](./vehicle-tire-dynamics-friction-circle.md) — 解释为什么高后轮滑移能解锁大侧滑平衡分支
- [自主赛车竞速（任务页）](../tasks/autonomous-car-racing.md) — 漂移控制在整个地面竞速栈中的位置
- [MPPI](../methods/mppi.md) — 采样式非线性控制的经典实现细节
- [drift_drl](../entities/drift-drl.md) · [xcar-rlgpu](../entities/xcar-rlgpu.md) · [BARC](../entities/barc.md) — 可立即动手实验的三大开源漂移与极端车辆平台

## 参考来源

- [goh_2018_marty_automated_drifting.md](../../sources/papers/goh_2018_marty_automated_drifting.md) — Goh et al., *A Controller for Automated Drifting Along Complex Trajectories* (AVEC 2018)
- [meijer_2024_nmpc_automated_drifting.md](../../sources/papers/meijer_2024_nmpc_automated_drifting.md) — Meijer et al., *Nonlinear Model Predictive Control for Automated Drifting* (arXiv:2405.10859)
- [williams_2018_mppi_autorally.md](../../sources/papers/williams_2018_mppi_autorally.md) — Williams et al., *Information-Theoretic MPC / AutoRally* (IEEE T-RO 2018)
- [cai_2020_drift_drl.md](../../sources/papers/cai_2020_drift_drl.md) — Cai et al., *High-Speed Autonomous Drifting with Deep RL* (ICRA 2020)

## 推荐继续阅读

- [AI 竞速赛车纵深路线（depth-car-racing）Stage 4](../../roadmap/depth-car-racing.md)
- [赛车漂移强化学习开源景观总览](../overview/racing-drift-rl-open-source-landscape.md)
- [非线性 MPC](../methods/nonlinear-model-predictive-control.md) · [SAC](../methods/sac.md)

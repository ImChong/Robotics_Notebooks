# Autonomous Drone Racing: A Survey（arXiv:2301.01755 / IEEE T-RO 2024）

> 论文来源归档（ingest）

- **标题：** Autonomous Drone Racing: A Survey
- **缩写：** ADR Survey
- **类型：** survey / autonomous-drone-racing / trajectory-optimization / reinforcement-learning / state-estimation
- **作者：** Drew Hanover、Antonio Loquercio、Leonard Bauersfeld、Angel Romero、Robert Penicka、Yunlong Song、Giovanni Cioffi、Elia Kaufmann、Davide Scaramuzza
- **机构：** 苏黎世大学 Robotics and Perception Group（UZH-RPG）、捷克理工大学（CTU Prague）、加州大学伯克利分校（UC Berkeley）
- **期刊：** *IEEE Transactions on Robotics (T-RO)*，2024（arXiv:2301.01755v4）
- **arXiv：** <https://arxiv.org/abs/2301.01755>
- **PDF：** <https://arxiv.org/pdf/2301.01755v4>
- **代码：** **不适用（综述论文）**；文中涉及的 UZH-RPG 代表性组件已部分开源（见 `uzh-rpg/flightmare`、`uzh-rpg/agilicious`、`uzh-rpg/rpg_time_optimal`）。
- **核对范围：** 全文通读（§I–§V，含竞赛编年史、模型与物理动力学、经典方法、学习方法与开放挑战）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 全面梳理自主无人机竞速（ADR）的竞赛里程碑、高推重比物理建模（含 BEM / NeuroBEM 与 OTC 高倍率锂电电压跌落）、经典规划–控制栈与深度强化学习端到端竞速范式。

---

## 核心摘录（来自论文全文）

### 1. 竞赛里程碑与代表成绩

| 年份 | 赛事 / 活动 | 代表成果与技术分水岭 |
|------|-------------|----------------------|
| 2016 | **IROS 首届自主无人机竞速赛** | 开启学术界门框竞速赛道标准；早期依赖光学流 / 低速视觉导航与保守航点轨迹 |
| 2017–2019 | **IROS ADR 系列赛（2017/2018/2019）** | 速度从 ~2 m/s 提升至接近 10 m/s；视觉门框检测与机载 VIO 快速迭代 |
| 2019 | **AlphaPilot（Lockheed Martin & DRL）** | 大规模真机室内赛道；TU Delft 11 s、UZH-RPG 15 s 完成指定赛道；人类顶尖飞手 Kocher 仅约 6 s，暴露巨大性能差距 |
| 2019 | **NeurIPS Game of Drones** | 聚焦仿真中视觉感知–规划–对抗竞速基准（基于 AirSim） |
| 2022 | **Swiss Drone Days（UZH-RPG / Foehn 等）** | 超高速受控场地实飞突破 **100 km/h**，推进高阶空气动力模型与最小时间控制 |
| 2023–2025 | **Nature Swift → A2RL 2025（MonoRace）** | 强化学习策略首次在真实人类 FPV 世界冠军对决中胜出（Swift，Nature 2023）；A2RL 2025 验证纯机载单目高速飞行达 ~100 km/h |

### 2. 四旋翼高敏捷动力学与执行器边界（§II）

- **全状态空间：** 常规 17 维状态 \(\mathbf{x} = [\mathbf{p}, \mathbf{q}, \mathbf{v}, \boldsymbol{\omega}, \boldsymbol{\Omega}] \in \mathbb{R}^{17}\)，其中 \(\boldsymbol{\Omega} \in \mathbb{R}^4\) 为四旋翼实际电机转速（一阶电机响应滞后不可忽略）。
- **单旋翼推力约束：** 物理可飞空间受单桨上下界 \(T_i \in [T_{\min}, T_{\max}]\) 限制；推力与转速呈二次非线性并叠加总推重比（TWR ≈ 3–5）包络。
- **空气动力学：** 线速度超过 10 m/s 后，简单线性阻力失效，必须计入旋翼诱导入流、桨叶挥舞与机身压差阻力的叶素动量理论（**BEM**）或神经网络残差模型（**NeuroBEM**）。
- **电池放电特性：** 高倍率（OTC 50–100C / 120C）竞速 LiPo 电池在大电流下发生显著内部电压跌落（voltage sag），使相同油门指令在赛程后半段产生明显推力衰减。

### 3. 经典范式 vs 学习范式与五大开放挑战（§III–§V）

- **经典模块化栈：** 视觉/VIO 状态估计 → 路径与最小时间/最小 snap 轨迹规划（Polynominal / B-Spline / CPC） → 跟踪控制（DFBC 几何控制 / NMPC）。优势是可解释与约束显式，难点在于感知–规划–控制级联延迟与模型失配。
- **学习范式：** 从模仿学习（DAgger）与微调飞行演化到高并行仿真 + 域随机化 + 残差系统辨识 + PPO 端到端或半端到端 CTBR 策略；Swift 实现真机冠军对决首胜。
- **五大开放挑战：** (1) 运动模糊与极端光照下的鲁棒低延迟视觉感知；(2) 高速动态空气动力与电池时变退化建模；(3) 多机同时同场竞速中的动态避碰与博弈；(4) 未知赛道即时适应与零外部定位依赖；(5) Sim2Real 闭环安全性与硬件在环可验证性。

## 对 wiki 的映射

- 纵深路线：[AI 竞速无人机纵深路线（depth-drone-racing）](../../roadmap/depth-drone-racing.md)
- 任务页：[自主无人机竞速（Autonomous Drone Racing）](../../wiki/tasks/autonomous-drone-racing.md)
- 概念页：[四旋翼微分平坦（Quadrotor Differential Flatness）](../../wiki/concepts/quadrotor-differential-flatness.md)
- 实体页：[Swift（Nature 2023）](../../wiki/entities/paper-swift-drone-racing.md)、[MonoRace](../../wiki/entities/paper-monorace-champion-level-drone-racing.md)

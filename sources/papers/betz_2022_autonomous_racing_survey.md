# Autonomous Vehicles on the Edge: A Survey on Autonomous Vehicle Racing（arXiv:2202.07008 / IEEE OJ-ITS 2022）

> 论文来源归档（ingest）

- **标题：** Autonomous Vehicles on the Edge: A Survey on Autonomous Vehicle Racing
- **缩写：** Autonomous Racing Survey
- **类型：** survey / autonomous-car-racing / mpc / drifting / raceline / f1tenth / autorally
- **作者：** Johannes Betz、Hongrui Zheng、Alexander Liniger、Ugo Rosolia、Phillip Karle、Madhur Behl、Venkat Krovi、Rahul Mangharam
- **机构：** UPenn、ETH Zurich、Caltech、TUM、University of Virginia、Clemson University
- **期刊：** *IEEE Open Journal of Intelligent Transportation Systems (OJ-ITS)*，2022（arXiv:2202.07008v1，引用 233 篇文献）
- **arXiv：** <https://arxiv.org/abs/2202.07008>
- **PDF：** <https://arxiv.org/pdf/2202.07008v1>
- **代码：** **不适用（综述论文）**；文中系统整理了 ORCA 1:43、F1TENTH 1:10、AutoRally 1:5、Formula Student Driverless（FSD）、Roborace 与 Indy Autonomous Challenge（IAC）硬件与开源栈入口。
- **核对范围：** 全文通读（§I–§VII：平台体系、感知与高速定位、全局赛车线与局部/博弈规划、抓地/学习/漂移控制、端到端学习与 9 大开放挑战）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 自主赛车领域最具权威性的全栈综述，统一梳理从 1:43 到 290 km/h IAC 实车的软件栈，量化比较最短路径 / 最小曲率 / 时间最优赛车线、经典抓地控制（MPCC / LMPC）与极限漂移控制（MARTY / MPPI / DRL）以及多车博弈竞速挑战。

---

## 核心摘录（来自论文全文）

### 1. 五级硬件测试平台谱系（§II）

| 层级 / 平台 | 比例 | 典型极速 | 核心用途与技术栈 |
|-------------|------|----------|------------------|
| **ORCA（ETH Zurich）** | 1:43 | ~3–5 m/s | 室内容易部署，MPCC / 博弈控制验证 |
| **F1TENTH / BARC** | 1:10 | 8–15 m/s | 大学教学、赛道 LiDAR SLAM、LMPC、RL 基准（VESC + NVIDIA Jetson） |
| **AutoRally（Georgia Tech）** | 1:5 | ~20–27 m/s | 越野松散路面、GPU MPPI 高速滑移/漂移 |
| **Formula Student Driverless (FSD)** | ~0.6–0.8 | ~100–120 km/h | 多学科工程赛道，锥桶视觉+LiDAR SLAM + 最小曲率/时间最优规划 |
| **Roborace Devbot 2.0 / IAC Indy Light** | 1:1 | **~250 km/h / ~290 km/h** | 全尺寸高速空气动力下压力、多机雷达+LiDAR 融合与超高速超车博弈 |

### 2. 三类全局赛车线（Raceline）圈速对比与物理意义（§IV-A）

论文在同一 F1/赛道模型上定量对比三种经典全局参考线生成策略的圈速表现：
1. **最短路径（Shortest Path）：** **36.98 s** — 贴死内弯几何 apex，急弯曲率过大迫使车速暴跌；
2. **最小曲率（Minimum Curvature）：** **33.72 s** — 平滑外内外走线最大化过弯半径，显著提升弯心通速度；
3. **时间最优赛车线（Minimum-Time Optimization）：** **32.69 s** — 联立车辆加减速—侧向摩擦圆耦合与横摆动力学优化加减速与弯中姿态切换，**是抓地竞速的黄金基准（相对最短路径快 >11%）**。

### 3. 控制谱系：从常规抓地跟踪到极限漂移与端到端学习（§V–§VI）

- **抓地竞速（不漂移）：** Pure Pursuit / Stanley（低速基线）→ LQR / Tube-MPC（应对不确定性）→ **MPCC**（在线同时优化轨迹与进度）→ **ILC / LMPC**（从历史圈数据递归缩窄安全集实现单圈越跑越快）。
- **极限滑移与漂移（Drifting）：** 轮胎进入饱和与负斜率后峰区，需将**后轮驱动推力与大反打转向**协调稳定于不稳定鞍点平衡附近（Stanford MARTY 解耦控制、Georgia Tech AutoRally 采样式 MPPI、DRL 漂移策略）。
- **9 大开放挑战（§VII）：** 极速运动模糊与高动态传感器延迟补偿、多车紧贴高速超车与可验证安全保证、未知湿滑/可变路面在线摩擦辨识、从 1:10 到 1:1 的尺度动力学迁移及端到端安全可解释性。

## 对 wiki 的映射

- 纵深路线：[AI 竞速赛车纵深路线（depth-car-racing）](../../roadmap/depth-car-racing.md)
- 任务页：[自主赛车竞速（Autonomous Car Racing）](../../wiki/tasks/autonomous-car-racing.md)
- 概念页：[车辆轮胎动力学与摩擦圆](../../wiki/concepts/vehicle-tire-dynamics-friction-circle.md)、[自主漂移控制](../../wiki/concepts/autonomous-drifting-control.md)
- 对比页：[抓地竞速 vs 漂移控制](../../wiki/comparisons/grip-racing-vs-drifting-control.md)

# AI 竞速赛车（Autonomous Car Racing）

**首屏导读**：

- **为谁**：想系统掌握自主地面竞速全栈技术的研究者与控制/RL 工程师——不仅覆盖铺装路面的**不漂移抓地极限竞速（MPCC / LMPC / TOPP-RA）**，也深度覆盖大侧偏角**极限漂移控制（MARTY 解耦 / 平衡映射 NMPC / MPPI / DRL）**及其统一切换、超人级 RL 多车博弈（GT Sophy）与实车 Sim2Real 闭环。
- **路径**　Stage 0–3 完成车辆建模、定位、赛车线规划和单车抓地控制，直接进入 Stage 6 系统辨识与安全验证。Stage 4 漂移和 Stage 5 强化学习与多车对抗可独立选修。
- **纵深路线**：衔接[运动控制主路线](motion-control.md)的 L1–L5（动力学建模、状态估计、MPC 与强化学习），并与[安全控制](depth-safe-control.md)、[传统模型控制](depth-classical-control.md)、[导航](depth-navigation.md)和[AI 竞速无人机](depth-drone-racing.md)呼应；起点里程碑为 **2004 年 DARPA 无人车沙漠竞速挑战赛（Grand Challenge）**。

## 按目标选读

<a id="study-guide"></a>

- **起步**　掌握离散反馈后，读[轮胎摩擦圆](../wiki/concepts/vehicle-tire-dynamics-friction-circle.md)。在同一弯道改变制动量，检查轮胎还剩多少侧向力余量。
- **任务选读**　带单车基线直接做[留出圈辨识与保护](#lab-d19)。在 T3 仿真中分别注入转向延迟和指令中断，记录越界和接管失败。漂移与多车博弈按需选读。
- **研究复现**　用 [F1TENTH Gym](../wiki/entities/f1tenth-gym.md) 比较纯追踪与考虑约束的预测控制。固定赛道、轮胎、初态和每拍计算预算，缩短圈速是否牺牲完赛率？圈速只在共同完赛的回合比较。
- **带回主线**　向 [M08](motion-control.md#module-m08) 提交留出误差、最小边界余量和一次接管回放，台架与实车另报。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>轮胎动力学与摩擦圆<br/><em>Pacejka / Fiala / 平衡分叉</em>"]
  S1["<b>Stage 1</b><br/>高速定位与赛道感知<br/><em>RTK-IMU / LiDAR SLAM / 延迟</em>"]
  S2["<b>Stage 2</b><br/>全局赛车线与速度剖面<br/><em>最小曲率 / TOPP-RA</em>"]
  S3["<b>Stage 3</b><br/>抓地竞速 (不漂移)<br/><em>MPCC / LMPC / NMPC</em>"]
  S4["<b>Stage 4</b><br/>漂移控制与双域切换<br/><em>MARTY / NMPC-eq / MPPI / SAC</em>"]
  S5["<b>Stage 5</b><br/>RL 与超人多车博弈<br/><em>QR-SAC / GT Sophy / 对抗超车</em>"]
  S6["<b>Stage 6</b><br/>仿真、实车、安全与落地<br/><em>F1TENTH / BARC / CBF / Sim2Real</em>"]

  S0 --> S1 --> S2 --> S3
  S3 -->|单车基线| S6
  S3 -->|选修漂移与切换| S4 --> S6
  S3 -->|选修 RL 与多车| S5 --> S6
  S6 -.->|实测轮胎与摩擦系数校准| S0

  classDef stage fill:#142a3a,stroke:#d97706,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5,S6 stage
```

## 这条路径怎么用

- **单车起步**　熟悉反馈控制与离散时间模型后，用 CPU 跑通一条闭合赛道。已有控制器、状态估计和参考轨迹时，带一圈可复跑日志直达 [Stage 6 单车实验](#lab-d19)。只做单车无需训练策略。
- **按问题选修**　研究大侧偏角与抓地切换走 Stage 4，研究博弈走 Stage 5。每次换控制器都回 Stage 6 重测，分别记录单车越界和多车碰撞。

**与相邻路线的分工：**
- **vs [导航（Navigation）](depth-navigation.md)：** 通用移动机器人导航注重在未知静态/行人环境中走通可行路径；本路线假设赛道边界可见或预先测绘，把控制推向轮胎 Kamm 摩擦圆 Saturation、高速横向载荷转移与 100–290 km/h 博弈超车。
- **vs [传统模型控制（Classical Control）](depth-classical-control.md)：** 该路线讲解通用 WBC/MPC 数学；本路线将优化求解器精确落到**弧长进展追踪（MPCC）、多圈样本安全集迭代（LMPC）、自由能采样（MPPI）与平衡流形 NMPC**。

---

## Stage 0 车辆运动学、轮胎非线性与摩擦圆极限

**普通运动学模型在车速一上到 5–10 m/s 弯道就开始严重报错：决定赛车命运的不是车身质心怎么摆，而是四个接地轮胎印痕在 Kamm 摩擦圆里还剩多少侧向余量。**

### 核心问题
- 为什么大脚给油或急踩刹车（前后载荷转移 + 纵向牵引力暴增）会立刻挤压后轮侧向附着力，导致推头或甩尾？
- 如何用 **Pacejka Magic Formula** \((B, C, D, E)\) 和 **Fiala** 刷子模型精确刻画从峰前线性区、附着峰值到峰后负斜率饱和区的跃迁？
- **Liniger (2015)** 的稳态速度平衡流形揭示了哪两类性质完全相反的平衡点：局部稳定的**常规抓地转弯** vs 开环即刻打转、必须依靠闭环锁住的**不稳定过度转向漂移平衡点**？
- 从 1:43（ORCA）、1:10（F1TENTH / BARC）、1:5（AutoRally）到 1:1 方程式赛车，不同尺度在物理推重比、惯量与空气动力下压力上有何数量级差异？

### 推荐读什么
- [自主赛车竞速（任务全景）](../wiki/tasks/autonomous-car-racing.md) — 五级尺度体系与抓地+漂移控制地图总入口
- [车辆轮胎动力学与摩擦圆](../wiki/concepts/vehicle-tire-dynamics-friction-circle.md) — 动态单车模型、4-IWD 联合滑移、Pacejka/Fiala 与 Kamm 摩擦圆解析
- [Autonomous Driving 核心算法精讲合集](../wiki/overview/autonomous-driving-core-algorithms-series.md) · [PythonRobotics](../wiki/entities/python-robotics.md) — 运动学自行车模型与基础跟踪控制入门桥梁

### 推荐做什么
- 用 Python 对一个含 Pacejka 轮胎的模型画出一组 **“固定前轮转角 × 递增后轮油门驱动”** 的相平面图 \((v_y, r)\)，直观观察平衡点如何从稳定节点分叉为漂移鞍点（参考 Liniger OCAM 2015 §3）。

### 学完输出什么
- 一个可参数化的非线性动态单车/四轮 IWD 物理仿真测试脚本，清晰区分正常抓地稳定域与饱和滑移分叉边界。

---

## Stage 1 高速定位、赛道感知与状态估计

**赛车以 30 m/s 狂飙时，仅仅 20 ms 的激光雷达畸变、惯导漂移或控制延迟就足以让刹车点晚了 0.6 米——对赛道边墙或发卡弯 apex 而言这往往就是冲出赛道。**

### 核心问题
- 为什么仅靠后轮轮速编码器估算车身纵速 \(v_x\) 在急加速或漂移甩尾时会发生严重高估，从而摧毁横向控制稳定性？（参考 BARC `ekf_Dyn.py` 多传感器融合实践）
- 室内 1:10 赛道（F1TENTH）常用的 2D LiDAR 粒子滤波 / Scan Matching、FSD 方程式的锥桶视觉+3D LiDAR **FAST-LIO** 融合，以及全尺寸车常用的 **250 Hz RTK-GPS/IMU**（Stanford MARTY）该如何选型？
- 高速闭环下感知流水线延迟、执行器一阶伺服滞后（如转向舵机延迟）如何在观测状态增广或 MPC 前向预测中显式补偿？

### 推荐读什么
- [状态估计（State Estimation）](../wiki/concepts/state-estimation.md) · [传感器融合（Sensor Fusion）](../wiki/concepts/sensor-fusion.md)
- [卡尔曼滤波（Kalman Filter）](../wiki/formalizations/kalman-filter.md) · [扩展卡尔曼滤波（EKF）](../wiki/formalizations/ekf.md)
- [FAST-LIO](../wiki/entities/fast-lio.md) · [LiDAR SLAM / LIO / VIO 选型指南](../wiki/comparisons/lidar-slam-lio-vio-selection.md)
- [控制环路延迟建模（Control-Loop Latency Modeling）](../wiki/formalizations/control-loop-latency-modeling.md)

### 推荐做什么
- 在 F1TENTH 仿真激光雷达流或真实 BARC 日志（`ekf_Kin.py` vs `ekf_Dyn.py`）上测试主动滑移时只信轮速 vs 融合横向加速度计估计的侧偏角 \(\hat{\beta}\) 误差曲线；并在控制循环注入人工 30 ms 延迟检验补偿效果。

### 学完输出什么
- 一份附带真实滑移与延迟容错能力的状态估计器方案（明确区分 \(v_x\)、\(v_y\) 与 \(\beta\) 估计精度与延迟预算）。

---

## Stage 2 全局赛车线与时间最优速度规划

**千万不要沿着赛道几何中线跑——Betz 等 (2022) Survey 的数值对比表明，同一条赛道上最小时间赛车线比最短路径快出超过 11%。**

### 核心问题
- 同等车辆配置下，“**最短几何路径（36.98 s）**”、“**最小曲率平滑路径（33.72 s）**”与“**联立动力学最小时间赛车线（32.69 s）**”在切弯走线 apex 与刹车点选择上有何本质差异？
- 给定一条最小曲率固定几何中心线 \(q(s)\)，**[TOPP-RA](../wiki/methods/time-optimal-path-parameterization.md)** 如何借助后向可控集 \(K_i\) 与前向贪心策略以线性复杂度 \(\mathcal{O}(mN)\) 和 **100% 求解成功率**生成满足摩擦圆多边形界的速度轮廓 \(\dot{s}^*(s)\)？
- Bang-Bang 加速度切换带来的高频 Jerk 尖刺为什么会让车辆入弯重心突变？何时使用一阶插值 `TOPP-RA-intp` 或切向扩散/多模态交互轨迹生成（如 [Diffusion Planner](../wiki/entities/paper-diffusion-planner-autonomous-driving.md)）？

### 推荐读什么
- [时间最优路径参数化（TOPP / TOPP-RA）](../wiki/methods/time-optimal-path-parameterization.md) · [arXiv:1707.07239 论文归档](../sources/papers/topp_ra_arxiv_1707_07239.md)
- [轨迹优化（Trajectory Optimization）](../wiki/methods/trajectory-optimization.md) · [最优控制（Optimal Control）](../wiki/concepts/optimal-control.md)
- [Betz 等 Autonomous Racing Survey §IV](../sources/papers/betz_2022_autonomous_racing_survey.md) — 三种全局赛车线定量基准出处
- [Diffusion Planner（驾驶决策规划实体）](../wiki/entities/paper-diffusion-planner-autonomous-driving.md) — 面向多车复杂交互的生成式局部规划视角

### 推荐做什么
- 用 `hungpham2511/toppra`（或自编两遍 LP 可达集）沿着一条含多半径直–弯–发卡弯组合的 F1 最小曲率几何路径，添加 \(\sqrt{a_x^2 + (v^2 \kappa)^2} \le \mu g\) 的线性正十二边形近似约束，绘制 \((s, v)\) 极限速度包络图并统计单圈最短理论时间。

### 学完输出什么
- 一套自动化赛车全局最优走线 + TOPP-RA 基准速度曲线生成流水线，可用作后续一切控制器的参考线与圈速标尺。

---

## Stage 3 抓地竞速（不漂移）控制栈：MPCC / NMPC / LMPC

先用同一条赛车线比较完赛率、边界余量和圈速。判断漂移是否带来收益时，再用相同路面和车辆条件复测 Stage 4。

### 核心问题
- 为什么仅跟参考时间的常规跟踪器一旦落后就会被拉大，而 **MPCC（[Liniger 等 2015](../sources/papers/liniger_2015_mpcc_autonomous_racing.md)）** 引入虚拟弧长进度 \(\theta_A\) 与正交误差分解 \((e_c, e_l)\) 后，能在 50 Hz（\(N=40\)）同时决定“加速冲过直道还是微微切弯外倾”？
- 当赛道几何静态不变时，**LMPC（[Rosolia & Borrelli 2018](../sources/papers/rosolia_2018_lmpc_iterative_tasks.md)）** 如何用历史成功圈构筑样本安全集 \(SS^j\) 与终端值函数 \(Q^j(x)\)？递归可行与代价不增依赖哪些模型和约束假设？
- 如何为 20–100 Hz 车载计算选取并调参实时优化器——**OSQP**、**FORCES / HPIPM** 与 **[acados](../wiki/entities/acados.md)** SQP，并配合线性/非线性 [MPC](../wiki/methods/nonlinear-model-predictive-control.md)？

### 推荐读什么
- [PID 控制](../wiki/methods/pid-control.md) · [LQR](../wiki/formalizations/lqr.md) · [LQR / iLQR](../wiki/methods/lqr-ilqr.md) — Pure Pursuit / Stanley / LQR 等入门与线性反馈参照
- [模型预测控制（MPC）](../wiki/methods/model-predictive-control.md) · [非线性 MPC（NMPC）](../wiki/methods/nonlinear-model-predictive-control.md)
- [acados](../wiki/entities/acados.md) · [OSQP](../wiki/entities/osqp.md) · [MPC 求解器选型](../wiki/queries/mpc-solver-selection.md) · [MPC 调参指南](../wiki/queries/mpc-tuning-guide.md)
- [Liniger 等 MPCC（arXiv:1711.07300 / alexliniger/MPCC）](../sources/papers/liniger_2015_mpcc_autonomous_racing.md) · [Rosolia 等 LMPC（arXiv:1609.01387）](../sources/papers/rosolia_2018_lmpc_iterative_tasks.md)

### 推荐做什么
- 下载并跑通开源仓 `alexliniger/MPCC`，调节前瞻进给权重 \(q_\theta\) 与轮廓/滞后权重比 \((q_c, q_l)\)，体验小权重下稳重贴线、大进给权重下极限贴内弯路肩压边切过但逼近饱和边缘的变化。

### 学完输出什么
- 一套能在闭合赛道跑圈的单车基线。先用 Pure Pursuit 跟踪参考线，再按需比较 MPCC 或 LMPC。将横向误差、转向指令、实际转角和计时日志交给 [Stage 6](#lab-d19)。

---

## Stage 4 极限漂移控制与“抓地 ↔ 漂移”统一切换

**一进入松散越野泥沙、超窄回头发卡弯或抓地突发打滑失稳边界，必须主动稳定开环随即可打转的 `-20° ~ -45°` 过度转向漂移平衡流形——同时清楚何时该切回抓地出弯加速。**

### 核心问题
- 自主漂移为什么极难控制？斯坦福 DDL **MARTY（[Goh 等 AVEC 2018](../sources/papers/goh_2018_marty_automated_drifting.md)）** 如何通过**速度矢量旋转角率 \(\dot{\phi} = \dot{\beta} + r\)（分配给前轮 Fiala 反算）**与**合成横摆率 \(r_{\text{syn}}\) + 后轮摩擦圆推力角 \(\gamma\)（分配给后轮转速）**严格解耦路径跟踪与 `-40°` 漂移稳态，实现 `0.18 m` 横向 RMS 精度？
- **BMW + TU Delft（[Meijer 等 2024](../sources/papers/meijer_2024_nmpc_automated_drifting.md)）** 的三段式平衡流形 NMPC 在标准 BMW M3 上发现了什么量产工程死穴？（标准 ADAS **EPS 转向电机 ~30 Nm 最大力矩**在高速大侧偏角下无法抗衡前轮自回正力矩！）
- **[MPPI](../wiki/methods/mppi.md)** 在 1:5 AutoRally 泥地（>1700 圈 / >100 km）和 **[drift_drl](../wiki/entities/drift-drl.md)**（SAC-42 误差前瞻 + VFG + 低通动作滤波 `128 km/h / 45°` + 无专家标签 SAC-APP）如何绕开繁琐手工平衡流形？**[xcar-rlgpu](../wiki/entities/xcar-rlgpu.md)** 又如何在 GPU 上实现 4-IWD 几分钟练出多种飘移线？
- 如何在统一赛车软件栈里实现 **抓地 ↔ 漂移** 双向选型、混编原语（如 Liniger 95 动作原语中混含 26 漂移原语）以及防震荡无扰切换？

### 推荐读什么
- [自主漂移控制（Autonomous Drifting Control）](../wiki/concepts/autonomous-drifting-control.md) — 四大流派深度汇总与反打物理机制
- [抓地竞速（不漂移）vs 漂移控制](../wiki/comparisons/grip-racing-vs-drifting-control.md) — **本纵深双域整合核心对比页**
- [MPPI](../wiki/methods/mppi.md) · [drift_drl](../wiki/entities/drift-drl.md) · [xcar-rlgpu](../wiki/entities/xcar-rlgpu.md)
- [赛车漂移强化学习开源景观总览](../wiki/overview/racing-drift-rl-open-source-landscape.md) — 一站索引 `Gym-Khana` / `DOA` / `drift-mpc-ackermann` / `LearningMPC` 等 10+ 开源库
- [MARTY 论文归档](../sources/papers/goh_2018_marty_automated_drifting.md) · [BMW NMPC 论文归档](../sources/papers/meijer_2024_nmpc_automated_drifting.md)

### 推荐做什么
- 在 [xcar-rlgpu](../wiki/entities/xcar-rlgpu.md) 运行连续圆环、8 字漂移训练对比固定不同侧倾/后轮滑移界策略表现；在同一仿真地图对比纯 MPCC 抓地过急发卡弯（降速过弯）与 MPPI/SAC-APP 甩尾对准直道出弯的局部时速与姿态特征。

### 学完输出什么
- 一组涵盖不同路面摩擦 \(\mu \in [0.3, 1.0]\) 的双域评测结果与基于侧偏角阈值 / 混合奖励的抓地–漂移模式切换规范。

---

## Stage 5 强化学习、超人博弈与多车对抗竞速

**只有一台车孤零零冲圈速只是计时赛；一旦网格上塞满贴身防守与利用尾流抢内线的对手，规则启发式就会在复杂博弈里露出破绽。**

### 核心问题
- **[GT Sophy（Nature 2022）](../wiki/entities/paper-gt-sophy.md)** 为何采用 **32 分位数 QR-SAC**（`n-step=7`, `gamma=0.9896`, `alpha=0.01`, `4x2048 ReLU`, 21 台 PlayStation `10 Hz` 执行）而非标量平均 Q 值？如何通过“多场景回放配比 + 体育道德碰撞罚则”在 4v4 完整比赛正面胜过 FIA 世界冠军？
- **[Vision GT Sophy（RLC 2024）](../sources/papers/vasco_2024_gt_sophy_vision.md)** 如何借助[特权信息训练（Privileged Training）](../wiki/concepts/privileged-training.md)实现“Critic 看 531 维全局特权轨道、Actor 部署仅凭 64×64 RGB 图像 + 17 维本体感觉跑赢超 13 万在线玩家”？
- On-policy **PPO**（如 `xcar-rlgpu` GPU 并发）与 Off-policy **SAC / QR-SAC**（如 `drift_drl`、`GT Sophy`）在连续汽车竞速中如何权衡？如何结合 [轨迹优化 vs RL](../wiki/comparisons/trajectory-opt-vs-rl.md) 或 [残差策略学习](../wiki/methods/residual-policy-learning.md)（如在 MPC/几何律之上仅靠 RL 补偿高频轮胎非线性残差）？

### 推荐读什么
- [GT Sophy（Nature 2022 + RLC 2024 视觉扩展）](../wiki/entities/paper-gt-sophy.md)
- [强化学习（RL）](../wiki/methods/reinforcement-learning.md) · [SAC](../wiki/methods/sac.md) · [PPO](../wiki/methods/ppo.md) · [PPO vs SAC](../wiki/comparisons/ppo-vs-sac.md)
- [MPC vs RL](../wiki/comparisons/mpc-vs-rl.md) · [轨迹优化 vs RL](../wiki/comparisons/trajectory-opt-vs-rl.md)
- [特权信息训练](../wiki/concepts/privileged-training.md) · [课程学习](../wiki/concepts/curriculum-learning.md) · [残差策略学习](../wiki/methods/residual-policy-learning.md) · [行为克隆](../wiki/methods/behavior-cloning.md) · [DAgger](../wiki/methods/dagger.md)

### 推荐做什么
- 在 [F1TENTH Gym](../wiki/entities/f1tenth-gym.md) 开启 `num_agents=2`（一车按 Pure Pursuit / MPCC 阻挡中心线，另一车用 SAC + 2D LiDAR 前瞻雷达 + 课程学习），训练安全内线超车与尾流并排过弯，测量碰撞率与超车成功率曲线。

### 学完输出什么
- 一份带多场景超车策略评估报告的竞速 RL 训练基线（明确单圈时间、碰撞惩罚权衡与课程收敛曲线）。

---

## Stage 6 仿真器、实车测试床、安全边界与 Sim2Real

先验证模型在未参与辨识的弯道上能否预测转角，再检查控制器在延迟或低附着条件下能否守住赛道边界。

### 核心问题
- 竞速研发该在 **[F1TENTH Gym](../wiki/entities/f1tenth-gym.md)**、**[BARC](../wiki/entities/barc.md)**（1/10 ROS + Arduino 全栈实车）、**[CARLA](../wiki/entities/carla.md)**（三维城市视觉漂移与交通交互）之间如何选型组合？复查 F1TENTH 的 0.61% 圈速差时，哪些车辆与赛道条件限制了这个数字的外推？
- 轮足地面高速平台（如 Go2-W）高速过弯打滑时，**[RACER](../wiki/entities/paper-racer-residual-adaptive-wheeled-quadruped-racing.md)** 如何靠“独轮车名义 MPPI + LoRRA 低秩残差微调（约 400 条实机数据）”解决下层闭环失配？
- 如何用辨识、域随机化和处理器在环测试评估电调死区、转向饱和与时延？[CBF](../wiki/concepts/control-barrier-function.md) 的边界条件在模型失配、执行器饱和或优化无解时还成立吗？

### 推荐读什么
- [HighwayEnv](../wiki/entities/paper-as-131-highway-env-an-environment-for-autonomous-drivin.md) — 将战术换道的离散决策测试与高速极限动力学、实车安全验证分开，不用于替代后两者。
- [F1TENTH Gym](../wiki/entities/f1tenth-gym.md) · [BARC](../wiki/entities/barc.md) · [CARLA](../wiki/entities/carla.md) · [仿真器选型指南](../wiki/queries/simulator-selection-guide.md)
- [RACER（轮足高速过弯 MPPI + LoRRA 残差）](../wiki/entities/paper-racer-residual-adaptive-wheeled-quadruped-racing.md)
- [系统辨识](../wiki/concepts/system-identification.md) · [域随机化](../wiki/concepts/domain-randomization.md) · [Sim2Real](../wiki/concepts/sim2real.md) · [处理器在环 Sim2Real](../wiki/concepts/processor-in-the-loop-sim2real.md) · [Sim2Real 检查清单](../wiki/queries/sim2real-checklist.md)
- [控制障碍函数（CBF）](../wiki/concepts/control-barrier-function.md) · [安全强化学习（Safe RL）](../wiki/methods/safe-rl.md)

### 推荐做什么

把单车基线、漂移策略或多车策略分别送入同一组测试。先用单车排除转向和计时误差，再给有对手的回合加入碰撞与避让检查。

<a id="lab-d19"></a>

### 单车实验 · 用留出圈验证转向模型与保护接管

1. **T2 辨识**　沿用 [N6 的留出方法](depth-robot-modeling-digital-twin.md#lab-n6)，用车辆数据重新建模。按 Stage 3 同一配置补采多圈日志，记录时间戳、目标转角 `u` 和实际前轮转角 `δ`（rad）。先按完整圈分出拟合、选延迟和最终测试三组。用等间隔采样、未饱和的左右转向段拟合 `δ[k+1] = a δ[k] + b u[k−d]`，其中 `d` 为非负整数延迟拍数。
2. **留出检验**　冻结 `a、b、d`，在测试圈从初始转角与已知指令历史递推，中途不回填真值。与直接取 `δ[k+1] = u[k]` 的基线比较均方根误差和最大绝对误差。若模型只在拟合圈改善，检查输入激励、时钟和饱和区间。
3. **T3 安全验证**　固定仿真车辆、路线、控制周期、初态与种子。用原控制器先跑正常圈，再分别降低附着、引入转向延迟、切断指令。若控制器支持替换内部转向模型，只换模型后复跑。预先规定车身轮廓到边界的最小余量与接管时限。超时应拒绝旧指令并切入已验证的模拟停车逻辑，记录触发到接管及停稳的时间。

**没有转角日志时先自检 T2。** 用 Python 的 `random.Random(seed)` 分别取种子 0、1、2，每组连续调用 90 次 `uniform(-0.2, 0.2)` 生成指令。令初始转角和此前指令为零，取 `a = 0.8`、`b = 0.2`、`d = 1` 生成无噪声转角。在第 0 组对每个候选延迟 0–3 拍分别最小二乘拟合，用第 1 组的递推误差选延迟。应选中 1 拍，第 2 组均方根误差应小于 `1e-8 rad`。合成序列只用于检查代码。

**闭环失败判据**　边界余量不足、接管超时或过期指令生效均判失败。正常圈未完赛也算失败。故障时按要求安全停车单列，保留中止回放。进阶再用 `F1TENTH` 或 `BARC` 数据估计侧偏刚度和有效摩擦系数，对照加入 QP-CBF 后的边界介入与不可行次数。

### 学完输出什么
- **T3 仿真**　向 [M08](motion-control.md#module-m08) 提交留出误差、分工况完赛数与总圈数、最小边界余量、接管记录和首次失败回放。只在两组都完赛的对应圈比较圈速。
- **T4 实测（选做）**　先在受控台架核对转向限位、看门狗、独立急停与复位不自启。需要测车时，另在人员隔离的封闭场地按现场规程限速验证，分别报告台架和车辆结果。

---

## 领域里程碑编年史

| 年份 | 代表事件 / 论文 | 核心技术突破 |
|------|---------------|--------------|
| 2004 | **DARPA Grand Challenge（Mojave 沙漠）** | 现代高速自主越野地面竞速起点，确立感知–规划–实时车辆控制全栈架构 |
| 2015 | **MPCC & 1:43 ORCA（Liniger 等, OCAM 2015）** | 以进度变量融合规划与 50 Hz 在线追踪，并以平衡流形分叉理论区分正常转向 vs 漂移 |
| 2018 | **LMPC（TAC） / AutoRally MPPI（T-RO） / MARTY（AVEC）** | 抓地“越跑越快”安全集迭代、GPU 采样式泥地 40 Hz 漂移及全尺寸 DeLorean `-40°` 稳定漂移同年涌现 |
| 2020 | **F1TENTH（PMLR） & drift_drl（ICRA）** | 1/10 标准化仿真实车生态（0.61% gap）与跨车型零样本 `128 km/h / 45°` DRL 漂移 |
| 2022 | **[GT Sophy](../wiki/entities/paper-gt-sophy.md)（Nature 2022）** | QR-SAC + 21 台 PlayStation + 体育道德奖励，4v4 正赛超越《Gran Turismo》人类冠军 |
| 2024–2026 | **Vision GT Sophy（RLC 2024） / BMW M3 NMPC / RACER** | 64×64 非对称纯视觉超人竞速；量产 M3 揭露 EPS 30 Nm 瓶颈；轮足低秩残差过弯适应 |

---

## 常见高频翻车点排障清单

| 故障症状 | 最可能根因 | 对症排查入口 |
|---------|-----------|--------------|
| 柏油高附着竞速总是甩尾且圈速明显比基准慢 | 未限制后轮驱动过载或奖励里缺滑移耗散约束，导致过弯陷入能量损耗 | 查看 [抓地竞速 vs 漂移控制](../wiki/comparisons/grip-racing-vs-drifting-control.md) 与 [车辆轮胎动力学与摩擦圆](../wiki/concepts/vehicle-tire-dynamics-friction-circle.md) |
| 一进弯或连续 S 弯切向另一边立即原地 Spin-out | 使用了仅适应小滑移的常规转向律，或前轮转向速度/扭矩（EPS 极限）追不上横摆加速度 | 查看 [自主漂移控制](../wiki/concepts/autonomous-drifting-control.md) MARTY 解耦律与 BMW 30 Nm 限制分析 |
| `drift_drl` 新装最新版 CARLA API 报错不匹配 | 研究仓绑定旧版作者自定义 0.9.5 编译包与特定车辆属性表 | 参照 [开源景观总览](../wiki/overview/racing-drift-rl-open-source-landscape.md) 核查版本，或改用 `xcar-rlgpu` / `f1tenth_gym` |
| 从仿真直接迁到 1/10 真车总是在直道末梢刹车不及冲出外墙 | 忽略了 LiDAR/控制回路几十毫秒通信延迟及真实轮胎摩擦比默认配置低 | 按 Stage 1 + [F1TENTH Gym](../wiki/entities/f1tenth-gym.md) CMA-ES 参数辨识及 [控制环路延迟建模](../wiki/formalizations/control-loop-latency-modeling.md) 标定 |

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 动态单车、Pacejka/Fiala 与平衡点分叉 | [车辆轮胎动力学与摩擦圆](../wiki/concepts/vehicle-tire-dynamics-friction-circle.md) · [自主赛车竞速](../wiki/tasks/autonomous-car-racing.md) |
| Stage 1 | 打滑速估计矫正与控制时延补偿 | [传感器融合](../wiki/concepts/sensor-fusion.md) · [EKF](../wiki/formalizations/ekf.md) · [控制环路延迟建模](../wiki/formalizations/control-loop-latency-modeling.md) |
| Stage 2 | 全局赛车线比较与 TOPP-RA 速度轮廓 | [时间最优路径参数化](../wiki/methods/time-optimal-path-parameterization.md) · [轨迹优化](../wiki/methods/trajectory-optimization.md) |
| Stage 3 | **不漂移抓地控制栈**：MPCC / LMPC / acados | [非线性 MPC](../wiki/methods/nonlinear-model-predictive-control.md) · [acados](../wiki/entities/acados.md) · [MPC 求解器选型](../wiki/queries/mpc-solver-selection.md) |
| Stage 4 | **漂移控制与双域切换**：解耦/NMPC/MPPI/DRL | [自主漂移控制](../wiki/concepts/autonomous-drifting-control.md) · [抓地 vs 漂移对比](../wiki/comparisons/grip-racing-vs-drifting-control.md) · [MPPI](../wiki/methods/mppi.md) |
| Stage 5 | 超人级 RL（QR-SAC）与多车博弈超车 | [GT Sophy](../wiki/entities/paper-gt-sophy.md) · [SAC](../wiki/methods/sac.md) · [特权信息训练](../wiki/concepts/privileged-training.md) |
| Stage 6 | [单车系统辨识与安全验证](#lab-d19)，选做实测 | [F1TENTH Gym](../wiki/entities/f1tenth-gym.md) · [BARC](../wiki/entities/barc.md) · [Sim2Real](../wiki/concepts/sim2real.md) · [CBF](../wiki/concepts/control-barrier-function.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（完整目录见[路线总览](motion-control.md#depth-optional-index)）：
  - [AI 竞速无人机纵深](depth-drone-racing.md) — 空中极速极限控制（17 维状态、非凸单桨推力界与冠军视觉 RL 对照）
  - [传统模型控制](depth-classical-control.md) — MPC、LQR 与实时数值最优化底座
  - [导航（Navigation）](depth-navigation.md) — 户外移动定位、SLAM 与一般局部规划对照
  - [Sim2Real](depth-sim2real.md) — 从仿真系统辨识、延迟对齐到硬件在环上线清单
  - [安全控制](depth-safe-control.md) — CBF 与安全过滤层设计
  - [双/多机器人协作](depth-multi-robot-collaboration.md) — 多车对抗超车博弈走廊与群体协调安全边界对照

## 参考来源

- [betz_2022_autonomous_racing_survey.md](../sources/papers/betz_2022_autonomous_racing_survey.md) — Betz et al., *Autonomous Vehicles on the Edge: A Survey on Autonomous Vehicle Racing* (IEEE OJ-ITS 2022, arXiv:2202.07008)
- [liniger_2015_mpcc_autonomous_racing.md](../sources/papers/liniger_2015_mpcc_autonomous_racing.md) — Liniger, Domahidi, Morari, *Optimization-Based Autonomous Racing of 1:43 Scale RC Cars* (OCAM 2015, `alexliniger/MPCC`)
- [rosolia_2018_lmpc_iterative_tasks.md](../sources/papers/rosolia_2018_lmpc_iterative_tasks.md) — Rosolia & Borrelli, *Learning Model Predictive Control for Iterative Tasks* (IEEE TAC 2018)
- [topp_ra_arxiv_1707_07239.md](../sources/papers/topp_ra_arxiv_1707_07239.md) — Pham & Pham, *TOPP-RA* (IEEE T-RO 2018, arXiv:1707.07239)
- [williams_2018_mppi_autorally.md](../sources/papers/williams_2018_mppi_autorally.md) — Williams et al., *Information-Theoretic MPC / AutoRally* (IEEE T-RO 2018)
- [goh_2018_marty_automated_drifting.md](../sources/papers/goh_2018_marty_automated_drifting.md) — Goh, Goel, Gerdes, *A Controller for Automated Drifting Along Complex Trajectories* (AVEC 2018, Stanford DDL MARTY)
- [meijer_2024_nmpc_automated_drifting.md](../sources/papers/meijer_2024_nmpc_automated_drifting.md) — Meijer, Albin, Ferranti, *NMPC for Automated Drifting* (BMW + TU Delft, arXiv:2405.10859)
- [cai_2020_drift_drl.md](../sources/papers/cai_2020_drift_drl.md) — Cai et al., *High-Speed Autonomous Drifting with Deep RL* (ICRA 2020, `caipeide/drift_drl`)
- [wurman_2022_gt_sophy.md](../sources/papers/wurman_2022_gt_sophy.md) · [vasco_2024_gt_sophy_vision.md](../sources/papers/vasco_2024_gt_sophy_vision.md) — Sony AI & Polyphony Digital GT Sophy (Nature 2022 / RLC 2024)
- [f1tenth_pmlr_2020_okelly.md](../sources/papers/f1tenth_pmlr_2020_okelly.md) · [carla_arxiv_1711_03938.md](../sources/papers/carla_arxiv_1711_03938.md) · [racer_arxiv_2610_07409.md](../sources/papers/racer_arxiv_2610_07409.md) · [racing_drift_rl_open_source_landscape.md](../sources/papers/racing_drift_rl_open_source_landscape.md)
- 开源测试床：[f1tenth_gym](../sources/repos/f1tenth_gym.md) · [barc](../sources/repos/barc.md) · [drift_drl](../sources/repos/drift_drl.md) · [xcar-rlgpu](../sources/repos/xcar_rlgpu.md)
- 起点里程碑：DARPA Grand Challenge 2004（Mojave Desert 142-mile Autonomous Vehicle Race，见 Betz 等 IEEE OJ-ITS 2022 Survey §I–II）

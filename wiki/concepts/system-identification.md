---
type: concept
status: complete
summary: "System Identification 通过估计动力学和执行器参数缩小模型误差，是高性能控制和 sim2real 的关键支撑。"
updated: 2026-12-23
related:
  - ./robot-link-and-rotor-inertia.md
  - ./humanoid-closed-loop-inertia-calibration.md
  - ../methods/joint-actuator-parameter-identification.md
  - ../methods/sim2real-joint-sysid-experiment-design.md
  - ../entities/flobaroid.md
  - ../entities/paper-bam-extended-friction-servo-actuators.md
  - ../entities/paper-pace-sim2real-legged-robots.md
  - ../entities/paper-notebook-sampling-based-system-identification-with-active.md
  - ../entities/prime-system-id.md
  - ../entities/mujoco-sysid.md
  - ../entities/paper-ura-humanoid.md
  - ../queries/sim2real-closed-loop-engineering.md
  - ./sim2real.md
  - ./gravity-compensation.md
  - ../queries/urdf-link-inertia-real-robot-check.md
original:
  - ../../sources/papers/hwangbo_actuator_net_reading_arxiv_1901_08652_sysid1.md
sources:
  - ../../sources/papers/robot_link_rotor_inertia_primary_refs.md
  - ../../sources/papers/urdf_link_inertia_real_robot_check.md
  - ../../sources/papers/system_identification.md
  - ../../sources/papers/ura-humanoid-arxiv-2612-29055.md
  - ../../sources/blogs/wechat_freedof_sim2real_dynamics_identification.md
  - ../../sources/blogs/wechat_shenlan_sim2real_sysid_to_adaptation.md
  - ../../sources/blogs/wechat_humanoid_zhiyan_inertia_closedloop_calib_2026-08-26.md
  - ../../sources/papers/spi_active_arxiv_2505_14266.md
  - ../../sources/papers/prime_arxiv_2605_17681.md
---

# System Identification

**System Identification（系统辨识 / SysID）**：通过实验数据估计机器人动力学、执行器、摩擦、延迟等模型参数，使模型更接近真实系统的过程。

## 一句话定义

State Estimation 在回答“机器人现在是什么状态”，那 **System Identification** 回答的是：

> 我拿来做控制和仿真的这个模型，到底准不准？

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| SysID | System Identification | 系统辨识，估计物理/动力学参数 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| TSID | Task-Space Inverse Dynamics | 任务空间逆动力学求解关节力矩的 WBC 实现 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| IMU | Inertial Measurement Unit | 惯性测量单元，提供加速度与角速度 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| DR | Domain Randomization | 训练时随机化仿真参数以提升跨域鲁棒迁移 |

## 为什么重要

机器人里大量方法都默认你至少有一个“还算靠谱”的模型。

比如：
- MPC 需要预测模型
- TSID / WBC 需要动力学模型
- Sim2Real 需要仿真模型
- State Estimation 也常常需要运动学 / 动力学先验

但真实机器人不是论文里的理想刚体。

真实世界里会有：
- 质量参数不准
- 转动惯量不准
- 电机带宽有限
- 摩擦模型不准
- 传动间隙 / 柔顺性
- 控制延迟
- 接触模型偏差

如果这些东西差太多，控制器就会建立在错误世界观上。

一句话：

> SysID 的作用，就是把“我以为机器人是这样的”尽量修正成“机器人其实是这样的”。

## 核心原理

SysID 的主线是「设计激励 → 采集输入输出 → 参数化模型 → 最小化预测误差」，细节见下文「基本思路」与「常见方法」。刚体部分对惯性参数线性（回归矩阵形式），执行器与摩擦部分通常非线性或需黑盒拟合。一手例证（Hwangbo et al. 2019，arXiv:1901.08652）：刚体参数取 CAD 并按约 ±15% 质量、±2 cm 质心随机化，而难以解析建模的执行器链路（SEA、延迟、内部控制环）用小 MLP 从位置误差/速度历史回归力矩，宽频激励数据不到 4 分钟即可采集；验证误差 0.74 Nm，理想执行器模型为 3.55 Nm。

## 到底在辨识什么

System Identification 不是只辨识一个质量参数，它可能覆盖多个层级。

### 1. Rigid-body Parameters
刚体参数，包括：
- link 质量
- 质心位置
- 转动惯量

这类参数通常影响：
- inverse dynamics
- WBC / TSID
- 动力学仿真

### 2. Actuator Dynamics
执行器层参数，包括：
- 电机时间常数
- 扭矩常数
- 带宽
- 控制延迟
- 电流环 / 速度环等效动态

这类参数对 sim2real 很关键。关节侧 **转子反射惯量 $I_a$ + 库仑/粘滞摩擦** 怎么从数据里估，见 [关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md)；**恒速/恒扭矩稳态响应法（SSRM）** 先拆 $B,T_c$ 见 [SSRM](../methods/ssrm-steady-state-response-method.md)；实验怎样让延迟/摩擦/惯量可分开，见 [关节动力学辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md)。

### 3. Friction / Damping / Compliance
非理想因素，包括：
- 库仑摩擦
- 黏性摩擦
- Stribeck 低速效应（见 [Joint Friction Models](./joint-friction-models.md)）
- 关节阻尼
- 柔顺性 / 弹性
- 齿隙 / backslash / hysteresis

这些往往才是“仿真里能跑，真机一塌糊涂”的罪魁祸首。

### 4. Contact-related Parameters
接触相关参数，包括：
- 地面摩擦系数
- 接触刚度 / 阻尼
- 足底模型
- 碰撞恢复参数

在 locomotion 和 sim2real 里，这类参数很敏感。

## 基本思路

最常见的系统辨识思路是：

### 1. 设计激励实验
让机器人执行一些能“激发系统特性”的动作。

比如：
- 单关节扫频
- 正弦轨迹跟踪
- 多关节组合动作
- 站立扰动实验
- 跌落 / 接触测试（谨慎）

如果激励不够，参数就不可辨识。更细的「哪些参数在阶跃上结构性分不开、该换什么工况」见 [关节动力学辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md)。

### 2. 采集输入输出数据
采集：
- 控制输入
- 关节位置 / 速度 / 加速度
- IMU
- 力传感器
- 电流 / 扭矩估计

### 3. 建立参数化模型
例如：

$$
y = f(x, u; \theta)
$$

其中 \( \theta \) 是待辨识参数。

### 4. 优化参数
通过最小化预测和真实数据误差来求参数：

$$
\theta^* = \arg\min_{\theta} \sum_k \| y_k^{meas} - y_k^{pred}(\theta) \|^2
$$

这本质上就是一个参数估计问题。

```mermaid
flowchart TD
    Targets["待辨识层级 (刚体惯量 / 执行器带宽与延迟 / 摩擦与柔性 / 接触参数)"] --> Excite["1. 设计宽频激励实验 (扫频 / 正弦轨迹 / 主动探索)"]
    Excite --> Data["2. 采集输入输出数据 (控制指令 / 关节位置速度 / IMU / 力矩)"]
    Data --> Model["3. 建立参数化或混合残差模型 (线性回归 / 非线性 / 执行器网络)"]
    Model --> Opt["4. 最小化预测与实测误差求最优参数 theta*"]
    Opt --> Val["闭环控制数据验证"]
    Val -->|"用于校准仿真与控制模型"| Apply["支撑 MPC / TSID / 状态估计 与 设定 DR 随机化中心"]
```

## 常见方法

### 1. Least Squares / Linear Regression
如果模型能整理成对参数线性：

$$
Y(q, \dot{q}, \ddot{q}) \theta = \tau
$$

那就可以直接用最小二乘。

这是经典刚体动力学参数辨识路线。

优点：
- 清晰
- 快
- 理论成熟

缺点：
- 对噪声、未建模动态、参数耦合较敏感

### 2. Nonlinear Optimization
当模型对参数是非线性的，就要做非线性最优化。

常见于：
- actuator model fitting
- friction model fitting
- contact model fitting

### 3. Frequency-domain Identification
对执行器、伺服、低层控制链路常用。

比如扫频后估计：
- 带宽
- 相位延迟
- 共振特性

### 4. Black-box Identification
不强依赖物理结构，直接学输入输出映射。

例如：
- ARX / ARMAX
- neural network residual model
- Gaussian process residual dynamics

优点：
- 拟合能力强

缺点：
- 可解释性差
- 泛化和安全性要小心

人形跟踪的例子是 [URA](../entities/paper-ura-humanoid.md)。WAV 用标称机体规格和本体历史预测关节命令引起的状态变化，以目标机日志校准预测，再将模型用于离线策略更新。这里交付的是可预测的动力学映射。若下游需要回填可解释的惯量、摩擦或增益，则需另做带物理参数的辨识。

### 5. Residual / Hybrid Modeling
工程上很实用的一种折中：
- 主体用 physics-based model
- 剩余误差用 learned residual 去补

这条路在 sim2real 和 high-performance control 里很常见。

## 在机器人中的典型用途

### 1. 提升仿真可信度
给 MuJoCo / Isaac / 自研仿真器填入更真实参数，减少 sim-real gap。

### 2. 提升模型控制表现
MPC、inverse dynamics、TSID、WBC 都会受益于更准的模型。

### 3. 帮助状态估计
更准的模型会让预测步骤更靠谱。

### 4. 支持域随机化范围设定
Domain Randomization 不是乱抖参数。

更合理的做法是：
- 先通过 SysID 估一个参数中心值
- 再围绕这个中心值做随机化

这比纯拍脑袋随机稳得多。

## 和已有页面的关系

### 和 Sim2Real 的关系
System Identification 是 sim2real 的主力方法之一，用来减少物理参数、执行器、接触模型的 gap。

见：[Sim2Real](./sim2real.md)

### 和 State Estimation 的关系
状态估计回答“当前状态是什么”，系统辨识回答“预测状态用的模型对不对”。两者很容易混，但职责不同。

见：[State Estimation](./state-estimation.md)

### 和 TSID / WBC 的关系
如果动力学参数、摩擦、执行器响应差太多，TSID / WBC 的力矩计算就可能变形。

见：[TSID](./tsid.md)

见：[Whole-Body Control](./whole-body-control.md)

### 和 MPC 的关系
MPC 的预测质量高度依赖模型质量。模型错得离谱，预测再漂亮也没用。

见：[Model Predictive Control (MPC)](../methods/model-predictive-control.md)

## 工程实践

- 激励要覆盖宽频谱：Hwangbo 2019 的执行器网络用 1–25 Hz 的足端正弦加人工扰动采数据，激励窄会使模型在闭环中出现非自然振荡。
- 验证集误差不等于闭环误差：同文中策略实测数据上的力矩误差（0.966 Nm）明显高于验证集（0.740 Nm），应保留闭环数据做测试。
- 执行器延迟难以手调：该文手调解析执行器模型一周以上仍不能让策略站稳，改用数据拟合一天内完成（原文经验，非通用保证）。
- 流程上先校准可建模项，再围绕基准做 DR；检查清单见上文「常见误区」与「继续深挖入口」中的实验设计页。

## 局限

- 数据驱动的执行器模型分布外误差上升，且各关节独立建模的假设对耦合执行器（如共用蓄能器的液压）可能不成立（Hwangbo 2019 讨论）。
- 需要日志、回归、力矩测量等基础设施，建模本身仍占开发时间。
- 参数会随磨损、载荷、温度漂移，见「常见误区」第 1 条。

## 常见误区

### 1. 以为 SysID 做一次就完事
机器人会磨损、载荷会变、温度会变，参数会漂。

### 2. 只辨识刚体参数，不管执行器
很多时候真正搞你的不是质量矩阵，而是 actuator delay 和 friction。

### 3. 离线误差小，不代表闭环一定好
有些参数 fit 数据很好，但放进控制器里未必最稳。

### 4. 激励设计太弱
如果实验动作太单一，很多参数根本不可辨识。

### 5. 把 SysID 和 Domain Randomization 对立起来
这俩不是竞争关系，而是组合拳：
- SysID 给中心
- DR 给鲁棒性

### 6. 在错误默认模型上放大 DR
厂商 URDF 未校准就大幅放宽质量/摩擦/时延随机范围，策略易过度保守。先用激励轨迹校准可建模项，再围绕该基准做 DR；闭环读法见 [Sim2Real 闭环误差分层工程](../queries/sim2real-closed-loop-engineering.md)。

## 在人形机器人里为什么更难

因为人形机器人同时有：
- 高自由度
- 强耦合
- 接触切换
- 执行器复杂
- 足底接触不确定
- 大量未建模柔顺性

所以人形 SysID 往往不能只靠一套“全局完美参数”，而更像：
- 核心参数辨识
- 执行器模型拟合
- 残差补偿
- 域随机化兜底

量产整机还多一层：[闭环惯量标定](./humanoid-closed-loop-inertia-calibration.md) — 单关节台架覆盖不了电池/外壳/负载的分布式质量，要用行为（力矩 + IMU + 足底力）倒推身体，并绑机身序列号终身更新。可运行实例见 [PRIME](../entities/prime-system-id.md)。

## 继续深挖入口

如果你想沿着 system identification 继续往下挖，建议从这里进入：

### 论文入口
- [Sim2Real（概念总览）](./sim2real.md)
- [Survey Papers](../../references/papers/survey-papers.md)

### 仿真 / 平台入口
- [Simulation](../../references/repos/simulation.md)
- [Differentiable Simulation](./differentiable-simulation.md) — 可微仿真 + 梯度 SysID（四足课程 Ch3）
- [Joint Friction Models](./joint-friction-models.md)、[Friction Compensation](./friction-compensation.md)
- [Gravity Compensation](./gravity-compensation.md) — $g(q)$ 的精度由惯性参数决定
- [关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md) — $I_a$ / 摩擦：Fourier+OLS（要力矩）vs CMA-ES 仿真对齐（只要编码器）
- [关节动力学辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md) — 单关节 PD：延迟→摩擦→惯量→柔性的分级实验与纠缠表
- [MuJoCo SysID（Google DeepMind 官方工具箱）](../entities/mujoco-sysid.md) — 基于真机日志，有限差分 Jacobian + 并行 rollout + 有界最小二乘拟合模型和传感参数
- [FloBaRoID](../entities/flobaroid.md) — Fourier 激励 + 两步摩擦的开源流水线
- [Quadruped Control Curriculum](../entities/quadruped-control-curriculum.md)
- [PACE（足式系统化 Sim2Real）](../entities/paper-pace-sim2real-legged-robots.md) — chirp 悬空数据 + [CMA-ES](../methods/cma-es.md) 紧凑关节参数辨识（arXiv:2509.06342）
- [SPI-Active（采样式 SysID + 主动探索）](../entities/paper-notebook-sampling-based-system-identification-with-active.md) — GPU 并行采样辨识 Go2 质量/惯量 + 最大化 FIM 的主动激励（CoRL 2025 Oral）
- [PRIME](../entities/prime-system-id.md) — 接触隐式 MAP：轨迹 + 摩擦接触力 + 惯量联合估计（RSS 2026，已开源）
- [人形整机闭环惯量标定](./humanoid-closed-loop-inertia-calibration.md) — 量产出厂体检：运动学 / 惯量 / IMU 零偏 / 足底力
- [URDF 连杆惯量对照真机检查](../queries/urdf-link-inertia-real-robot-check.md) — 把厂商 `<inertial>` 分层对照台秤 / $g(q)$ / 可辨识组合
- [Sim2Real 闭环误差分层工程](../queries/sim2real-closed-loop-engineering.md) — SysID → 训练 → 前馈/适应 → 安全的持续校准闭环

## 参考来源

- [URA 论文归档](../../sources/papers/ura-humanoid-arxiv-2612-29055.md) — 用本体历史和真机日志校准动力学预测器。

- [sources/papers/hwangbo_actuator_net_reading_arxiv_1901_08652_sysid1.md](../../sources/papers/hwangbo_actuator_net_reading_arxiv_1901_08652_sysid1.md) — Hwangbo 2019 执行器网络通读归档（arXiv:1901.08652）

- [sources/papers/system_identification.md](../../sources/papers/system_identification.md) — 来源笔记（Nguyen 2011 / Gautier 激励轨迹 / Hwangbo ActuatorNet 2019）
- [sources/papers/urdf_link_inertia_real_robot_check.md](../../sources/papers/urdf_link_inertia_real_robot_check.md) — URDF `<inertial>` 与真机对照的规范 / 物理一致性 / Atkeson 回归
- [sources/blogs/wechat_freedof_sim2real_dynamics_identification.md](../../sources/blogs/wechat_freedof_sim2real_dynamics_identification.md) — 单关节可辨识性与分级实验设计
- [sources/blogs/wechat_shenlan_sim2real_sysid_to_adaptation.md](../../sources/blogs/wechat_shenlan_sim2real_sysid_to_adaptation.md) — SysID 作为 Sim2Real 起点、勿在默认 URDF 上盲目扩 DR
- [sources/papers/spi_active_arxiv_2505_14266.md](../../sources/papers/spi_active_arxiv_2505_14266.md) — SPI-Active：采样式辨识 + 主动探索最大化 FIM（CoRL 2025）
- [sources/blogs/wechat_humanoid_zhiyan_inertia_closedloop_calib_2026-08-26.md](../../sources/blogs/wechat_humanoid_zhiyan_inertia_closedloop_calib_2026-08-26.md) — 人形量产「出厂体检」与整机闭环辨识
- [sources/papers/prime_arxiv_2605_17681.md](../../sources/papers/prime_arxiv_2605_17681.md) — PRIME：接触隐式惯量 + 运动估计（RSS 2026）
- Gautier & Khalil, *Direct calculation of minimum set of inertial parameters of serial robots* — 最小参数集辨识经典
- Wensing et al., *Linear Matrix Inequalities for Physically Consistent Inertial Parameter Identification* (2018) — 物理一致性约束辨识
- Hwangbo et al., *Learning Agile and Dynamic Motor Skills for Legged Robots* (2019) — 执行器网络用于模型 gap 处理

## 推荐继续阅读

- Gautier, Khalil, *Direct calculation of minimum set of inertial parameters of serial robots*
- Wensing et al., *Linear Matrix Inequalities for Physically Consistent Inertial Parameter Identification*
- Hwangbo et al., *Control of a Quadrotor With Reinforcement Learning*（可类比理解执行器与模型 gap 处理）

## 关联
- [动力学仿真与动力学标定](./robot-dynamics-simulation-vs-calibration.md)

- [Sim2Real](./sim2real.md)、[关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md)、[关节动力学辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md)、[FloBaRoID](../entities/flobaroid.md)、[PRIME](../entities/prime-system-id.md)

## 一句话记忆

> System Identification 做的是“让模型更像真实机器人”，它是连接控制模型、状态预测和 sim2real 可信度的关键步骤。

# 安全控制（Safe Control）

**首屏导读**：

- **为谁**：要在满足安全约束的前提下控制机器人的人。
- **路径**：Stage 0–4 · 数学基础 → CLF / CBF → CLF + CBF 进 WBC / MPC → 真机分层安全壳；Safe RL 为学习策略的选读分支。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支。

## 按目标选读

<a id="study-guide"></a>

- **起步**　先用[李雅普诺夫稳定性](../wiki/formalizations/lyapunov.md)检查单关节反馈能否让误差收敛，再用[控制障碍函数](../wiki/concepts/control-barrier-function.md)检查关节会不会越界。对位置约束逐次求导，判断力矩最早出现在哪一步。
- **任务选读**　在[关节限位仿真](#lab-d08)中把约束与力矩限幅求交。T3 逐拍核对最小裕量，单列无解、超时和两拍之间越界。训练策略时再读 Stage 3。
- **研究复现**　从固定停机条件走到 [Safe-Stop](../wiki/entities/paper-safe-stop-humanoid.md) 的可停性判断。在同一仿真机型、初态和扰动下，切换策略能否减少跌倒且不增加超距次数？
- **带回主线**　把可行力矩区间交给 [M05](motion-control.md#module-m05)，把保护触发与失败回放交给 [M08](motion-control.md#module-m08)。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>数学基础<br/><em>Lyapunov 稳定性</em>"]
  S1["<b>Stage 1</b><br/>CLF / CBF 基础<br/><em>CBF-QP 实现</em>"]
  S2["<b>Stage 2</b><br/>嵌入 WBC / MPC<br/><em>Safety Filter</em>"]
  S3["<b>Stage 3</b><br/>Safe RL<br/><em>CMDP / Lagrangian</em>"]
  S4["<b>Stage 4</b><br/>真机安全部署<br/><em>分层安全壳 / 安全 FSM</em>"]

  S0 --> S1 --> S2 --> S4
  S2 -. "选读：安全策略训练" .-> S3
  S3 --> S4

  classDef stage fill:#142a3a,stroke:#e67e22,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4 stage
```

## 这条路径怎么用

- 目标读者是有控制理论基础、想加入安全保证的工程师或研究者
- 需要有基础线性代数和微分方程直觉；RL 基础有助于后期阶段
- 每个阶段有前置知识、核心问题、推荐做什么、学完输出什么

**和主路线的关系：**
- 安全控制可以作为 WBC / MPC 的约束或 safety filter；RL 中需区分奖励惩罚、CMDP 约束与运行时过滤器，奖励惩罚本身不给出安全保证
- 如果你做主路线 L4 时希望加上安全保证，看本路线
- 如果你做 RL，先在 Stage 3 明确保证是期望累计代价、概率界还是逐时刻约束；需要不越界时结合 Stage 1–2 的安全层及其适用假设
- 如果你要把策略搬上真机、担心摔机 / 失控 / 故障伤人，看本路线 Stage 4（也可先读，作为上机前的安全底线）

---

## Stage 0 数学基础

### 前置知识
- 线性代数（矩阵、特征值）
- 微分方程基础（稳定性直觉）
- 一点凸优化基础（QP 是什么）

### 核心问题
- Lyapunov 稳定性是什么意思
- Lyapunov 条件何时只保证稳定，何时能推出渐近收敛；负半定导数为何还需不变集等条件

### 推荐读什么
- [Lyapunov 稳定性形式化](../wiki/formalizations/lyapunov.md)
- Khalil, *Nonlinear Systems* — Chapter 4（稳定性定义）

### 推荐做什么
- 选一个一阶或二阶简单系统，手写一个 Lyapunov 函数并验证导数负半定
- 对照 Khalil *Nonlinear Systems* Chapter 4，把稳定性定义和自己的证明对上

### 学完输出什么
- 能手工验证一个简单系统的 Lyapunov 稳定性
- 理解正定函数和负半定导数的含义

---

## Stage 1 CLF / CBF 基础

### 核心问题
- CLF 和 CBF 分别解决什么问题（收敛 vs. 安全边界）
- 两者如何联合放入 QP 优化

### 推荐读什么
- [Control Lyapunov Function](../wiki/formalizations/control-lyapunov-function.md)
- [Control Barrier Function](../wiki/concepts/control-barrier-function.md)
- [CLF vs CBF 对比](../wiki/comparisons/clf-vs-cbf.md)
- Ames et al., *Control Barrier Function based Quadratic Programs* (2017)

### 推荐做什么
- 用 Python + CVXPY 实现一个 CBF-QP，保证 2D 小车不越过边界

### 学完输出什么
- 能解释 CLF 和 CBF 的数学定义和功能区别
- 能写出 CBF-QP 的标准形式

---

## Stage 2 CLF+CBF 在 WBC/MPC 中的应用

<a id="lab-d08"></a>

### 在接入全身控制前，先限制一个关节

从 [M04](motion-control.md#module-m04) 的单关节仿真起步。令 `J q̈ = τ − b q̇`，其中 `J > 0`。上限裕量 `h = q_max − q`，一阶导数只有速度，二阶导数才含力矩，故相对阶为 2。速度指令层的一阶条件不能直接当作力矩约束。结合[高阶控制障碍函数](../wiki/queries/clf-cbf-in-wbc.md)做以下实验。

1. 选正增益 `k₁, k₂`。先检查 `h ≥ 0` 与 `ψ₁ = ḣ + k₁h ≥ 0`。再令 `ψ̇₁ + k₂ψ₁ ≥ 0`，得到 `τ ≤ b q̇ + J[k₁k₂h − (k₁+k₂)q̇]`。对下限取 `h = q − q_min`，得到 `τ ≥ b q̇ − J[k₁k₂h + (k₁+k₂)q̇]`。
2. 将上下界与力矩限幅求交，把名义力矩投影到可行区间。例取 `J=1, b=0, k₁=k₂=4, h上=0.1, q̇=0.3`，上界为 −0.8 N·m。若只能输出 ±0.5 N·m，此时约束无解。记录冲突和初始条件，停止使用名义目标，切换到单独验证的保护逻辑。若没有可行保护动作，终止仿真并记失败。仅裁剪力矩不能保证安全。
3. **T3 验收**　固定初始裕量，扫描正负初速度、采样周期和力矩上限。用更细的积分步检查拍间越界。分别列初始条件不满足、约束无解、求解超时和实际越界，报告最小裕量、回退次数与跟踪误差，交给 [M05](motion-control.md#module-m05) 与 [M08](motion-control.md#module-m08)。

连续时间推导依赖模型和可行性，不能直接证明离散执行安全。研究时在相同扰动、采样和执行器限制下，比较速度层过滤与力矩层高阶约束的越界率及跟踪误差。

### 核心问题
- 如何把 CLF 和 CBF 约束嵌入 WBC 的 QP 层
- Safety filter 和 MPC safety constraint 有什么区别

### 推荐读什么
- [Safety Filter](../wiki/concepts/safety-filter.md)
- [Whole-Body Control](../wiki/concepts/whole-body-control.md)
- [Query：CLF+CBF 在 WBC/MPC 中联合使用](../wiki/queries/clf-cbf-in-wbc.md)
- [Can I Join You?：群体 MPC + CBF 过滤](../wiki/entities/paper-social-force-mpc-cbf-group.md) — 局部碰撞规避与社交队形的受限人形群体实验。
- Zeng et al., *Safety-Critical Model Predictive Control* (2021)

### 推荐做什么
- 在一个简单 locomotion 环境中加入 CBF safety filter，观察对步态的影响

### 学完输出什么
- 一张单关节可行域图、一条不可行回放和过滤前后的力矩记录
- 能识别 WBC 中哪些约束层可以加 CLF/CBF 项

---

## Stage 3 Safe RL

### 核心问题
- Constrained MDP（CMDP）和标准 MDP 的区别
- 如何用 Lagrangian 方法或 barrier 方法训练安全策略

### 推荐读什么
- [Safe RL](../wiki/methods/safe-rl.md)
- [CMDP 形式化](../wiki/formalizations/cmdp.md)
- [安全的真机 RL 微调](../wiki/concepts/safe-real-world-rl-fine-tuning.md)
- [SafeDreamer：安全世界模型强化学习](../wiki/entities/paper-sa-wm-482-safedreamer-safe-reinforcement-learning-with-wor.md) — 将 Dreamer 世界模型与 Lagrangian / OSRP 安全规划约束结合（`PKU-Alignment/SafeDreamer` 基于 Safety-Gymnasium 开源）。
- Garcia & Fernandez, *A Comprehensive Survey on Safe RL* (2015)
- [Reinforcement Learning](../wiki/methods/reinforcement-learning.md)

### 推荐做什么
- 用 Safety Gym（OpenAI）或 safe-control-gym 跑一个 constrained RL 实验

### 学完输出什么
- 能解释 CMDP 的形式化定义
- 能区分 CMDP 的期望累计代价约束、奖励惩罚与逐时刻安全约束，说明各自需要的模型、可行性及部署假设

---

## Stage 4 真机安全部署：分层安全壳

### 前置知识
- Stage 2 的 safety filter；采用学习策略时再补 Stage 3，传统 WBC/MPC 部署不以学完 Safe RL 为前提
- 有一台可上机的策略（RL / WBC 均可），读过 [Sim2Real](../wiki/concepts/sim2real.md) 基本概念

### 核心问题
- 为什么 CBF / Safe RL 的保证不够：模型误差、驱动器报错、总线超时、估计发散都在算法假设之外——**安全必须独立于策略**，分布在算法 / 控制板 / 驱动 / 机械多层
- 硬故障时切到什么安全态：确定性 FSM（看门狗、总线超时 → 阻尼 / 无力矩 / 冻结），以及「无力矩 = 摔倒」的 **fail-passive gap**
- 急停怎样才不摔：先判断当前状态是否还「可停」，再选停止策略或阻尼防摔
- 跌倒不可避免时如何减损；上机前如何逐级验证（SIL → HIL → 吊架 → 渐进测试）

### 推荐读什么
- [Sim2Real 闭环误差分层工程](../wiki/queries/sim2real-closed-loop-engineering.md) — §6「分层安全：独立于策略」
- [Sim2Real 工程 Checklist](../wiki/queries/sim2real-checklist.md) — 阶段 4「真机初次部署」：吊绳 / 急停 / 力矩上限 / 站立先行
- [机器人安全状态机](../wiki/concepts/robot-safety-state-machine.md) 与 [wbc_fsm](../wiki/entities/wbc-fsm.md)（Passive / Loco / WBC 模式切换实例）
- [Fail-Passive Gap](../wiki/entities/paper-fail-passive-gap.md) — ISO 13849 断电即安全 vs 双足主动平衡；外部链可评 PL，机侧反应链评不了
- [全尺寸人形运行时安全与分级力权限](../wiki/entities/paper-runtime-safety-graduated-force-authority.md) — H1-2 实机案例：独立安全限幅或急停直接断力会破坏平衡导致摔倒，论证分级力权限交接边界
- [Safe-Stop](../wiki/entities/paper-safe-stop-humanoid.md) — 急停建模为 reach-avoid，双 stoppability 估计一致才停，否则 damping fallback
- [ResSafe](../wiki/entities/paper-ressafe.md) / [SafeWBC](../wiki/entities/paper-motion-cerebellum-safewbc.md) — 学习型 / CBF 型安全层接在策略或 WBC 输出之后
- [Safety-Conditioned Motion Tracking](../wiki/entities/paper-safety-conditioned-motion-tracking.md) — Amazon FAR/Stanford/UCB/NVIDIA：先学无障碍跟踪，再零初始化引入 10 球最近障碍距离/变化率/梯度观测与概率终止训练 G1 避障，对照经典 CBF 安全滤器（`amazon-far/safe_motion_tracking` 已开源）
- [人形机器人电气开关遥操作](../wiki/entities/paper-humanoid-electrical-switching-runtime-filter.md) — 感知提供场景约束、CBF-QP 检查遥操作指令；用断电台架对照截止时间和保持恢复，不能外推到带电现场。
- [SafeFall](../wiki/entities/paper-hrl-stack-41-safefall.md) 与 [Balance Recovery](../wiki/tasks/balance-recovery.md) — 摔倒预测 + 减损策略，平时 dormant
- [Hardware-in-the-Loop](../wiki/concepts/hardware-in-the-loop.md) / [人形测试流程 L0–L5](../wiki/concepts/humanoid-testing-workflow.md) — 上机前的逐级验证
- **车载分层安全工程对照案例**：[panda](../wiki/entities/commaai-panda.md)（MCU 发送限制）＋ [opendbc](../wiki/entities/commaai-opendbc.md)（车型 CAN 信号与安全规则）＋ [openpilot](../wiki/entities/commaai-openpilot.md)（驾驶模型／控制进程）＋ [msgq](../wiki/entities/commaai-msgq.md)（进程消息总线）。案例仅用于借鉴架构，不等于人形硬件或安全认证
- [SLowRL](../wiki/entities/paper-slowrl-safe-lora-locomotion-sim2real.md) — 真机微调期用 Recovery 安全滤波限制探索（衔接 Stage 3）
- [模型版本管理与 OTA](../wiki/concepts/model-versioning-ota.md) — 仅 Passive / Safe 态允许换权重
- [RL 策略真机调试 Playbook](../wiki/queries/robot-policy-debug-playbook.md)
- [NVIDIA Halos：物理 AI 全栈安全平台](../wiki/entities/nvidia-halos.md) — 贯通计算平台、安全基础软件、仿真验证与系统检查的工业/人形安全体系，公开 Outside-In 原型蓝图（`NVIDIA/halos-outside-in-safety` Apache-2.0，不等同于整机功能安全认证）

### 推荐做什么
- 在仿真里给自己的控制栈加一个 `Init → Passive → Active → Fault → Safe` 状态机，注入总线超时、deadline miss、IMU 失效，检查每种故障在一个控制周期内进入安全态、且不会自动弹回 Active
- 按 [Sim2Real Checklist](../wiki/queries/sim2real-checklist.md) 阶段 4 的顺序做一次上机：吊架保护 + 硬件急停 + 力矩上限 → 站立 ≥ 30 s → 原地踏步 → 极慢速直走
- 对一台人形，写清楚「Safe 态到底是什么」：无力矩 / 阻尼站立 / 跪倒脚本，并说明它在哪些状态下会导致摔倒

### 学完输出什么
- 一张本机的分层安全表：每层（机械 / 驱动 / 控制板 / 算法）的故障源 → 检测 → 安全动作
- 能解释 safety filter（约束正常控制）与安全 FSM（处理硬故障）的分工，以及 fail-passive gap 为什么是人形认证的缺口
- 一份可复用的上机前 checklist

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | Lyapunov 稳定性 | [Lyapunov 稳定性](../wiki/formalizations/lyapunov.md) |
| Stage 1 | CLF / CBF 与 CBF-QP | [Control Barrier Function](../wiki/concepts/control-barrier-function.md) |
| Stage 2 | 嵌入 WBC / MPC | [Safety Filter](../wiki/concepts/safety-filter.md) |
| Stage 3 | Safe RL / CMDP | [Safe RL](../wiki/methods/safe-rl.md) |
| Stage 4 | 真机分层安全 / 安全 FSM / 急停 | [机器人安全状态机](../wiki/concepts/robot-safety-state-machine.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [传统模型控制](depth-classical-control.md) — Safety Filter / CBF 约束嵌进 WBC/MPC
  - [Sim2Real](depth-sim2real.md) — Stage 4 真机安全部署的迁移侧（辨识、DR、上机流程）
  - [RL 运动控制](depth-rl-locomotion.md) — Stage 3 Safe RL 的策略训练侧
  - [接触操作](depth-contact-manipulation.md) — 接触力边界是另一类安全约束
  - [智能体机器人（Agentic Robotics）](depth-agentic-robotics.md) — Stage 3 并发安全门控、Z3 任务安全契约与开放世界在线 CBF 护栏的智能体系统上层接入
  - [双/多机器人协作](depth-multi-robot-collaboration.md) — 多机协同防碰、机间内力限制与团队安全状态机互锁
  - [AI 竞速赛车](depth-car-racing.md) — 赛道边界护栏 CBF 滤波与两车高速超车椭圆包线保护
  - [AI 竞速无人机](depth-drone-racing.md) — 多机穿门互避与失稳接管安全约束
  - [火箭回收控制](depth-rocket-landing.md) — 推力锥/倾角硬约束无损凸化与着陆安全中止域触发对照
- 关联知识页：
  - [Lyapunov 稳定性](../wiki/formalizations/lyapunov.md)
  - [Control Lyapunov Function](../wiki/formalizations/control-lyapunov-function.md)
  - [Control Barrier Function](../wiki/concepts/control-barrier-function.md)
  - [CLF vs CBF 对比](../wiki/comparisons/clf-vs-cbf.md)
  - [Safety Filter](../wiki/concepts/safety-filter.md)
  - [Safe RL](../wiki/methods/safe-rl.md) 与 [CMDP 形式化](../wiki/formalizations/cmdp.md)
  - [Whole-Body Control](../wiki/concepts/whole-body-control.md)
  - [Query：CLF+CBF 在 WBC/MPC 中联合使用](../wiki/queries/clf-cbf-in-wbc.md)
  - [机器人安全状态机](../wiki/concepts/robot-safety-state-machine.md) 与 [Sim2Real 闭环误差分层工程](../wiki/queries/sim2real-closed-loop-engineering.md)
  - [真机安全微调知识链](../wiki/overview/hub-safe-fine-tuning.md)

## 参考来源

- [Lyapunov 稳定性](../wiki/formalizations/lyapunov.md)
- [Control Lyapunov Function](../wiki/formalizations/control-lyapunov-function.md)
- [Control Barrier Function](../wiki/concepts/control-barrier-function.md)
- [CLF vs CBF 对比](../wiki/comparisons/clf-vs-cbf.md)
- Ames et al., *Control Barrier Function based Quadratic Programs* (2017)
- Khalil, *Nonlinear Systems*
- [Sim2Real 闭环误差分层工程](../wiki/queries/sim2real-closed-loop-engineering.md)、[Sim2Real 工程 Checklist](../wiki/queries/sim2real-checklist.md)
- [机器人安全状态机](../wiki/concepts/robot-safety-state-machine.md)、[Fail-Passive Gap（arXiv:2608.02809）](../wiki/entities/paper-fail-passive-gap.md)、[Safe-Stop（arXiv:2609.02358）](../wiki/entities/paper-safe-stop-humanoid.md)

---

type: entity
tags:
  - paper
  - quadruped
  - locomotion
  - multi-gait
  - bio-inspired
  - reinforcement-learning
  - sim2real
  - gait-selection
  - raisim
  - ucl
status: complete
updated: 2026-12-11
doi: "10.1038/s42256-025-01065-z"
arxiv: "2412.09440"
venue: "Nature Machine Intelligence 2025"
code: "https://github.com/ihcr/learning_to_adapt"
related:
  - ../concepts/gait-generation.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
  - ../concepts/state-estimation.md
  - ./quadruped-robot.md
  - ./paper-walk-these-ways-quadruped-mob.md
  - ./paper-e-sds-environment-aware-humanoid-locomotion-rl.md
  - ./legged-gym.md
original:
  - ../../sources/papers/learning_to_adapt_nature_2025.md
  - ../../sources/repos/ihcr_learning_to_adapt.md
sources:
  - ../../sources/papers/learning_to_adapt_nature_2025.md
  - ../../sources/repos/ihcr_learning_to_adapt.md
summary: "Nature MI 2025：分层 DRL 嵌入步态切换（πG）、BGS 步态程序性记忆与 πL 自适应微调，8 步态盲零样本复杂地形部署；CoT/τ%/Wext/接触误差统一选 gait。"
---

# Learning to Adapt：生物启发步态策略与四足 versatile locomotion

**Learning to adapt through bio-inspired gait strategies for versatile quadruped locomotion**（Joseph Humphreys / University of Leeds & Chengxu Zhou / 伦敦大学学院（UCL），*Nature Machine Intelligence* vol. 7, pp. 1141–1153, 2025，DOI [10.1038/s42256-025-01065-z](https://doi.org/10.1038/s42256-025-01065-z)，预印本 [arXiv:2412.09440](https://arxiv.org/abs/2412.09440)）提出 **分层深度强化学习** 四足框架：在 **仅本体感知** 下同时实现 **多步态部署**、**生物力学启发的在线步态切换** 与 **非名义接触态摆腿微调**，并在 **未参与训练的复杂实机地形** 上 **零样本** 验证。

## 一句话定义

**把动物的「选 gait → 调参考 → 改摆腿」拆成 πG + BGS + πL 三层，用 CoT/力矩饱和/外功/接触误差统一驱动步态切换，让单条盲策略在 8 种步态间像哺乳动物一样换档。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DRL | Deep Reinforcement Learning | 本文端到端与分层策略训练范式 |
| BGS | Bio-inspired Gait Scheduler | 输出 βL/βG 的步态参考与过渡调度器 |
| CoT | Cost of Transport | 单位距离能耗，步态切换的能量代理指标 |
| SE | State Estimator | 由 IMU/本体反馈估计 s，供 πL 自适应微调 |
| PD | Proportional–Derivative | 关节位置目标经 PD 生成力矩 τ* |
| IMU | Inertial Measurement Unit | 本体感知核心传感器之一 |
| Sim2Real | Simulation to Real | 训练/部署同构控制栈以提升迁移 |
| RL | Reinforcement Learning | 策略优化总框架 |

## 为什么重要

- **补齐「单步态 DRL」短板：** 多数四足 RL 只部署 **一种 gait**，难以覆盖 Froude 表征 locomotion 中 **速度–步态–稳定性** 的连续切换（动物日常运动约 70–90%）。
- **三要素一次集成：** 现有工作常只覆盖 **多 gait 学习** 或 **参考轨迹** 或 **CPG 切换** 之一；本文 **首次在同一 DRL 栈** 嵌入 **切换策略 + 程序性记忆 + 实时微调**。
- **盲部署仍强适应：** **无外感知** 条件下，πL **仅平地训练** 却在 rough sim 与 **十余类实机地形** 成功；说明 **BGS 参考 + SE 状态闭环** 比单纯增大 DR 更直接地传递 **摆腿可调性**。
- **生物力学 ↔ 机器人互证：** πG^uni 的 **过渡相** 与犬马 **CoT / 地面反力 / 外功 / stride CV** 数据同趋势，为 [Gait Generation](../concepts/gait-generation.md) 的 **指标驱动切换** 提供 Nature 级实证。

## 核心原理

| 模块 | 生物类比 | 关键输入 / 输出与功能 |
|------|----------|-----------------------|
| **πG** | 步态切换策略 | 输入 $\mathbf{o}_G = [\mathbf{s}, \boldsymbol{\beta}_G, \mathbf{v}_B^{\mathrm{cmd}}, \dot{\mathbf{v}}_B^{\mathrm{cmd}}, \Gamma_{t-1}^*] \in \mathbb{R}^{66}$；输出离散步态 **Γ\* ∈ [0,7]**（stand / trot / run / bound / pronk / limp / amble / hop） |
| **BGS** | 小脑程序性记忆 | 由 **s**、Froude 数 $\Omega$ 与 **Γ\*** 用 Raibert 启发式生成 $\boldsymbol{\beta}_L = [\mathbf{c}^{\mathrm{ref}}, \mathbf{p}_x^{\mathrm{ref}}, \mathbf{p}_y^{\mathrm{ref}}, \mathbf{p}_z^{\mathrm{ref}}] \in \mathbb{R}^{16}$ 与 $\boldsymbol{\beta}_G = [\mathbf{c}^{\mathrm{ref}}, \mathbf{p}_z^{\mathrm{ref}}, \Omega_{\mathrm{stab}}, \kappa] \in \mathbb{R}^{10}$，含 **任意步态对过渡参考** |
| **SE + πL** | 中脑执行 + 小脑微调 | SE 由传感向量 $\boldsymbol{\sigma}=[\boldsymbol{\omega}_B, \dot{\mathbf{v}}_B, \mathbf{q}, \dot{\mathbf{q}}, \boldsymbol{\tau}, \mathbf{f}_{\mathrm{grf}}]$ 估计 $\mathbf{s} \in \mathbb{R}^{50}$；πL 输入 $\mathbf{o}_L = [\boldsymbol{\beta}_L, \mathbf{s}, \mathbf{v}_B^{\mathrm{cmd}}] \in \mathbb{R}^{69}$，输出 **q\*** 经 **PD → τ\***，可 **偏离名义摆腿** 应对 off-nominal 接触 |
| **U^cmd** | 速度 + gait 命令 | $[v_x^{\mathrm{cmd}}, v_y^{\mathrm{cmd}}, \omega_z^{\mathrm{cmd}}, \Gamma^*] \in \mathbb{R}^4$ 送入 BGS 与整体控制环 |

**步态分类与过渡动力学（Methods + S1/S5）：**

- **名义步态：** trot（低速）、run（高速）— 日常效率最优区。
- **辅助步态：** bound, pronk, limp, amble, hop — 非名义扰动、rough terrain 与失稳恢复（如实机 **planks / 松散木材** demo）。
- **任意步态对平滑切换：** 过渡持续步态周期数设为 $C = e^{-2\Omega}$（$\Omega \ge 2$ 时近乎瞬时切换至高速步态）；每步过渡进度分辨率 $\delta = 1 + \Omega_{\mathrm{stab}} / \Omega_{\mathrm{stab}}^{\mathrm{next}}$（$\Omega_{\mathrm{stab}} = g/(h f^2)$），使得高 $\Omega_{\mathrm{stab}}$ 低频步态切向低 $\Omega_{\mathrm{stab}}$ 高频步态更迅速，反之更平滑以防失稳。

**πG 统一目标（$\pi_G^{\mathrm{uni}}$）与四项生物力学指标：** 奖励 $r_G = 0.4 r_u + \psi(\mathrm{CoT}) + \psi(\tau_\%) + \psi(c_{\mathrm{avg}}^{\mathrm{err}}) + \psi(W_{\mathrm{ext}})$（其中 $\psi(x) = 1 - \tanh(x^2)$，$r_u = r_{\mathbf{v}^{\mathrm{cmd}}} + r_{\mathrm{stand}} + r_{\mathrm{smooth}}$），联合最小化：

- **$\mathrm{CoT} = \frac{\sum_{i=1}^n \max(\tau_i \dot{q}_i + 0.3\tau_i^2, 0)}{m g |\mathbf{v}_B^{\mathrm{cmd}}|}$** — 单位距离能耗（$|\mathbf{v}_B^{\mathrm{cmd}}|>0$ 时计算，以指令速度代替 SE 速度避免真机漂移）
- **$\tau_\% = \frac{1}{n} \|\boldsymbol{\tau} / \boldsymbol{\tau}_{\lim}\|_1$** — 关节力矩饱和度（代理肌肉骨骼/地面反力且能反映髋关节力矩敏感性）
- **$W_{\mathrm{ext}} = \sum_{i=0}^{t_{\mathrm{gait}}} (\Delta E_{k,i} - \Delta E_{p,i})$** — 外机械功（$\Delta E_{k,i}$ 兼顾前向、侧向与角速度动能）
- **$c_{\mathrm{avg}}^{\mathrm{err}} = |\mathbf{c}^{\mathrm{err}}| / 4$** — 足端接触 schedule 跟踪误差（每步可测，作为长窗 stride CV 的周期性/稳定性实时代理）

单一指标训练的 πG 会出现 **过早切换（仅 CoT）、无过渡相（仅 $\tau_\%$）或过度混 gait（仅 $c^{\mathrm{err}}$）**；**统一指标** 才复现动物 **过渡相** 与多物种数据。πL 奖励 $r_L = -1.5 r_\eta + 15 r_{\mathbf{v}^{\mathrm{cmd}}} - 10 r_f - 5 r_{\mathrm{stab}}$ 协同约束平滑性、速度跟踪、步态参考跟踪与站立防滑。

### 流程总览

```mermaid
flowchart TB
  subgraph cmd [命令与选择]
    vel["速度命令 v_x, v_y, ω_z"]
    piG["步态选择策略 πG"]
    gamma["最优 gait Γ*"]
    vel --> piG
    piG --> gamma
  end
  subgraph memory [步态程序性记忆]
    bgs["Bio-inspired Gait Scheduler"]
    betaL["βL → πL 观测"]
    betaG["βG → πG 观测"]
    gamma --> bgs
    bgs --> betaL
    bgs --> betaG
  end
  subgraph exec [执行与微调]
    se["状态估计器 SE\nIMU + 本体 → s"]
    piL["运动策略 πL"]
    pd["PD → 关节力矩 τ*"]
    robot["四足实机 / RaiSim"]
    betaL --> piL
    se --> piL
    piL --> pd --> robot
  end
  subgraph metrics [生物力学反馈]
    cot["CoT / τ% / Wext / c_err"]
    robot --> cot
    cot --> piG
    betaG --> piG
  end
  se --> bgs
```

## 源码运行时序图

入口：按 `README.md` 用 `colcon build` 编译并 `source install/setup.bash`，在另一终端启动 RaiSim 可视化器（如 `raisimUnity`）后执行 `python3 src/learning_to_adapt/scripts/run_demo.py /configs/loco_bio_gs_unified.yaml <demo_name>`（`<demo_name>` 可选 `sprint` / `sprint_terr` / `stresstest` / `stresstest_terr` / `planks` / `allgaits` / `allgaits_terr`；该仓仅含推理与演示代码及预训练权重，不含 RL 训练脚本）。

```mermaid
sequenceDiagram
  autonumber
  participant Demo as scripts/run_demo.py main
  participant Sim as EngineInterface / RaiSimWrapper
  participant BGS as learning_to_adapt_pywrap GaitScheduler
  participant Obs as ObsManager
  participant PiL as PolicyManager pi_loco
  participant PiG as PolicyManager pi_gs
  participant PD as Robot / JointController

  Demo->>Sim: load_yaml 后构建 RaiSimWrapper、add_robot 与地形
  Demo->>BGS: 创建 UserCommand 与 GaitScheduler 并初始化摆腿轨迹
  Demo->>PiL: 载入 policies/pi_loco/full.pt 与 mean/var 统计量
  Demo->>PiG: 载入 policies/pi_gs/full.pt 与 mean/var 统计量
  loop 每个 0.002s 仿真步
    Demo->>Sim: update_robot_states 读取关节、IMU 与足端接触
    Demo->>BGS: step 依据期望速度与足高计算参考步态数据
    Demo->>Obs: updateAllObs 汇总本体与调度器观测字典
    Obs->>PiL: generateObsArray 生成 69 维观测并调用 get_action
    PiL-->>Demo: 推理并反归一化输出 12 维目标关节角
    opt 每 0.01s 步态选择周期
      Obs->>PiG: generateObsArray 生成 66 维观测并经 Categorical 采样
      PiG-->>BGS: 非过渡期更新 user_cmd.gait_type 切换步态
    end
    Demo->>PD: set_next_action 经 convert_to_torque 计算限幅 PD 力矩
    PD->>Sim: step 执行 setGeneralizedForce 与物理世界积分
  end
  Demo->>Sim: 结束或中断时调用 shutdown 关闭 RaisimServer
```

图依据：`ihcr/learning_to_adapt@2066cbc`（2026-12-07 核对；原 `README.md` 所列子仓库 `ihcr/bio_gait` 当前返回 404，其 C++ 源码已内置于本仓 `src/` 与 `srcpy/`），通读了 `README.md`、`configs/loco_bio_gs_unified.yaml`、`scripts/run_demo.py`、`python/learning_to_adapt/`（`engine_interface.py`、`obs_manager.py`、`policy_manager.py`、`raisim.py`、`robot.py`、`joint_controller_simple_PD.py`、`network_module.py`）、`srcpy/learning_to_adapt/module.cpp` 与 `src/learning_to_adapt/gait_scheduler.cpp`；仓内已附带 `policies/pi_loco` 与 `policies/pi_gs` 权重，本次仅做静态源码核对，未编译 RaiSim 或实际运行 demo。

## 工程实践

- **训练配置与超参数（Methods + Table S3）：** 实验平台为 12-DOF Unitree A1（名义站立高度 $0.31\,\mathrm{m}$，BGS `init_base_pos` 高度 $0.2926\,\mathrm{m}$，腿长 $0.4\,\mathrm{m}$），基于 **RaiSim ≥1.1.6**（240 并行环境，100 Hz 训练频）用 PPO 训练（clip 0.2、batch 400 步、4 epochs、4 mini-batches、GAE $\lambda=0.95$、$\gamma=0.99$、lr $5\times 10^{-4}$、Adam、最小策略 std 0.2）。$\pi_L$ 与 $\pi_G$ 均为 `[512, 256, 128]` MLP，各训练 20,000 iterations（单张 RTX 3090 耗时约 6 h 与 9 h）；$\pi_L$ **仅平地训练**，$\pi_G$ 冻结 $\pi_L^{\mathrm{bio}}$ 后在平地至分形噪声地形上训练。
- **域随机化与底层控制参数（Table S4 + `loco_bio_gs_unified.yaml`）：** 传感噪声仅注入 SE 输入 $\boldsymbol{\sigma}$（$\omega_B, \dot{v}_B \sim 0.015\mathcal{N}(0,1)$、$q \sim 0.005\mathcal{N}(0,1)$、$\dot{q} \sim 0.15\mathcal{N}(0,1)$、$\tau, f_{\mathrm{grf}} \sim \mathcal{N}(0,1)$）；环境随机化覆盖 $\mu_{\mathrm{fric}} \in [0.4, 1.0]$、基座质量偏置 $[-1, 3]\,\mathrm{kg}$、$K_p/K_d$ 缩放 $[0.9, 1.1]$、$v_x^{\mathrm{cmd}} \sim \mathcal{U}(0, 1.5)\,\mathrm{m/s}$、$\omega_z^{\mathrm{cmd}} \sim \mathcal{U}(-1, 1)\,\mathrm{rad/s}$ 与加减速时间 $t_{\mathrm{acc}} \sim \mathcal{U}(0, 0.5)\,\mathrm{s}$。PD 增益 $K_p=25$、$K_d=1$，关节力矩限幅 hip $20\,\mathrm{N\cdot m}$、thigh/calf $55\,\mathrm{N\cdot m}$，Raibert 增益 `raibert_kp=0.03`，足端参考限幅 $x:\,0.3\,\mathrm{m}$、$y:\,0.2\,\mathrm{m}$、$z:\,0.1\,\mathrm{m}$。
- **推理配置与代码细节核对（`run_demo.py` + `gait_scheduler.cpp`）：**
  - 论文正文写 PD 1000 Hz / $\pi_L$ 500 Hz / $\pi_G$ 100 Hz 与双 MLP 使用 LeakyReLU；仓库 `loco_bio_gs_unified.yaml` 中仿真与 $\pi_L$ 步长均为 `0.002s`（500 Hz）、$\pi_G$ 为 `0.01s`（100 Hz），且 `run_demo.py` 构造 `pi_gs` 的 `PolicyManager` 时显式传入 `activation=nn.Tanh`（`pi_loco` 默认 `nn.LeakyReLU`，`action_std=0.8` 叠加名义关节角 `[0, 0.75, -1.5]`）。
  - 8 步态经 `active_gaits = [0, 3, 4, 7, 9, 11, 12, 13]` 映射 C++ `GaitType`（`STAND / TROT / RUN / BOUND / PRONK / LIMP / AMBLE / HOP`）；其中 `Amble` 占空比在论文 Table S2 记为 0.55，在 `gait_scheduler.cpp` 中写为 `0.6250`。$\pi_G$ 经 `Categorical` 采样，且仅在 `trans_flag != 1`（非过渡期）更新步态。
- **开源边界与复现现状：** 官方仓库 [`ihcr/learning_to_adapt`](https://github.com/ihcr/learning_to_adapt) 为 **推理与数据复现包**（含预训练 `full.pt`、`mean.csv`/`var.csv`、7 个仿真 demo 与 `data/`），**未提供 RL 训练脚本**；原 `README.md` 引用的 `ihcr/bio_gait` 独立仓库已 404，对应 C++ 代码已直接随主仓 `src/`、`srcpy/` 发布。

## 实验要点（归纳）

| 设置 | 要点 |
|------|------|
| 仿真 | RaiSim；πL **仅平地** 训练；roughness 分级 $h_{\mathrm{terr}}^0$–$^3$（分形噪声，最高约 20 cm，达基座高度 67%） |
| Locomotion 消融 | **$\pi_L^{\mathrm{bio}}$** 在 rough 上 **全 trial 成功**；平地 $v_{\mathrm{err}}/c_{\mathrm{err}}/\omega_{\mathrm{err}}$ 降约 **15%/21%/10%**；无 $\boldsymbol{\beta}_L$ 或无 SE 基线在高速/高粗糙度 **大量失败** |
| Gait 选择 | **$\pi_G^{\mathrm{uni}}$** 在 demanding 轨迹上 **优于任一固定 gait**；rough 上启用 **bound / hop / limp** 等辅助步态 |
| 动物对照 | 加速 **trot↔run 过渡**、stride frequency 上升；与犬马 **CoT / fgrf / Wext / stride CV** 趋势一致；单指标 $\pi_G$ 无法同时对齐 |
| 实机 | **盲零样本**：木屑、台阶、裂缝、深石、草坡、树根、落叶、松散木材、低摩擦坡、腿部外扰（0.24s pronk → 0.35s limp → 0.6s 恢复 trot）、窄木梁等 |
| 效率（S2） | 平滑低摩擦地面 CoT 相对固定 trot / run **−15% / −24%**；不平整草地 **−18% / −30%** 且防止固定 trot 失稳 |
| 代码 | [ihcr/learning_to_adapt](https://github.com/ihcr/learning_to_adapt)（含内置 `bio_gait` 源码、预训练权重、**7 个 demo** 与 **figure 复现数据**，不含训练脚本） |

## 结论

**这篇工作的真正贡献不是「能跑 8 种步态」，而是把 gait 切换的决策权交给生物力学指标，并用 BGS 参考 + 状态估计让一条盲策略在非名义接触下仍能改摆腿。**

- 三层分工缺一不可：πG 输出 **Γ\* ∈ [0,7]**，BGS 给出 **βL/βG** 与步态对过渡参考，SE + πL 做名义摆腿之外的微调；消融里去掉 **βL** 或 **SE** 都会在高速/高 roughness 大量失败。
- 切换判据必须是复合的：**CoT + τ% + Wext + c_avg^err** 联合优化才复现动物的 **过渡相**，单指标训练会出现过早切换、无过渡相或过度混 gait。
- 泛化机制与「堆 domain randomization」不同：πL **仅平地训练**，靠 BGS 摆腿参考 + πL 微调实现盲零样本迁移到十余类实机地形；草地 CoT 相对固定 trot / run 降 **18% / 30%**。
- 适用边界：**仅本体感知**，在深坑/悬空等需前瞻的任务上有上限；**8 gait** 仍是手工枚举 + BGS 设计；RaiSim 栈与 legged_gym / Isaac 生态不直接互通。
- 与 [Walk These Ways（MoB）](./paper-walk-these-ways-quadruped-mob.md) 的分界在接口语义：后者用连续行为参数 **b** 索引多样解、由上层调参；本页用离散 **Γ\*** + 指标驱动的自主切换，并把辅助步态当作稳定性恢复手段。
- 工程侧推理可复现性较好：[ihcr/learning_to_adapt](https://github.com/ihcr/learning_to_adapt) 已内置 `bio_gait` C++ 源码、预训练权重、demo 与 figure 复现数据（但不含 RL 训练脚本）。

## 局限与风险

- **误区：「多步态 = Walk These Ways 换名」。** [MoB](./paper-walk-these-ways-quadruped-mob.md) 用 **连续行为参数 b** 索引多样解；本文用 **离散 Γ\* + BGS 参考 + πG 生物力学切换**，且强调 **辅助步态恢复** 与 **动物指标对齐**。
- **误区：「盲策略不需要状态估计」。** 消融 $\pi_L^{\mathrm{noSE}}$ 显示 **SE 误差累积** 会拖垮 rough terrain；**$\boldsymbol{\beta}_L$ 与 $\mathbf{s}$ 缺一不可**。
- **误区：「平地训练无法 rough 泛化」。** 本文依赖 **BGS 摆腿参考 + πL 微调**，而非 rough terrain 上重训 πL；与 **纯 DR 堆叠** 是不同机制。
- **技术局限与部署边界：**
  - **Froude-free 能力边界：** 仅依赖本体感知，聚焦 Froude-characterized 节律步态（约占动物日常运动 70–90%），在 **大落差攀爬、深坑、悬空跳跃** 等需前瞻外感知的 Froude-free 任务上有能力上限。
  - **手工步态与启发式先验：** 8 种步态参数（Table S2）及 Raibert 落脚点仍由 BGS 显式构造，难以自动发现未知非周期动作。
  - **工程迁移与开源边界：** 训练与示例依赖闭源 **RaiSim**（与 legged_gym / Isaac 生态不直接互通），且公开仓库仅释放 **推理 demo 与预训练权重**、不含训练脚本。与同作者 [E-SDS](./paper-e-sds-environment-aware-humanoid-locomotion-rl.md) **人形感知奖励** 路线互补而非替代。

## 与其他工作对比

| 维度 | Learning to Adapt | Walk These Ways（MoB） | 单步态 legged_gym RL | CPG / 参考 motion |
|------|-------------------|------------------------|----------------------|-------------------|
| 步态接口 | **Γ\* + BGS β** | **行为参数 b** | 单一涌现 gait | 相位/轨迹驱动 |
| 切换逻辑 | **πG 生物力学指标** | 人类/上层调 **b** | 无 | 规则或振荡器 |
| 感知 | **仅 interoceptive** | 通常盲/低维 | 各异 | 各异 |
| 微调 | **πL(βL, s)** | 策略 **π(a\|c,b)** | 隐式 | 跟踪误差 |
| 实机验证 | **Nature MI 多地形零样本** | MoB 调参泛化 | 依具体工作 | 常限控速/室内 |

## 关联页面

- [分层强化学习](../methods/hierarchical-reinforcement-learning.md) — 用分层决策框架理解高层步态选择与低层自适应执行的分工。
- [Gait Generation（步态生成）](../concepts/gait-generation.md) — CPG / 参数化 / RL 涌现 vs **生物力学切换**
- [Locomotion（移动任务）](../tasks/locomotion.md) — 四足 RL + PD 论文子页索引
- [Sim2Real](../concepts/sim2real.md) — 训练/部署同构与盲迁移
- [State Estimation](../concepts/state-estimation.md) — SE 在 **πL 闭环** 中的作用
- [四足机器人](./quadruped-robot.md) — 形态与平台入口
- [Walk These Ways（MoB）](./paper-walk-these-ways-quadruped-mob.md) — 多样行为参数化对照
- [E-SDS](./paper-e-sds-environment-aware-humanoid-locomotion-rl.md) — 同作者 UCL **感知 + VLM 奖励** 延伸
- [仿生多模态机器人综述（Science Robotics 2026）](./paper-bioinspired-multimodal-robotics.md) — 跨介质多模态 vs 本页单形态多 gait

## 参考来源

- [Learning to Adapt 论文摘录（Nature MI 2025）](../../sources/papers/learning_to_adapt_nature_2025.md)
- [ihcr/learning_to_adapt 代码归档](../../sources/repos/ihcr_learning_to_adapt.md)

## 推荐继续阅读

- 论文全文（Nature MI Open Access）：<https://www.nature.com/articles/s42256-025-01065-z>
- 预印本（arXiv:2412.09440，含公式与附录）：<https://arxiv.org/abs/2412.09440>
- 官方代码与数据：<https://github.com/ihcr/learning_to_adapt>
- Margolis & Agrawal, *Walk These Ways* — [MoB 实体页](./paper-walk-these-ways-quadruped-mob.md)
- Yalcin et al., *E-SDS* — [人形感知 VLM 奖励路线](./paper-e-sds-environment-aware-humanoid-locomotion-rl.md)

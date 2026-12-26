---
type: concept
tags: [sim2real, rl, domain-randomization, deployment]
status: complete
updated: 2026-12-12
related:
  - ../entities/paper-gamma-art-smart.md
  - ../entities/egalahad-sim2real.md
  - ../entities/paper-flatlab.md
  - ../overview/vla-predict-grasp-9-papers-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../entities/ai-engineering-from-scratch.md
  - ./whole-body-control.md
  - ./safe-real-world-rl-fine-tuning.md
  - ./motion-retargeting.md
  - ./whole-body-tracking-pipeline.md
  - ../queries/cross-embodiment-transfer-strategy.md
  - ../comparisons/sonic-vs-beyondmimic-vs-sdamp-vs-heracles.md
  - ../tasks/locomotion.md
  - ../entities/paper-video2door-traversal.md
  - ./system-identification.md
  - ../methods/sim2real-joint-sysid-experiment-design.md
  - ../entities/paper-spd.md
  - ../entities/paper-robot-juggling-athenazero.md
  - ./implicit-explicit-actuator-modeling.md
  - ../methods/actuator-network.md
  - ./privileged-training.md
  - ../overview/humanoid-rl-policy-training-five-modules.md
  - ../entities/genesis-sim.md
  - ../entities/paper-pac-man-perceptive-cbf-rl.md
  - ./data-flywheel.md
  - ../queries/sim2real-gap-reduction.md
  - ../entities/gr00t-visual-sim2real.md
  - ../entities/nvidia-so101-sim2real-lab-workflow.md
  - ../entities/nvidia-getting-started-isaac-lab.md
  - ../entities/nvidia-isaac-lab-spot-locomotion-sim2real.md
  - ../entities/nvidia-isaac-lab-ur10e-industrial-assembly-sim2real.md
  - ../entities/nvidia-physical-ai-learning.md
  - ../entities/sage-sim2real-actuator-gap-estimator.md
  - ../entities/paper-splitadapter-load-aware-loco-manipulation.md
  - ../entities/paper-sony-ai-ace-table-tennis.md
  - ../entities/paper-pace-sim2real-legged-robots.md
  - ../entities/paper-robogauge-moe-quadruped-locomotion.md
  - ../entities/repo-go2-backflip.md
  - ../entities/lift-humanoid.md
  - ./humanoid-parallel-joint-kinematics.md
  - ./processor-in-the-loop-sim2real.md
  - ./hardware-in-the-loop.md
  - ./software-in-the-loop.md
  - ../methods/crisp-real2sim.md
  - ../entities/paper-simfoundry-real2sim-scene-generation.md
  - ../entities/paper-agentic-real2sim.md
  - ../entities/paper-r2s-ego.md
  - ../entities/paper-lucida-r2s.md
  - ../entities/paper-online-mbrl-robot-control.md
  - ../entities/flexion-niantic-nvidia-rgb-sim2real-pipeline.md
  - ../entities/paper-slowrl-safe-lora-locomotion-sim2real.md
  - ../entities/paper-bet4sim2real.md
  - ../entities/paper-fada-humanoid.md
  - ../entities/paper-bam-extended-friction-servo-actuators.md
  - ../entities/paper-tacrefinenet-tactile-grasp-refinement.md
  - ../entities/paper-cref.md
  - ../entities/paper-ladderman-humanoid-perceptive-ladder-climbing.md
  - ../entities/paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md
  - ../entities/paper-rma-rapid-motor-adaptation.md
  - ../entities/paper-grid-general-robot-intelligence-development.md
  - ../overview/multirotor-simulation-planning-control-stack.md
  - ../entities/paper-rl-vs-gc.md
  - ../comparisons/rl-vs-geometric-control.md
  - ../entities/open-duck-mini.md
  - ../entities/physx-omni.md
  - ../entities/paper-sru-spatially-enhanced-recurrent-memory.md
  - ../entities/sru-odin.md
  - ../entities/paper-icrowdnav.md
  - ../entities/paper-actuator-constrained-rl-high-speed-quadruped-locomotion.md
  - ../entities/paper-da-nav.md
  - ../entities/paper-arcadia.md
  - ../entities/paper-zonda.md
  - ../entities/paper-mujica-wheel-legged-multi-skill.md
  - ../entities/paper-aware-wheeled-legged-reflexive-evasion.md
  - ../entities/paper-legged-robots-advances-challenges.md
  - ../entities/paper-sa-2510-20808-the-reality-gap-in-robotics-challenges-solutions.md
  - ../queries/sim2real-closed-loop-engineering.md
  - ../queries/rl-sim2real-deployment-conditions.md
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../entities/awesome-real2sim2real.md
  - ../entities/axis-composable-capability-library.md
  - ../entities/axis-robotics.md
  - ../entities/paper-humanoidvln.md
  - ../entities/cosmos-transfer.md
  - ../entities/cosmos-cookbook.md
original:
  - ../../sources/sites/guanya-shi-agentic-sim2real-2026-12-02.md
  - ../../sources/papers/sim2real_survey_zhao_reading_arxiv_2009_13303.md
  - ../../sources/papers/domain_randomization_tobin_reading_arxiv_1703_06907.md
summary: "Sim2Real 关注如何把仿真中学到的策略稳定迁移到真实机器人，是机器人学习落地的核心鸿沟。"
sources:
  - ../../sources/sites/guanya-shi-agentic-sim2real-2026-12-02.md
  - ../../sources/repos/egalahad-sim2real.md
  - ../../sources/sites/egalahad-sim2real-docs.md
  - ../../sources/sites/egalahad-sim2real-leaderboard.md
  - ../../sources/papers/agile_arxiv_2603_20147.md
  - ../../sources/papers/physx_omni_arxiv_2605_21572.md
  - ../../sources/courses/isaac_lab_implicit_explicit_actuators.md
  - ../../sources/courses/nvidia_getting_started_isaac_lab.md
  - ../../sources/papers/da_nav_arxiv_2607_11638.md
  - ../../sources/papers/arcadia_arxiv_2512_00076.md
  - ../../sources/papers/zonda_arxiv_2607_21025.md
  - ../../sources/papers/agentic_real2sim_arxiv_2607_19190.md
  - ../../sources/papers/r2s_ego_arxiv_2608_06827.md
  - ../../sources/papers/lucida_r2s_arxiv_2608_30821.md
  - ../../sources/papers/online_mbrl_robot_control_arxiv_2510_18518.md
  - ../../sources/papers/aware_arxiv_2604_23761.md
  - ../../sources/blogs/wechat_shenlan_sim2real_sysid_to_adaptation.md
  - ../../sources/blogs/wechat_shenlan_rl_sim2real_deployment_2026-09-18.md
  - ../../sources/blogs/nvidia_isaac_lab_spot_locomotion_sim2real.md
  - ../../sources/blogs/nvidia_isaac_lab_ur10e_industrial_assembly_sim2real.md
  - ../../sources/papers/legged_robots_advances_challenges_scirobotics_2026.md
  - ../../sources/papers/reality_gap_robotics_arxiv_2510_20808.md
  - ../../sources/repos/awesome-real2sim2real.md
  - ../../sources/papers/humanoidvln_arxiv_2608_12860.md
  - ../../sources/papers/cref_arxiv_2603_29452.md
  - ../../sources/papers/leveling_playing_field_rl_vs_gc_arxiv_2506_17832.md
---

# Sim2Real

**Sim2Real**（仿真到现实迁移）：在仿真环境训练控制策略，然后部署到真实机器人上。

## 一句话定义

在仿真里学会，在现实中生效。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真训练策略迁移到真机部署 |
| Sim2Sim | Simulation to Simulation | 上真机前把策略换到另一仿真器（如 Isaac Gym → MuJoCo）回放，暴露对单一物理引擎的过拟合 |
| DR | Domain Randomization | 随机化仿真物理参数以提升跨域鲁棒性 |
| RMA | Rapid Motor Adaptation | 特权信息 Teacher–Student，从历史轨迹隐式估计环境参数 |
| SysID | System Identification | 标定真机动力学/摩擦等，缩小仿真–现实差距 |
| SOP | Standard Operating Procedure | 渐进式真机验证流程（吊架→空转→落地） |
| URDF | Unified Robot Description Format | 机器人运动学与惯性描述，迁移前须与真机对齐 |

## 为什么重要

- 真实机器人训练成本高、速度慢、容易损坏
- 仿真可以并行加速、任意重置、无硬件损耗
- 但仿真和现实有 domain gap，必须解决迁移问题
- **结构化总览：** [Reality Gap in Robotics 综述（Annual Review 2026）](../entities/paper-sa-2510-20808-the-reality-gap-in-robotics-challenges-solutions.md) 按 gap 来源与 Reduce/Overcome 方法族梳理文献与实践 recipe

## Sim2Real 工程流程总览

```mermaid
flowchart TD
  R[可选 Real2Sim<br/>CRISP 等：视频 → 可仿真资产]
  A[资产与模型准备<br/>URDF/MJCF · 初值 SysID · 生成式资产验收]
  T[仿真训练<br/>DR / Curriculum / 特权·RMA 等融入本阶段]
  G[刻画 Domain Gap<br/>动力学 · 执行器 · 传感器 · 延迟 · 视觉 · 固件路径<br/>含 SAGE 等执行器 gap 画像]
  M[闭环补齐<br/>PACE/BAM/ActuatorNet · 处理器在环 · 域适应 · 中间件对齐]
  P[仿真回归与压力测试<br/>含可选 real-to-sim 评测]
  V[渐进式真机 SOP<br/>吊架 → 空转 → 落地]
  D[部署与监控]
  O[可选安全真机收尾<br/>LoRA + Recovery 等]

  R -.-> A
  A --> T --> G --> M --> P --> V --> D --> O
```

## 部署运行时与跨代码库评测实例

[EGalahad/sim2real](../entities/egalahad-sim2real.md) 是一套面向 Unitree G1 的工程化 sim2sim/sim2real 栈：策略推理 runtime 与 MuJoCo 或真机 I/O backend 解耦，并配套 Pico/XR 动作输入和跨代码库动作跟踪 leaderboard。排行榜将 15 个版本条目映射为 10 个唯一项目节点；详细数据集、评测口径与节点映射见 [项目页](../entities/egalahad-sim2real.md)。迁移外部 ONNX 策略仍要验证 observation/history、关节顺序、增益与动作缩放，不能把“模型可加载”当成已完成真机迁移。

## 核心问题：Domain Gap

仿真和现实的主要差异：

- **物理参数差异**：质量、摩擦力、延迟等参数不准
- **传感器差异**：相机噪声、IMU 漂移、触觉反馈
- **动作执行差异**：电机响应延迟、控制频率限制
- **嵌入式与通信差异**：CAN/以太网抖动、线程错过周期、驱动协议路径与仿真「瞬时读写」不一致（见 [处理器在环 Sim2Real](./processor-in-the-loop-sim2real.md)）
- **视觉差异**：纹理、光照、背景

## 主要方法

Sim2Real 应对 domain gap 的路线可按 **仿真端随机化（DR）**、**分布对齐（SysID / Domain Adaptation）**、**真机微调（Privileged / RMA）** 三大类组合使用。横向对比、选型决策树与代表工作见 **[Sim2Real 方法横向对比](../comparisons/sim2real-approaches.md)**；各子题深挖入口：

| 路线 | 站内入口 |
|------|----------|
| 域随机化 | [Domain Randomization](./domain-randomization.md) |
| 系统辨识 | [System Identification](./system-identification.md) · [关节动力学辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md) |
| 领域自适应（视觉等） | 见 [Sim2Real 方法对比](../comparisons/sim2real-approaches.md) § Domain Adaptation |
| 特权 / Teacher–Student | [Privileged Training](./privileged-training.md) |
| 在线适应（RMA） | [RMA 论文实体](../entities/paper-rma-rapid-motor-adaptation.md) |
| 课程学习 | 见 [Locomotion](../tasks/locomotion.md) 训练管线 |

以下三项偏 **工程落地**，在对比页中不展开：

### Sim2Real SOP（标准作业程序）

作为入门导航，[Xbotics-Embodied-Guide](../entities/xbotics-embodied-guide.md) 提供 Sim2Real 学习路线索引，**但上游并未提供完整可执行的部署 SOP**。以下结合本库的系统辨识、域随机化与部署资料，整理可按平台核对的工程检查项：
- **前置阶段**：精确的 URDF 建模与动力学参数初步对齐；若场景物体来自 **生成式 sim-ready 管线**（如 [PhysX-Omni](../entities/physx-omni.md) 导出的 URDF/XML），须单独验收 **惯性、碰撞盒与关节轴** 是否与目标仿真器一致，不宜默认「生成即可用」。
- **仿真验证**：在 [isaac-gym-isaac-lab](../entities/isaac-gym-isaac-lab.md) 或 [genesis-sim](../entities/genesis-sim.md) 中完成基础策略训练，并通过域随机化覆盖物理参数偏差。软件栈集成可先走 [SIL](./software-in-the-loop.md)，目标硬件就绪后走 [HIL](./hardware-in-the-loop.md) 台架。
- **评测基础设施**：产业侧亦将可信仿真用于 **real-to-sim 闭环排序**（训练仍主要来自真机），见 [仿真评测基础设施](simulation-evaluation-infrastructure.md) 与 [Genesis World 1.0](../entities/genesis-world-10.md)。
- **中间件对齐**：统一仿真与真机的控制频率（如 50Hz 策略 + 200Hz 关节 PD）与动作/状态归一化标准。
- **实物测试**：采用“吊架测试 -> 空转测试 -> 落地测试”的渐进式 SOP。

### 高保真执行器对齐（Actuator Alignment）

**Implicit vs Explicit 执行器模型：** 在 Isaac Lab / mjlab 等栈中，**implicit** 由物理引擎内部积分 PD 并算力矩，训练常更稳；**explicit** 由用户侧模型（理想 PD、DC 电机、[Actuator Network](../methods/actuator-network.md) 等）先算 $\tau$ 再写入仿真，更贴近真机饱和与延迟，但数值更挑参。官方文档明确：**implicit 上训练的策略换到 explicit 模型不一定直接迁移**；不稳定时可增大 [Armature](./armature-modeling.md)。详见 [Implicit / Explicit 执行器建模](./implicit-explicit-actuator-modeling.md)。

**解析摩擦扩展（舵机 / 伺服）：** [BAM](../entities/paper-bam-extended-friction-servo-actuators.md)（ICRA 2025，[Rhoban/bam](https://github.com/Rhoban/bam)）在 MuJoCo 等默认 Coulomb–Viscous 之外，用 **M1–M6 可辨识摩擦上界**（Stribeck、负载相关、谐波二次项）与摆锤台架 **[CMA-ES](../methods/cma-es.md)** 标定，在 Dynamixel / eRob 2R 臂上可将轨迹 MAE 降至约一半——尤其适合 **RL 低 PD 增益** 下执行器滞后明显的场景；与 [Actuator Network](../methods/actuator-network.md)（数据驱动）及 [SAGE](../entities/sage-sim2real-actuator-gap-estimator.md)（gap 度量）可组合使用。

根据 [zest](../methods/zest.md) 的实践，缩小动力学差距的关键在于精确处理闭链执行器（如膝盖、脚踝）的物理特性。通过基于电枢（Armature）分析值的增益选择程序，可以在不使用反馈补偿器的情况下，实现高动态动作的零样本迁移。机构层闭链几何、驱动—关节力映射与「训练用开环树 / 真机串并联」落差，可对照 [人形机器人并联关节解算](./humanoid-parallel-joint-kinematics.md)（含 LiPS、Kinematic Actuation Models 等文献锚点）。

### 处理器在环（固件 + 外设路径）

当失效主要来自 **固件调度、总线语义与传感器融合实现** 而非刚体参数本身时，可在仿真中运行**未改动的生产固件**，并用 I2C/CAN 等外设仿真注入寄存器级数据流与请求–响应抖动，使 RL 策略与底层栈在同一闭环里被联合测试。工程动机与管线拆分见 [处理器在环 Sim2Real](./processor-in-the-loop-sim2real.md)。

### 从在线求解到开发期搜索：Agentic Sim2Real

石冠亚在 [2025 年演讲](https://opendrivelab.github.io/CVPR2025/Guangya_Shi_From_Sim2Real_1.0_to_4.0_for_Humanoid_Whole-Body_Control.pdf) 及 [2026 年补充原帖](https://x.com/GuanyaShi/status/2127958681845113319) 提出一个读法：比较**主要计算发生在什么时候**，而不是把编号当作标准或性能排名。旧演讲把 4.0 描述为改进模型、离线训练与在线推理的组合；新帖的配图把 Agentic Sim2Real 放到了 4.0。

| 路线 | 主要计算与数据流 |
|---|---|
| 1.0／1.5：在线 MPC | 用降阶或全阶模型在部署时滚动求解；模型、状态估计和实时预算限制每次求解。 |
| 2.0：仿真强化学习 | 在训练时搜索大量状态与动作，将结果摊销为部署时快速推理的策略。 |
| 3.0：Real2Sim 与结构化强化学习 | 用真机数据校准仿真、补偿模型误差，再将任务结构或物理先验引入策略训练。 |
| 4.0（新帖）：Agentic Sim2Real | [Cléo](../entities/cleo-robot-dev-agent.md) 让智能体在开发时建仿真、设计教师和补数据，将搜索成果交给学生策略；真机回放可反馈到下一轮开发，高频动作不必等开发智能体在线推理。 |

按这条线做工程评估时，应分别记录离线开发预算、真机回合延迟和失败后是否需要重新开发。“自上而下”指用开发目标驱动技能设计，不排斥用行为克隆训练学生，也不同于让通用智能体逐步遥控硬件。


从训练全链路理解这些分工，可参见[仿真为何重新成为机器人训练场](../overview/embodied-epoch-simulation-comeback.md)，其中另区分建场、物理保真、反馈和吞吐量。

## 常见误区

- **以为仿真越逼真越好**：太精确的仿真不一定更好，domain randomization 可能更 robust
- **忽略动作延迟**：仿真中动作瞬时执行，现实中有延迟
- **只看 reward 不看安全性**：sim2real 部署初期容易损坏硬件
- **把 Sim2Real 当成训完之后的独立步骤**：辨识、训练、部署因此彼此割裂；正确读法是从 [SysID](./system-identification.md) 启动、经 DR/课程与部署前馈/在线适应、再在运行中持续校准的闭环——见 [闭环误差分层工程](../queries/sim2real-closed-loop-engineering.md)
- **部署后自生成真机数据共训（Grounded RSI 叙事）：** [Axis 可组合能力库](../entities/axis-composable-capability-library.md) 报告 sim 主数据 + 部署策略自主采集 **少量成功 rollout** 与仿真 **co-training**，真机成功率约 **22%→52%**；读作 **Sim2Real 从一次性迁移到自改进环** 的产业实例，证据为官方博客、**待独立复现**。
- **一失败就盲目扩大 DR**：应先分解可建模参数 / 难建模动态 / 观测误差 / 时变工况，再分流到校准、随机化或适应，避免策略过度保守

## 在人形机器人中的应用

人形机器人 sim2real 的特殊挑战：

- 高维状态空间（30+ 自由度）
- 接触力难以精确建模
- 视觉感知差异大
- 足式接触的不确定性

典型 pipeline：

```
仿真训练 → 域随机化 → 零样本迁移 → 真实机器人部署 → 在线微调（可选）
```

### 在「映射 → 训练 → 迁移」三段流水线中的位置

人形动作落地的整条链是「**映射 → 训练 → 迁移**」三段：[重定向流水线](./motion-retargeting.md) 把人体参考映射成物理可执行参考（**映射**），[WBT 流水线](./whole-body-tracking-pipeline.md) 把这些参考当训练数据学出全身跟踪策略（**训练**），[跨具身策略迁移](../queries/cross-embodiment-transfer-strategy.md) 再把策略搬到新机体（**迁移**）。Sim2Real **横切训练与迁移两段**：它既决定阶段 ② 训练出的策略能否零样本上真机，也决定阶段 ③ 换机体后是否需要重新跨越 domain gap。本页的 RMA / 域随机化 / 执行器对齐 / 安全 LoRA 收尾正是这条链「从仿真策略到真机可执行」的关键工程手段——其中 [SLowRL](../entities/paper-slowrl-safe-lora-locomotion-sim2real.md) 式「冻结策略 + rank-1 LoRA + 安全壳」尤其契合**跨具身迁移后**的真机收尾。不同 WBT 方法（[SONIC / BeyondMimic / SD-AMP / Heracles 对比](../comparisons/sonic-vs-beyondmimic-vs-sdamp-vs-heracles.md)）在「仿真训练 vs 真机微调」的比重上各有取舍。

> 部署后的真机在线适配自成一段窄口议题（低秩残差 / 生成兜底 / CBF 安全壳三条路径），单列于 [真机安全 RL 微调](./safe-real-world-rl-fine-tuning.md)。

- **执行器残差与接触对齐（人形）：** [Contact-UAN](../entities/paper-contact-uan.md) 先从本体感知估计接触一致的仿真重置状态，再以约 6.5 分钟 G1 行走数据学习执行器残差；冻结 UAN 后训练多种任务策略，部署时仅运行下游策略。适合补充「域随机化覆盖不足、显式辨识难建模」的执行器 gap 路线，复现需自采 G1 数据。
- **安全、参数高效的真机微调（四足）：** [SLowRL](../entities/paper-slowrl-safe-lora-locomotion-sim2real.md)（arXiv:2603.17092）在 **冻结仿真策略** 上只训 **rank-1 LoRA**，并用 **Recovery Policy + Safety Filter** 约束真机探索；Unitree Go2 jump/trot 上相对全参 PPO 微调约 **46.5%** 墙钟缩短、训练期摔倒近零，适合讨论「**不全参、不盲探索**」的 sim2real 收尾阶段。
- **训练期电机包络约束（轮足零样本）：** [MUJICA](../entities/paper-mujica-wheel-legged-multi-skill.md)（arXiv:2605.13058）将 **DC 电机速度–扭矩硬约束** 写入 **P3O**，把仿真违规从 **>90%** 压到 **<3.5%**，支撑 Go2-W **高台攀爬** 等极限机动零样本上真机而不触发过流保护——适合讨论「**约束即 sim2real 安全层**」而非仅域随机化。
- **轮足高动态避障 + DR（动捕状态）：** [AWARE](../entities/paper-aware-wheeled-legged-reflexive-evasion.md)（arXiv:2604.23761）在 Isaac Lab 用 TABLE II 式域随机化（质量/惯量/摩擦/执行器增益/外扰等）支撑 **M20** 真机反射规避；真机 ASR **≈59%** 显著低于仿真，作者归因硬件上限与残余 gap——适合对照「**DR 必要但不足以抹平极限机动**」。
- **空中跟踪对照（仿真代理）：** [RL vs GC](../entities/paper-rl-vs-gc.md) 在同一质量/惯量/推重比 DR 下重优化 PPO 与 \(SE(3)\) 几何控制：RL 退化明显更小；刚体上训的 RL 迁到一阶电机动力学会垮，必须在匹配执行器的仿真里重训。评测仍是仿真，不能当四旋翼真机数字。
- **训练期 MOR 约束（四足高速奔跑）：** [执行器约束 RL（arXiv:2312.17507）](../entities/paper-actuator-constrained-rl-high-speed-quadruped-locomotion.md) 将 **电机扭矩–转速工作区（MOR）** 经减速器矩阵写入 RaiSim 训练闭环；无约束策略仿真可达 **6.5 m/s** 但 **5 m/s 实机摔倒**，有约束策略高速段 **sim–real reward gap** 不再恶化——与 MUJICA 同属「**规格书包络进训练**」路线，平台为 KAIST Hound。
- **补充参照（学习式管线）：** [LIFT](../entities/lift-humanoid.md) 将「预训练期高随机性探索」与「微调期真机侧确定性动作」拆开，并把随机探索主要约束在 **物理知情世界模型** 的 rollout 中，用于讨论 **安全–样本效率** 折中；其站点亦给出 **预训练任务设计不当 → 零样本 sim2real 失败**、再靠短时段实机数据恢复的案例叙事。
- **补充参照（低成本双足 / 舵机）：** [Open Duck Mini](../entities/open-duck-mini.md) 在 **Feetech 舵机 + BAM 电机辨识 + MuJoCo Playground** 管线上公开 sim2real 行走；强调 MJCF 执行器参数与真机一致、模仿奖励与参考运动分仓迭代，机载部署在 Pi Zero 2W（见 [Open Duck Mini Runtime](../entities/open-duck-mini-runtime.md)）。
- **补充参照（无地图导航 · 合成深度预训练）：** [SRU](../entities/paper-sru-spatially-enhanced-recurrent-memory.md)（IJRR 2025，ETH RSL）在 **TartanAir 等 10 万+ 合成深度** 上预训练 RegNet+FPN 编码器，并配合 **并行深度噪声增强**，使 **单目前向深度 + 循环 SRU 记忆** 的策略在 **B2W** 上 **零样本** 部署办公室/森林等场景（70 m+ 目标）；工程移植见 [SRU-Odin](../entities/sru-odin.md)（Go2 + Odin1，ONNX + ROS1）。
- **补充参照（视觉人群导航 · BEV+姿态意图）：** [iCrowdNav](../entities/paper-icrowdnav.md)（arXiv:2606.26047，RA-L 2026）在 Isaac Sim **SocNav-Gym** 用 **时空 BEV + I²Former（3D 姿态意图）** 训 PPO，再 **零样本** 部署 Clearpath Dingo（健身房/地铁站/商场，板载 RTX 2060 ~15 Hz）；强调 **冻结预训练视觉骨干** 与简单奖励，而非手调 proxemics——与 SRU 的「长程空间记忆」互补（截至 2026-07-28 官方代码待发布）。
- **补充参照（城市户外 VLN · CARLA→足式/人形）：** [DA-Nav](../entities/paper-da-nav.md)（arXiv:2607.11638）在 CARLA 训 **方向感知 + CoT 恢复** 策略后，**无真机微调** 迁移 Unitree Go2 与乐聚 Kuavo-V，报告公里级户外闭环；强调 **图像平面离散 grounding** 与 recovery 数据，而非仅动力学域随机化——与 SRU 的「合成深度→坐标目标」路线互补（截至入库日方法未开源）。
- **补充参照（室内人形 VLN · 3DGS 重建场景）：** [HumanoidVLN](../entities/paper-humanoidvln.md) 用 DualVLN + G1 在两场景 20 条配对 episode 上报告仿真 vs 真机 NE **r=0.935**、nDTW 0.782；这是 **重建场景保难度** 的试点，不是策略零样本泛化证明（待开源）。
- **轮腿双足低层 RL 栈：** [tita_rl](../entities/tita-rl.md) 走 Isaac Gym → ONNX → TensorRT → Webots/真机；[lab.flamingo](../entities/isaac-rl-two-wheel-legged-bot.md) 宣称 Isaac Lab 零样本；[wheel_legged_genesis](../entities/wheel-legged-genesis.md) 停在 MuJoCo sim2sim。形态见 [轮腿双足](./wheel-legged-biped.md)。
- **补充参照（室内 ObjectNav · Habitat→轮腿双足）：** [ZONDA](../entities/paper-zonda.md)（arXiv:2607.21025）在 [Habitat-Sim](../entities/habitat-sim.md) 离散动作空间评测后，真机用 **同一非平台参数 + MPPI 连续跟踪** 部署 Direct Drive Tech TITA；迁移重点在 \(H_{\text{agent}}\) / 膨胀半径与离板 VLM，而非重训低层 RL（截至入库日方法未开源）。低层运控复现另见 [tita_rl](../entities/tita-rl.md)。
- **补充参照（人形 · Planner–IDM 少样本适应）：** [FADA](../entities/paper-fada-humanoid.md)（arXiv:2606.28476v2 / CoRL 2026，CMU，已开源 [LeCAR-Lab/FADA](https://github.com/LeCAR-Lab/FADA)）把策略分解为 **规划器 + 逆动力学模型（IDM）**：源域 oracle+DAgger 训练后，部署 **冻结 planner**、仅用约 **2 分钟** 目标域 rollout 的观测–动作对 **LoRA 微调 IDM** 对齐动力学；G1/T1 真机高精度全身任务成功率 **20%→90%**（T1 载重 20 kg 存活率 0.94，30 kg 极短跌倒片段下仍受限），无需目标 reward 或仿真重标定——适合讨论「**只改执行映射、不改任务意图**」的 few-shot sim2real。
- **补充参照（人形 loco-manip · 冻结策略适配）：** [SplitAdapter](../entities/paper-splitadapter-load-aware-loco-manipulation.md)（arXiv:2606.03297）在 **冻结 AMP 搬箱策略** 上学习 **物体/负载** 与 **动力学** 双分支历史适配（分裂世界模型 + GRL + 分层 FiLM），针对 **载荷与搬放高度变化** 与 **sim–real 动力学差** 的耦合；MuJoCo sim-to-sim 与 **Unitree G1 零样本** 重载（6 kg）全流程成功率显著提升，可与 RMA 式「单 latent 外参估计」对照阅读。
- **补充参照（竞技乒乓球 · 非对称 SAC）：** [Sony AI Ace](../entities/paper-sony-ai-ace-table-tennis.md)（Nature 2026）在仿真 **单拍 SAC** 训多技能回球：critic 见真值球态、actor 仅见 **噪声传感历史**，经 **FAOC/MPC** 安全层 **零样本** 上真机并在 ITTF 规则下 **3/5 胜 elite**；开源仅 **match CSV + 伪代码**（部分开源）。

### Real2Sim：从视频构造可仿真资产

讨论 Sim2Real 时常隐含「仿真里已有合理关卡与参考运动」；人形上下文技能还要解决如何把**单目视频**变成**接触动力学可信**的仿真资产。[CRISP](../methods/crisp-real2sim.md)（ICLR 2026）用**凸平面场景原语 + 人–场景接触补全 + RL 人形闭环**把视频推向可 rollout 的 Real2Sim，并与 VideoMimic 等管线在几何—控制接口上形成对照（见项目页交互对比区）。

**多视图摄影测量上游：** [Meshroom](../entities/meshroom.md)（AliceVision，MPL-2.0 **已开源**）用节点图编排 **SfM/MVS → 带纹理 mesh / 相机位姿**，并可经 [MrGSplat](https://github.com/meshroomHub/mrGSplat) 插件继续产出 **3DGS**——常与 [GS-Playground](../entities/gs-playground.md)、[Spark](../entities/spark-3dgs-renderer.md) 等下游组成「照片 → 几何/外观 → 仿真/浏览」链，与 CRISP 等 **单目视频** 路线在输入与几何表达上互补。

**操作场景与策略闭环：** [SimFoundry](../entities/paper-simfoundry-real2sim-scene-generation.md)（arXiv:2606.28276，NVIDIA GEAR，[NVlabs/SimFoundry](https://github.com/NVlabs/SimFoundry) **部分开源**）从**单段真机视频**模块化重建 **sim-ready 数字孪生**，并自动生成 **object/scene/task digital cousins**；同一环境支撑 **real-to-sim 策略评测**（均值 Pearson **0.911**）与 **sim-to-real 演示训练**（DROID / YAM，含多步、铰接与双手任务）。开源默认导出 OmniGibson 场景；论文级 VLA 训练/评测协议未随仓。

**Episode 级 agentic 转换：** [Agentic Real2Sim](../entities/paper-agentic-real2sim.md)（arXiv:2607.19190）用 **可替换 VLM 后端**编排视觉/物性/场景/仿真内修复，把 **DROID 交互 episode** 转为 **可回放 MuJoCo 孪生**（并演示可变形/人形适配器）；评测主线是 **回放成功** 而非策略 Pearson，代码截至入库日 **coming soon**。

**人形 loco-manip · V2V counterfactual 扩数据：** [PRISM Real2Sim2Real](../entities/paper-prism-real2sim2real.md)（arXiv:2609.38172，CoRL 2026）用 **SeedDance V2V** 把 4 条真人搬箱 seed 扩成 **256** 条 counterfactual 交互，经 **接触锚定 Real2Sim（CRISP 扩展）+ 重定向** 训 **G1 深度+摇杆** 统一 pick–carry–drop，**无真机微调**；项目页 Code 链截至入库日 **404 待公开**。

**稀疏捕获行为范围 ego 细化：** [R2S-EGO](../entities/paper-r2s-ego.md)（arXiv:2608.06827，XPENG Robotics × PolyU）针对 **人类稀疏采集 vs 机器人 ego 消费** 的 support gap，用 **robot proxy（可执行查询/赤字）+ geometry proxy（结构条件/碰撞面）** 做固定预算生成并同化进 3DGS；六视角外观 **19.062** dB PSNR，真机 G1 坐姿相对 GaussGym **10%→82.5%**（同 SONIC 栈）；截至入库日 **未开源**。

**组合式室内物体场景：** [Lucida](../entities/paper-lucida-r2s.md)（arXiv:2608.30821，ByteDance Seed × PKU × ZJU）把带位姿室内 RGB(-D) 写成 **可编辑物体资产 + 9-DoF 布置 + 场景图**：Parse 只收多视角证据、Generate 做 amodal 补全、**GizmoAct** 在 3D 编辑器 GUI 上闭环对齐。R2S-Scene 场景 F-Score **0.924**（SAM 3D 0.794）；评测是几何对齐而非策略 Pearson。截至入库日 **未开源**。

**旁路：难仿真平台直接 on-robot MBRL：** [Online MBRL via Online Optimization](../entities/paper-online-mbrl-robot-control.md)（arXiv:2510.18518，ETH×MPI-IS×EPFL）对液压挖掘机臂 / 缆驱软臂 **跳过 sim-to-real**，用真机缓冲学动力学并在真实轨迹上做一阶策略更新；HEAP 约 **2.5 h** 达 **2.7 cm** 跟踪。读法是「仿真不可用或不值得」时的对照路线，而非否定 DR/RMA；截至入库日 **确认未开源**。

**场地专用 RGB 导航（产业管线）：** [Flexion × Niantic Spatial × NVIDIA RGB Sim2Real 管线](../entities/flexion-niantic-nvidia-rgb-sim2real-pipeline.md)（2026-07）用 **360° 扫描 → 3DGS+对齐碰撞 mesh 的 NuRec USDZ → Isaac Lab 大规模 RL** 训练 **纯 RGB 局部导航**，在两家办公室重建中仿真成功率 **达到或超过深度基线**（97.8% vs 93.8% / 75.0% vs 70.9%），并 **零样本** 部署真机——把「无纹理合成场景 + 深度」惯例推进到 **语义可见、部署点绑定** 的 RGB 策略，与 [LEGS](../entities/paper-legs-embodied-gaussian-splatting-vla.md)（3DGS 缩小 VLA **模仿**视觉 gap）、[GS-Playground](../entities/gs-playground.md)（高吞吐 3DGS **仿真渲染**）形成互补读法。体积规范与 Isaac 导入见 [NVIDIA Omniverse NuRec](../entities/nvidia-nurec.md)；驾驶日志的 **秒级前向初始化** 见 [Instant NuRec](../entities/paper-instant-nurec.md)（arXiv:2607.14203，官方仓部分开源）。

## 工程实践

- **随机化要覆盖「视觉 + 动力学」两侧**：Tobin 等（2017）的视觉域随机化只用低保真渲染与非真实随机纹理，即在真机达到约 1.5 cm 定位精度；综述（Zhao 等 2020）将 DR 分为视觉随机化与动力学随机化（质量、摩擦、关节阻尼、执行器增益等）。
- **数据多样性要够**：Tobin 消融显示唯一纹理数少于约 1000 时迁移显著变差，训练缺少干扰物则真机有干扰物时误差大增；随机化项应逐项做消融而非一把梭。
- **与系统辨识并用**：综述指出温度、湿度、磨损会使同一机器人的物理参数漂移，纯靠一次标定不稳——这与上文「SysID 启动、DR 兜底」的闭环流程一致。
- **仿真器选型**：综述归纳 Gazebo 与 ROS 集成好，PyBullet / MuJoCo 与 RL 库集成好、训练更快（推断：人形大规模并行训练现多用 GPU 仿真器，见上文各节）。
- **多方法组合**：综述建议将 DR 与域适应结合，并用课程 / 增量复杂度处理多步长任务。

## 局限

- **DR 缺乏形式化解释**：综述指出 DR 多靠经验尝试，难以解释「为何有效」，随机化分布难设计。
- **过度随机化有害**：综述引用的可变形物体操作实例中，纹理颜色数过多反而使真机表现显著变差；对应上文「一失败就盲目扩大 DR」的误区。
- **精度与接触丰富任务**：Tobin 明确指出其方法尚不足以支撑接触丰富或更高精度操作；训练时无真机数据，无法在真机上验证 / 早停。
- **仿真本身的不可建模项**：非刚性、齿轮间隙、可变形程度等仿真器难以复现的效应，随机化未必覆盖。
- **域适应假设**：综述指出多数域适应方法假设源 / 目标特征空间同构，实际未必成立。

## 参考来源

- [石冠亚：Agentic Sim2Real 原帖与演讲对照](../../sources/sites/guanya-shi-agentic-sim2real-2026-12-02.md)
- [KungFuAthleteBot](../entities/paper-kungfuathlete-humanoid-martial-arts-tracking.md) — G1 真机高动态武术 tracking（[source](../../sources/papers/kung_fu_athlete_bot.md)）
- [KungfuBot](../entities/paper-notebook-kungfubot-physics-based-humanoid-whole-body-cont.md) — IsaacGym→MuJoCo→G1 高动态 WBT sim2real（[PBHC](../../sources/repos/pbhc.md)）
- Tobin et al. 2017, *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World* — domain randomization 奠基论文
- Peng et al. 2018, *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization* — locomotion 控制迁移基线
- [sources/papers/sim2real.md](../../sources/papers/sim2real.md) — DR / RMA / InEKF 来源摘要
- [SPD 论文归档](../../sources/papers/spd_corl_2026.md) — 仿真遥操作预训练 + 真机微调（非零样本）
- [Robot Juggling 论文归档](../../sources/papers/robot_juggling_arxiv_2608_26800.md) — 不完美先验 + 真机记忆学习（非 zero-shot）
- [sources/papers/rma_arxiv_2107_04034.md](../../sources/papers/rma_arxiv_2107_04034.md) — RMA 一手论文摘录（RSS 2021）
- [sources/blogs/wechat_shenlan_sim2real_sysid_to_adaptation.md](../../sources/blogs/wechat_shenlan_sim2real_sysid_to_adaptation.md) — 「非训后一步」闭环叙事与误差分流（深蓝具身智能，2026-07-28）
- [sources/blogs/wechat_shenlan_rl_sim2real_deployment_2026-09-18.md](../../sources/blogs/wechat_shenlan_rl_sim2real_deployment_2026-09-18.md) — 真机部署七类条件对齐与「策略究竟学会什么」（深蓝具身智能，2026-09-18）
- [深蓝具身智能：人形 RL 策略训练体系](../../sources/blogs/wechat_shenlan_humanoid_rl_policy_training_system.md) — Teacher-Student 作为仿真→真机后置模块
- [Sim2Real 方法横向对比](../comparisons/sim2real-approaches.md) — 迁移路线与代表工作
- [Deployment-Ready RL: Pitfalls, Lessons, and Best Practices](https://thehumanoid.ai/deployment-ready-rl-pitfalls-lessons-and-best-practices/) — 工程实践
- [机器人论文阅读笔记：Domain Randomization](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/Domain_Randomization_Understanding_Sim-to-Real_Transfer/Domain_Randomization_Understanding_Sim-to-Real_Transfer.html)
- [机器人论文阅读笔记：LCP](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/LCP_Sim-to-Real_Action_Smoothing/LCP_Sim-to-Real_Action_Smoothing.html)
- [机器人论文阅读笔记：RMA](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/RMA_Rapid_Motor_Adaptation/RMA_Rapid_Motor_Adaptation.html)
- [Menlo：Noise is all you need…](../../sources/blogs/menlo_noise_is_all_you_need.md) — 处理器在环 + CAN 抖动注入的 Asimov 工程博文入库摘录
- **ingest 档案：** [sources/courses/nvidia_sim_to_real_so101_isaac.md](../../sources/courses/nvidia_sim_to_real_so101_isaac.md) — NVIDIA SO-101 动手课：DR / Co-training / Cosmos / SAGE+GapONet 四类策略对照与 VLA workflow
- **ingest 档案：** [sources/courses/nvidia_getting_started_isaac_lab.md](../../sources/courses/nvidia_getting_started_isaac_lab.md) — Isaac Lab 入门课模块 4：reality gap 三源与三类桥接
- **ingest 档案：** [sources/repos/sage-sim2real-actuator-gap.md](../../sources/repos/sage-sim2real-actuator-gap.md) — SAGE：Isaac Sim 重放与真机日志对齐的执行器层 sim2real gap 度量工具链
- [sources/papers/crisp_real2sim_iclr2026.md](../../sources/papers/crisp_real2sim_iclr2026.md) — CRISP：单目视频平面原语 Real2Sim + 接触引导（ICLR 2026）来源摘录
- **ingest 档案：** [sources/repos/awesome-real2sim2real.md](../../sources/repos/awesome-real2sim2real.md) — Awesome-Real2Sim2Real 迁移闭环策展清单
- **ingest 档案：** [sources/papers/barkour_arxiv_2305_14654.md](../../sources/papers/barkour_arxiv_2305_14654.md) — Barkour：>1m/s 敏捷动作的额外 DR + 零样本 sim2real 完成 5m×5m 障碍课
- **ingest 档案：** [sources/papers/slowrl_arxiv_2603_17092.md](../../sources/papers/slowrl_arxiv_2603_17092.md) — SLowRL：LoRA + Recovery 安全真机微调（Go2）
- **ingest 档案：** [sources/papers/da_nav_arxiv_2607_11638.md](../../sources/papers/da_nav_arxiv_2607_11638.md) — DA-Nav：CARLA→足式/人形零样本户外方向感知 VLN
- **ingest 档案：** [sources/papers/humanoidvln_arxiv_2608_12860.md](../../sources/papers/humanoidvln_arxiv_2608_12860.md) — HumanoidVLN：G1 DualVLN 20 条 3DGS 场景 sim–real 相关
- **ingest 档案：** [sources/papers/zonda_arxiv_2607_21025.md](../../sources/papers/zonda_arxiv_2607_21025.md) — ZONDA：Habitat→TITA 零样本 ObjectNav（离散→MPPI）
- **ingest 档案：** [sources/repos/habitat-sim.md](../../sources/repos/habitat-sim.md) — Habitat-Sim 官方仓（MIT；门户/文档）；v0.3.4 后 Meta 不再官方主动维护
- **ingest 档案：** [sources/papers/bam_extended_friction_servos_arxiv_2410_08650.md](../../sources/papers/bam_extended_friction_servos_arxiv_2410_08650.md) — BAM：舵机扩展摩擦模型 + MuJoCo 2R 验证（arXiv:2410.08650，ICRA 2025）
- **ingest 档案：** [sources/repos/rhoban_bam.md](../../sources/repos/rhoban_bam.md) — Rhoban/bam 开源辨识与仿真管线
- **ingest 档案：** [sources/papers/tacrefinenet_arxiv_2509_25746.md](../../sources/papers/tacrefinenet_arxiv_2509_25746.md) — TacRefineNet：压阻触觉仿真全程训练 → 真机零样本抓取精修
- **ingest 档案：** [sources/papers/cref_arxiv_2603_29452.md](../../sources/papers/cref_arxiv_2603_29452.md) — CReF：深度条件人形行走零样本；训练不注入合成深度损坏

## 关联页面

- [Certified SysId](../entities/paper-certified-sysid-humanoid.md) — 真机控制模型辨识与Domain Randomization分组验证。

- [SMART / Gamma-Art：百万级铰接操作合成数据与真机零样本迁移](../entities/paper-gamma-art-smart.md) — 以 Isaac Lab 结构约束合成、域随机化和 SMART-VLA 训练覆盖多类铰接操作；含真机验证与开源边界。

  - [AWS Physical AI Toolchain](../entities/aws-physical-ai-toolchain.md) — 云端仿真、合成数据、训练与 HIL/Sim2Real 部署参考架构
  - [RoboRender](../entities/robo-render.md) — 将模拟视频转为保留几何与运动标签的真实感图像，用于仿真数据到真实视觉的迁移

- [Cosmos Transfer](../entities/cosmos-transfer.md) — 多控视频翻译：仿真/真机 → 照片级合成数据（Transfer1 / 2.5；配方见 [Cookbook](../entities/cosmos-cookbook.md)）
- [具身智能高频面试题库](../entities/embodied-interview-qa.md) — 卷四世界模型 / Sim2Real 面试速查（DR、蒸馏、仿真栈）
- [Bet4Sim2Real](../entities/paper-bet4sim2real.md) — 仿真库逐次下注收窄 anytime-valid 真机证书（arXiv:2608.21572；已开源）
- [Space Mining with Robotics](../entities/paper-space-mining-with-robotics.md) — 地外任务数据、地球类比数据集与高保真仿真作为算法验证基础设施（arXiv:2608.21358）
- [AGILE（论文实体）](../entities/paper-agile-humanoid-loco-manipulation.md) — 描述符驱动导出 + MuJoCo Sim2Sim / 真机合同；运动质量诊断作部署门禁（arXiv:2603.20147）
- [机器人学习五大范式](../comparisons/robot-learning-five-paradigms-taxonomy.md) — RL 线中的仿真训练与域随机化迁移读法
- [Reinforcement Learning](../methods/reinforcement-learning.md)
- [RL vs GC](../entities/paper-rl-vs-gc.md) — 四旋翼仿真里 DR/电机对 PPO vs 几何控制不对称（RSS 2025）
- [人形 RL 策略训练五模块](../overview/humanoid-rl-policy-training-five-modules.md) — 蒸馏部署作为训练闭环末环
- [Whole-Body Control](../concepts/whole-body-control.md)
- [TacRefineNet](../entities/paper-tacrefinenet-tactile-grasp-refinement.md) — 多指触觉策略仿真 BC 零样本上真机
- [PAC-MAN](../entities/paper-pac-man-perceptive-cbf-rl.md) — 掩膜深度观测契约对齐后 G1 零样本躲避球（CBF-RL）
- [ergoCub Shared Embodied Intelligence](../entities/paper-ergocub-shared-embodied-intelligence.md) — 优化模型几何/密度假设与制造延长件之间的硬件 sim-to-real 缺口讨论
- [真机安全 RL 微调](./safe-real-world-rl-fine-tuning.md) — 部署后真机在线适配的安全边界：低秩残差 / 生成兜底 / CBF 安全壳三条路径
- [Fault-Tolerant Locomotion](../entities/paper-fault-tolerant-locomotion.md) — KYON 68 kg 功率损失容错步态的平地零样本（崎岖仍偏仿真；未开源）
- [ZEST](../entities/paper-zest.md) — 闭链 PLA 名义电枢选增益；Atlas/G1/Spot 零样本（Science Robotics 2026）
- [Motion Retargeting](./motion-retargeting.md) — 「映射 → 训练 → 迁移」三段流水线首段：Sim2Real 消费其物理可执行参考产物
- [Whole-Body Tracking Pipeline](./whole-body-tracking-pipeline.md) — 三段流水线中段；Sim2Real 横切其「训练 → 真机」落地
- [跨具身策略迁移选型指南](../queries/cross-embodiment-transfer-strategy.md) — 三段流水线末段；换机体后是否需重跨 domain gap
- [Locomotion](../tasks/locomotion.md)
- [Video2DoorTraversal（论文实体）](../entities/paper-video2door-traversal.md) — 单 RGB 视频门孪生 → 仿真专家 → 双深度 ACT 穿门（arXiv:2608.20251；代码待发布）
- [腿式机器人进展/挑战/机遇综述](../entities/paper-legged-robots-advances-challenges.md) — SciRobotics 2026：把 Sim2Real 放进硬件/运动/数据五柱坐标系
- [System Identification](./system-identification.md)（减少物理参数和执行器模型的 sim2real gap）
- [关节动力学辨识实验设计](../methods/sim2real-joint-sysid-experiment-design.md) — 单关节把延迟/摩擦/惯量拆开，再写回仿真
- [SPD](../entities/paper-spd.md) — 仿真遥操作预训练 + 真机 1–2 h 微调，不是零样本视觉策略（CoRL 2026）
- [Robot Juggling / AthenaZero](../entities/paper-robot-juggling-athenazero.md) — 先验零样本失败仍用一阶正则；分钟级真机记忆学习 + MRS（arXiv:2608.26800）
- [Sim2Real 闭环误差分层工程](../queries/sim2real-closed-loop-engineering.md) — 从辨识到适应的持续校准叙事与误差分流
- [Awesome-Real2Sim2Real（精选集）](../entities/awesome-real2sim2real.md) — Sim2Real / Real2Sim / Real2Sim2Real 闭环文献索引
- [Actuator Network 执行器网络](../methods/actuator-network.md) — 用神经网络拟合电机非线性特性
- [Privileged Training](./privileged-training.md)（Teacher-Student 训练是 sim2real 的核心技术之一）
- [RMA（论文实体）](../entities/paper-rma-rapid-motor-adaptation.md) — 特权 extrinsics + 历史适应模块；A1 异步 10/100 Hz 部署
- [Query：RL 策略真机调试 Playbook](../queries/robot-policy-debug-playbook.md) — 真机部署阶段系统排障指南
- [Query：RL 真机部署 — 策略成立的条件](../queries/rl-sim2real-deployment-conditions.md) — 动作/观测/时序/身体/地面七类条件对齐（深蓝 2026-09-18）
- [LEGS（论文实体）](../entities/paper-legs-embodied-gaussian-splatting-vla.md) — 3DGS 缩小 **视觉** sim2real gap 以合成 VLA 训练数据（arXiv:2606.01458）
- [SHELLS（论文实体）](../entities/paper-shells-layered-surface-sampling.md) — 纯合成多视角训练 → 真实棚拍人头注册泛化（视觉/几何域，非策略控制）
- [OASIS（论文实体）](../entities/paper-loco-manip-04-oasis.md) — 仿真 VR teleop + Path-Tracing 视觉域随机化；**纯仿真数据** 训练 G1 loco-manip 零样本可 ≥ 等量真机 teleop（arXiv:2606.08548）
- [NVIDIA SO-101 Sim2Real 实验 workflow](../entities/nvidia-so101-sim2real-lab-workflow.md) — 官方动手课：四类 sim2real 策略 + GR00T N1.6 VLA + LeRobot/Isaac Lab
- [NVIDIA Getting Started With Isaac Lab](../entities/nvidia-getting-started-isaac-lab.md) — 官方入门课模块 4：仿真增强 / Real2Sim / 策略鲁棒三类桥接
- [Learning to Fold（LeHome 2026）](../entities/paper-lehome-learning-to-fold.md) — 廉价双臂叠衣：仿真 AWR/RECAP → 真机三桶 BC+DAgger（arXiv:2606.27163，全链路开源）
- [GR00T-VisualSim2Real](../entities/gr00t-visual-sim2real.md) — NVIDIA 视觉 Sim2Real 框架，PPO Teacher + DAgger RGB Student，Unitree G1 零样本迁移（CVPR 2026）
- [SDPG（视觉 RL）](../entities/paper-sdpg-visual-rl-stochastic-decoupled.md) — 端到端视觉 on-policy（非蒸馏）：Go2 egocentric 深度导航仿真 **<2 h** 单 GPU → **零样本** 真机（arXiv:2605.26478；[已开源](https://github.com/HaoxiangYou/SDPG)）
- [HydroGym](../entities/paper-hydrogym.md) — *Nature* 2026 **非机器人** 对照：湍流通道代理训练 → 三维翼型 **零样本** 减阻（~38% 局部 \(c_f\)）；与腿足/操作 sim2real 正交，但共享「代理环境训练→目标域部署」叙事（arXiv:2512.17534）
- [LadderMan](../entities/paper-ladderman-humanoid-perceptive-ladder-climbing.md) — **深度** sim-to-real：真机用 **VFM（Fast-FoundationStereo）** 替代重度 depth randomization，配合 **RFM** 聚焦梯子踏棍（arXiv:2606.05873）
- [DPL](../entities/paper-notebook-dpl-depth-only-perceptive-humanoid-locomotion-vi.md) — **深度** sim-to-real：自遮挡射线合成 + Kinect 风格噪声进 RL 环，再对重建延迟做端到端微调（arXiv:2510.07152）
- [CReF](../entities/paper-cref.md) — **深度** 零样本对照：训练期 **不注入** 合成深度损坏，靠 raw-depth 融合 + 循环记忆过反射孔洞（arXiv:2603.29452；代码未开源）
- [SAGE（执行器 Sim2Real 间隙估计）](../entities/sage-sim2real-actuator-gap-estimator.md) — Isaac 重放与真机关节日志对齐，RMSE/相关/余弦相似度等量化执行器层 gap
- [LIFT](../entities/lift-humanoid.md) — JAX SAC 大规模预训练 + Brax 物理知情世界模型微调；微调阶段真机确定性采集与模型内随机探索解耦（arXiv:2601.21363）
- [人形机器人并联关节解算](./humanoid-parallel-joint-kinematics.md) — 并联踝闭链与仿真训练接口分层（冲击下传载再分配等）
- [处理器在环 Sim2Real](./processor-in-the-loop-sim2real.md) — 固件/总线/调度纳入仿真闭环的腿式迁移路径
- [Hardware-in-the-Loop](./hardware-in-the-loop.md) — SIL 之后、真机之前的软硬件集成台架验证
- [Software-in-the-Loop](./software-in-the-loop.md) — 纯仿真软件栈回归
- [CRISP（Contact-guided Real2Sim）](../methods/crisp-real2sim.md) — 单目视频 → 凸平面场景原语 + 接触补全 → RL 物理闭环的 Real2Sim（ICLR 2026）
- [SimFoundry](../entities/paper-simfoundry-real2sim-scene-generation.md) — 真机视频 → 数字孪生 + cousins；real-to-sim 评测与 sim-to-real 操作训练闭环（arXiv:2606.28276）
- [Agentic Real2Sim](../entities/paper-agentic-real2sim.md) — VLM agent 编排 DROID→MuJoCo episode twin；可变形/人形适配（arXiv:2607.19190，代码待开放）
- [R2S-EGO](../entities/paper-r2s-ego.md) — 稀疏捕获双代理 ego 细化；六视角 3DGS + 真机 G1 坐姿（arXiv:2608.06827，未开源）
- [Lucida](../entities/paper-lucida-r2s.md) — 室内多视角 → 可编辑物体资产 + GizmoAct 9-DoF 闭环放置（arXiv:2608.30821，未开源）
- [Online MBRL via Online Optimization](../entities/paper-online-mbrl-robot-control.md) — 难仿真平台直接真机在线 MBRL（arXiv:2510.18518，确认未开源）
- **ingest 档案：** [sources/papers/online_mbrl_robot_control_arxiv_2510_18518.md](../../sources/papers/online_mbrl_robot_control_arxiv_2510_18518.md)
- [Flexion × Niantic × NVIDIA RGB Sim2Real 管线](../entities/flexion-niantic-nvidia-rgb-sim2real-pipeline.md) — 部署现场 3DGS 数字孪生 + 纯 RGB 导航 RL 零样本真机（2026-07 产业联合文）
- [NVIDIA Omniverse NuRec](../entities/nvidia-nurec.md) — 相机/LiDAR → USDZ 体积；Isaac `OmniNuRecVolumeAPI` + AV Docker 精修
- [Instant NuRec](../entities/paper-instant-nurec.md) — 驾驶日志单次前向 3DGS；~1.5 s vs 逐场景 75 min，AlpaSim 策略排序对齐（arXiv:2607.14203）
- [DA-Nav](../entities/paper-da-nav.md) — CARLA 方向感知 VLN → Go2 / Kuavo-V 零样本户外导航（arXiv:2607.11638）
- [Arcadia](../entities/paper-arcadia.md) — 自采 + 3DGS USD + 共享 VLN/VLA + 真机反馈写回；G1 46/27（arXiv:2512.00076；部分开源）
- [HumanoidVLN](../entities/paper-humanoidvln.md) — 3DGS 室内场景与 G1 DualVLN 20 条 sim–real 相关（arXiv:2608.12860；截至 2026-11 无公开代码仓）
- [iCrowdNav](../entities/paper-icrowdnav.md) — SocNav-Gym 视觉人群导航 → Dingo 零样本（BEV+姿态意图；MIT 源码已开源）
- [ZONDA](../entities/paper-zonda.md) — Habitat ObjectNav → TITA 轮腿双足（离散→MPPI；arXiv:2607.21025）
- [轮腿双足](./wheel-legged-biped.md)
- [tita_rl](../entities/tita-rl.md)
- [SLowRL（安全 LoRA 真机微调）](../entities/paper-slowrl-safe-lora-locomotion-sim2real.md) — 四足动态策略的低秩 + Recovery 安全层
- [FADA（Planner–IDM 少样本动力学对齐）](../entities/paper-fada-humanoid.md) — 冻结 planner、LoRA 微调 IDM；约 2 min 目标 rollout（arXiv:2606.28476）
- [BAM 扩展摩擦（舵机仿真）](../entities/paper-bam-extended-friction-servo-actuators.md)、[BAM 开源仓库](../entities/paper-bam-extended-friction-servo-actuators.md) — M1–M6 摩擦辨识与 MuJoCo 2R 验证
- [Friction Compensation](./friction-compensation.md) — 前馈摩擦补偿与 Project 3 式三组对比实验
- [Quadruped Control Curriculum](../entities/quadruped-control-curriculum.md) — 四足 SysID → Sim2Real 系统课程
- [ONNX](../entities/onnx.md) — 训练框架与机载 runtime 之间的开放模型交换格式
- [ONNX Runtime](../entities/onnxruntime.md) — 人形 C++ 机载策略推理的主流引擎
- [ONNX Runtime vs MNN vs TensorRT](../comparisons/onnxruntime-vs-mnn-vs-tensorrt.md) — onboard 推理 runtime 选型
- [cuNRTO GPU 鲁棒轨迹优化](../entities/paper-cunrto-gpu-robust-trajectory-optimization.md)
- [统一流体-机器人多物理游泳仿真](../entities/paper-unified-fluid-robot-multiphysics-swimming.md)
- [RealSimLoop](../entities/paper-realsimloop.md) — 3DGS 视觉反馈驱动的可微降阶软体仿真在线 Real-to-Sim 校准（SIGGRAPH Asia 2026，arXiv:2609.09828）
- [DrEureka](../entities/paper-dreureka-sim-to-real.md) — LLM 写奖励 + RAPP 约束生成域随机化配置，只用目标任务仿真做零样本 sim-to-real（Go1 行走、LEAP Hand 方块旋转）

## 继续深挖入口

如果你想沿着 sim2real 继续往下挖，建议从这里进入：

### 论文入口
- [Sim2Real 方法横向对比](../comparisons/sim2real-approaches.md)
- [Robot Learning Paper Notebooks · Sim-to-Real](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/)

### 仿真 / 平台入口
- [Simulation](../../references/repos/simulation.md)
- [RL Frameworks](../../references/repos/rl-frameworks.md)

## 推荐继续阅读

- [AI Engineering from Scratch](../entities/ai-engineering-from-scratch.md) — 用 GridWorld 随机化演示建立 Sim-to-Real 直觉；不是机器人硬件迁移证据
- [World Translation](../entities/paper-world-translation.md) — 从已发生的转移反向提取不可观测动力学，再做无配对仿真–现实域翻译
- [RL Sim2Sim 在线演示：MuJoCo WASM + ONNX](https://imchong.github.io/RL_Sim2Sim_Demo_Website/index.html)
- [机器人论文阅读笔记：RAPT](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/RAPT__Model-Predictive_Out-of-Distribution_Detection_and_Failure_Diagnosis_for_/RAPT__Model-Predictive_Out-of-Distribution_Detection_and_Failure_Diagnosis_for_.html)
- [机器人论文阅读笔记：PolySim](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/PolySim__Bridging_the_Sim-to-Real_Gap_for_Humanoid_Control_via_Multi-Simulato/PolySim__Bridging_the_Sim-to-Real_Gap_for_Humanoid_Control_via_Multi-Simulato.html)
- [机器人论文阅读笔记：Towards Bridging the Gap](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/10_Sim-to-Real/PACE_Systematic_Sim-to-Real_Transfer_for_Diverse_Legged_Robots/PACE_Systematic_Sim-to-Real_Transfer_for_Diverse_Legged_Robots.html)
- [机器人论文阅读笔记：MOSAIC](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/MOSAIC__Bridging_the_Sim-to-Real_Gap_in_Generalist_Humanoid_Motion_Tracking_and_/MOSAIC__Bridging_the_Sim-to-Real_Gap_in_Generalist_Humanoid_Motion_Tracking_and_.html)
- [Deployment-Ready RL: Pitfalls, Lessons, and Best Practices](https://thehumanoid.ai/deployment-ready-rl-pitfalls-lessons-and-best-practices/)
- [SAGE 官方仓库 README](https://github.com/isaac-sim2real/sage)（执行器层 gap 度量与成对数据集管线）
- [Query：如何缩小 sim2real gap](../queries/sim2real-gap-reduction.md)
- [Comparison：Sim2Real 方法横向对比](../comparisons/sim2real-approaches.md)

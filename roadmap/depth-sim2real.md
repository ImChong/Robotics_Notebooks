# 仿真到真机迁移（Sim2Real）

**首屏导读**：

- **为谁**：已有可在仿真中闭环运行的控制器或策略，想验证它能否迁移到真机的人。
- **路径**：Stage 0 → 1 → 4 完成域差分析、资产对齐与部署验证。需要重新训练时补 Stage 2，有外感知输入时补 Stage 3。Stage 5 按研究方向选读。
- **纵深路线**：[运动控制主路线](motion-control.md) L6 综合实战的展开版，横切所有"仿真训练 → 真机部署"的纵深方向。

## 按目标选读

<a id="study-guide"></a>

- **起步**　准备一条可运行的控制器或策略，核对采样时钟与限幅。先读[仿真到现实的差异](../wiki/concepts/sim2real.md)，按观测、执行器和接触逐项排查。
- **任务选读**　有 CPU 即可[复跑单次失败](#lab-d23)（T3）。从日志找出观测变旧与首次限幅的先后关系，修复后按原容差重测。只验证已有基线可跳过重新训练。
- **研究复现**　从标称模型到 [MuJoCo SysID](../wiki/entities/mujoco-sysid.md) 参数回写。冻结控制器与留出轨迹，标定降低了预测误差，换负载后闭环成功率也提高了吗？
- **带回主线**　给 [M08](motion-control.md#module-m08) 交版本、失败清单和修复前后曲线。目标板计时、部件保护和整机接管分别举证。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>域差画像与方法三分<br/><em>六类 gap · DR / 对齐 / 适应</em>"]
  S1["<b>Stage 1</b><br/>资产与执行器对齐<br/><em>URDF 验收 · SysID · ActuatorNet</em>"]
  S2["<b>Stage 2</b><br/>训练期鲁棒化<br/><em>DR · 课程 · 特权蒸馏 · RMA</em>"]
  S3["<b>Stage 3</b><br/>感知与视觉迁移<br/><em>视觉 DR · RGB 蒸馏 · VFM</em>"]
  S4["<b>Stage 4</b><br/>部署工程闭环<br/><em>T3 仿真 · T4 按设备实测</em>"]
  S5["<b>Stage 5</b><br/>真机适应与评测<br/><em>安全微调 · Real2Sim · 评测设施</em>"]

  S0 --> S1 --> S4
  S1 -. "重新训练" .-> S2
  S2 --> S4
  S1 -. "外感知输入" .-> S3
  S2 -. "外感知输入" .-> S3
  S3 --> S4
  S4 -. "选读" .-> S5

  classDef stage fill:#142a3a,stroke:#e67e22,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 用同一套控制器、模型版本和任务比较标称工况与扰动工况。需要从头训练策略时，先看 [RL 纵深](depth-rl-locomotion.md) 或 [模仿学习纵深](depth-imitation-learning.md)。
- 只有电脑也可以在 Stage 4 完成 **[T3 仿真](motion-control.md#practice-evidence)**，列出尚待实测的域差。**T4 实测**只覆盖实际接入的部件或整机及其测试工况。
- 已有轨迹日志时，从 [Stage 4 的单次失败复跑](#lab-d23)开始，先确认能复现相同故障，再换模型或重训。

**和主路线的关系：**
- 本路线展开[主路线 L6](motion-control.md#l6-sim2real-chain)。按 [M08 的先修表](motion-control.md#module-map)核对 M03 观测来源与时间戳、M04 关节反馈与限幅，再带上 L4 的模型控制器、L5.2 的行走策略或同等可运行的仿真基线。已有项目可直接用原日志核对这两项。
- Stage 1 执行器对齐与 [力矩电机设计纵深](depth-torque-motor-design.md) 共享电机模型知识；Stage 3 与 [感知越障纵深](depth-perceptive-locomotion.md) 共享"感知进策略"的工程栈
- 若目标是"部署后继续在真机上学"，走完 Stage 5 方向 A 后接 [真机安全 RL 微调](../wiki/concepts/safe-real-world-rl-fine-tuning.md) 的三条路径展开

---

## Stage 0 域差画像与方法三分：先钉死 gap 从哪来

**先把失效归因到具体 gap 类别，再选方法，否则会陷入"无脑加 DR"的循环。**

### 前置知识
- 理解反馈、采样周期和执行器限幅，能说明观测来自状态估计还是仿真真值。
- 能复跑一条仿真闭环，导出带时间戳的观测、指令与响应。选择训练分支时再准备相应的学习框架。

### 核心问题
- Domain gap 的六类来源：动力学参数、执行器响应、传感器噪声、延迟与通信抖动、视觉外观、固件与总线路径
- 方法三分：**仿真端随机化**（DR）、**分布对齐**（SysID / Domain Adaptation）、**真机适应**（特权蒸馏 / RMA / 微调）各自在改哪个分布
- 为什么"仿真越逼真越好"是误区：随机化换鲁棒性 vs 对齐换精度的取舍

### 推荐做什么
- 从已有日志或仿真扰动中整理失效清单，按六类 gap 标注可能原因。区分仿真中的假设和已由实物复测的原因。
- 给三大类方法各写一句适用判据（何时该标定、何时该随机化、何时该在线适应）

### 推荐读什么

- [Sim2Real](../wiki/concepts/sim2real.md) — 概念枢纽，含工程流程总览图
- [Sim2Real 方法横向对比](../wiki/comparisons/sim2real-approaches.md) — 三大类路线的选型决策树
- [Query：如何缩小 sim2real gap](../wiki/queries/sim2real-gap-reduction.md)
- Tobin et al. 2017, *Domain Randomization for Transferring Deep Neural Networks* — DR 奠基论文；Peng et al. 2018, *Sim-to-Real Transfer with Dynamics Randomization*

### 学完输出什么
- 一张"gap 来源 × 对策"映射表
- 能一句话说清 DR / SysID / RMA 分别在改训练分布、仿真分布还是策略本身

---

## Stage 1 资产与执行器对齐：把仿真拉向真机

**真机 gap 的一大半来自执行器模型不准；先对齐资产与执行器，再谈随机化。**

### 前置知识
- Stage 0 内容
- 了解 URDF/MJCF 结构与关节 PD 控制

### 核心问题
- URDF/MJCF 验收要核对什么：惯性、碰撞盒、关节轴、传动比；生成式 sim-ready 资产为何不能"生成即可用"
- SysID 标定什么：质量惯量、摩擦、延迟；chirp 激励 + CMA-ES 辨识的套路（PACE / BAM）
- Implicit vs Explicit 执行器模型的取舍；ActuatorNet（数据驱动）、BAM 扩展摩擦（解析）、Armature 补偿各适用什么执行器
- 如何量化执行器层 gap：SAGE 式仿真重放与真机日志对齐
- 并联踝等闭链机构在"训练用开环树 / 真机串并联"之间的落差

### 推荐做什么
<a id="sysid-replay"></a>

- 用已有的关节扫频日志做辨识，在留出的轨迹上比较标定前后的均方根误差（RMSE）。没有实测日志时，用已知参数生成仿真数据，只检验参数恢复能力。
- 先复跑[建模路线 N6 留出实验](depth-robot-modeling-digital-twin.md#lab-n6)，比较同负载和换负载时的速度误差。只在验证通过的负载范围内采用新参数，换负载失败时保留原模型和失败轨迹，另采辨识数据。
- 用 SAGE 式重放核对执行器响应，记录日志来源及时间对齐误差。需要自行采集时先核对 Stage 4 的台架保护条件。

### 推荐读什么
- [MuJoCo 原始论文及现行仿真](../wiki/entities/mujoco.md)、[Isaac Sim](../wiki/entities/isaac-sim.md)、[Isaac Lab](../wiki/entities/isaac-lab.md)：从单步动力学与接触、共享 USD 场景到并行学习环境，固定软件版本/后端；Lab 3.1.0 新增 NeRD，应先记录数值动力学、留出验证并在数值 solver 验收策略，不以学习模型吞吐代替 Sim2Real；另以 [RLBench](../wiki/entities/rlbench.md) 和 [Habitat 2019](../wiki/entities/paper-rcl-ref-b06d4e2caeb9c57607b9-habitat-a-platform-for-embodied-ai-research.md) 区分评测任务与仿真吞吐。
- [Webots 的 ROS 2 闭环接入](../wiki/entities/webots.md) — 用差速小车逐层核对马达单位、消息类型、TF 与仿真时钟；连接口不等于对齐物理。
- [System Identification](../wiki/concepts/system-identification.md)
- [FlashNeRD](../wiki/entities/paper-flashnerd.md) — Stage 1 学习动力学：固定本体和时间步、留出轨迹验证，再以解析后端复核 PPO，区分 65536 环境训练吞吐与真机证据。
- [MuJoCo SysID（官方系统辨识工具箱）](../wiki/entities/mujoco-sysid.md) — Stage 1 动力学对齐实操入口：真机日志 + MjSpec + 有界最小二乘，检查惯量/阻尼/摩擦拟合与可辨识性
- [Implicit / Explicit 执行器建模](../wiki/concepts/implicit-explicit-actuator-modeling.md) · [Armature 建模](../wiki/concepts/armature-modeling.md)
- [Actuator Network](../wiki/methods/actuator-network.md) — 数据驱动执行器模型
- [MotorFit：BAM 数据采集、辨识与验证工具](../wiki/entities/motorfit.md) — Stage 1 实机记录 → 留出集评估 → MuJoCo/Newton/mjlab 单摆回放（仅 M1 torque-MIT 单摆，不等于整机模型）
- [BAM 扩展摩擦模型](../wiki/entities/paper-bam-extended-friction-servo-actuators.md) · [PACE](../wiki/entities/paper-pace-sim2real-legged-robots.md) — 解析辨识两条代表路线
- [SAGE（执行器 Sim2Real 间隙估计）](../wiki/entities/sage-sim2real-actuator-gap-estimator.md)
- [人形整机闭环惯量标定](../wiki/concepts/humanoid-closed-loop-inertia-calibration.md) 与 [PRIME](../wiki/entities/prime-system-id.md)（RSS 2026）— 单关节台架量的是空关节，覆盖不了整机分布式质量与终身漂移：运动学 / 惯量 / IMU 零偏 / 足底力四张单子要做成可随负载更新、可绑机身序列号的闭环；PRIME 给出可跑实现（可微 Anitescu 接触 + Crocoddyl，MAP 联合估轨迹/接触力/物理一致惯量，G1 与 Go2 已验证，BSD-3-Clause 已开源）
- [人形机器人并联关节解算](../wiki/concepts/humanoid-parallel-joint-kinematics.md)
- [Closing the Loop：G1 推杆踝闭链 MuJoCo 建模](../wiki/entities/g1-pushrod-ankle-closed-loop-modeling.md) — 真机联合限位、空间腱/实体杆闭链、姿态相关传动与 PD/积分器验证（原文模型 ZIP 待复现）
- [Agility WBC Foundation Model（Isaac Lab 闭链与脚尖撞击 Sim2Real 闭源工业案例）](../wiki/entities/agility-wbc-foundation-model.md) — 拒用「胶带奖励」压制滑步，花 6 个月修正 28-DoF 脚尖碰撞几何（4 接触点）、传动能量传播与闭链约束求解，并严格区分个体出厂标定 vs 外部扰动随机化
- [Equipment-Aware Whole-Body Learning：轮—地接触与载荷比例滚阻消融](../wiki/entities/paper-equipment-aware-wheeled-maneuvering.md) — 证明圆柱轮双轮缘接触产生的偏航反向偶力矩与速度比例关节阻尼会系统扭曲学到的转向策略，改为薄椭球单点接触 + 载荷比例库仑滚阻后，G1 真机轮椅/零样本推车转向误差 $E_r$ 降约 75%（arXiv:2612.30814）

### 学完输出什么
- 一份 URDF / 执行器验收清单，附模型版本、标定前后误差和待实测参数。仅使用合成日志时，实际执行器偏差仍待验证。
- 能解释"为什么 implicit 上训的策略换 explicit 不一定直接迁移"

---

## Stage 2 训练期鲁棒化：DR · 课程 · 特权蒸馏 · 在线适应

**Stage 1 把仿真拉向真机，这一层把策略推向分布外仍然稳。**

### 前置知识
- Stage 1 内容
- 会改 RL 训练配置（reward、随机化项、课程）

### 核心问题
- DR 随机化哪些参数、范围怎么定、何时反而伤性能；DR 与课程学习怎么配合
- 特权 Teacher–Student 为什么是 sim2real 核心套路：把 RL 探索转成 Teacher 标注的监督学习
- RMA 两阶段：特权 extrinsics 训 base policy，历史轨迹监督训 adaptation module，真机秒级隐式估计环境参数
- 约束即安全层：把电机速度–扭矩包络写进训练（MUJICA、KAIST Hound MOR 约束 RL），替代"纯 DR 赌鲁棒"

### 推荐做什么
- 在自己的任务上跑"无 DR / 动力学 DR / DR + RMA"三组消融，记录训练稳定性与 sim2sim 成绩
- 为本平台写一份 DR 参数表，每项标注范围依据（标定值 ± 不确定度，而非拍脑袋）

### 推荐读什么
- [Domain Randomization](../wiki/concepts/domain-randomization.md) · [Curriculum Learning](../wiki/concepts/curriculum-learning.md)
- [Privileged Training](../wiki/concepts/privileged-training.md)
- [PEAR / Robot-Use RL](../wiki/entities/paper-pear-robot-use-rl.md) — 纯仿真二值奖励训练多轮推理策略并迁移至真实 YAM；关注机器人坐标接口、IK 与推理延迟的落地限制。
- [RMA（Rapid Motor Adaptation）](../wiki/entities/paper-rma-rapid-motor-adaptation.md) — 在线适应代表作
- [MUJICA](../wiki/entities/paper-mujica-wheel-legged-multi-skill.md) — 电机包络约束进 P3O 的零样本实例
- [执行器约束 RL 高速四足](../wiki/entities/paper-actuator-constrained-rl-high-speed-quadruped-locomotion.md)（arXiv:2312.17507）— MOR 约束 + 减速器映射；HOUND 6.5 m/s 与高速 sim2real 消融

### 学完输出什么
- 一份带范围依据的 DR 参数表
- 能解释 RMA 两阶段各监督什么、部署时为什么不需要真机微调

---

## Stage 3 感知与视觉 Sim2Real

**状态策略迁移解决"身体"，视觉策略迁移还要解决"眼睛"。**

### 前置知识
- Stage 1 的资产与执行器对齐记录。若需重新训练，再补 Stage 2。
- 了解深度相机 / RGB 输入策略的基本结构

### 核心问题
- 视觉 gap 的三种打法：视觉域随机化、状态 Teacher → RGB Student 蒸馏（PPO + DAgger）、用视觉基础模型替代重度 depth randomization
- 合成深度大规模预训练 + 噪声增强为何能支撑零样本真机导航（SRU）
- 3DGS / 路径追踪渲染如何缩小视觉 gap 以合成训练数据（LEGS / OASIS）

### 推荐做什么
- 在仿真中对同一策略分别输入干净和带噪的深度图，记录任务成功率。能重新训练时再比较加噪增强前后的跨仿真器表现。
- 任选一篇视觉 sim2real 工作，画出它在"随机化 / 蒸馏 / VFM 替代"三分中的位置

### 推荐读什么

- [splatworlds](../wiki/entities/paper-splatworlds.md)：分离环境视觉多样化与物理轨迹，评估纯合成和混合真机结果。
- [SO-101 持拍平衡](../wiki/entities/so101-pingpong-balance.md) — 腕部视觉估计、差分速度和随机化延迟；区分无图像状态、完整相机仿真与真机演示。
- [Asimov 1 持拍平衡](../wiki/entities/asimov-pingpong-balance.md) — 对照头部相机与旧观测回放；用公开真机日志区分累计时间、连续时间和仿真成功率。
- [INTACT-Zero](../wiki/entities/intact-zero.md) — 约 18M 纯仿真训练策略的双臂真机接触丰富任务演示；明确区分零样本迁移、连续多次录制和有分母的定量成功率。
- [MolmoB0T（大规模合成轨迹与视觉先验的零样本迁移）](../wiki/entities/paper-molmobot.md) — Stage 3 视觉 Sim2Real 案例：机器人策略纯仿真轨迹训练，但 Molmo2-4B 骨干已有真实图像/视频预训练，须分清训练数据边界。
- [GR00T-VisualSim2Real](../wiki/entities/gr00t-visual-sim2real.md) — PPO Teacher + DAgger RGB Student，G1 零样本
- [Know Your Camera（视角与 Plücker 射线几何条件）](../wiki/entities/paper-know-your-camera.md) — 将相机内外参与每像素 Plücker 射线显式编码进策略，减弱对特定训练机位与背景的过拟合
- [LadderMan](../wiki/entities/paper-ladderman-humanoid-perceptive-ladder-climbing.md) — 真机用 VFM 深度替代重度 depth randomization
- [SRU](../wiki/entities/paper-sru-spatially-enhanced-recurrent-memory.md) — 合成深度预训练 + 深度噪声增强的零样本导航
- [LEGS](../wiki/entities/paper-legs-embodied-gaussian-splatting-vla.md) · [OASIS](../wiki/entities/paper-loco-manip-04-oasis.md) — 3DGS / 路径追踪视觉 DR 合成数据
- [RobotDLSS](../wiki/entities/paper-robotdlss.md) — 从参考图像重渲染模拟轨迹，核对同动作数据的视觉迁移与真实策略评测；蒸馏版另测单相机延迟。
- [RoboRender](../wiki/entities/robo-render.md) — 把模拟器轨迹转成更真实多样的机器人 RGB 视频并保留几何/动作标注，缩小视觉 gap

### 学完输出什么
- 一份"状态策略 → 视觉策略"的迁移决策记录（随机化 / 蒸馏 / VFM 三选或组合）
- 能说清视觉 gap 与动力学 gap 的对策为何不能互相替代

---

## Stage 4 部署工程闭环：sim2sim 回归 → 处理器在环 → 渐进 SOP

**先在软件闭环验证故障处理，再按设备条件测量目标板、驱动或整机。每份结论都要写明哪些环节仍由仿真提供。**

### 前置知识
- 带上 Stage 0 的失效清单与 Stage 1 的模型版本，按需附 Stage 2 的训练配置、Stage 3 的感知测试结果。
- 根据控制周期和平台约束，预先规定指令有效期、保护响应时限、跟踪误差容限和允许恢复的条件，参见[安全控制纵深](depth-safe-control.md) Stage 4。

### 核心问题
- 为什么要跨仿真器回归（IsaacGym → MuJoCo sim2sim）：把"过拟合仿真器实现"与"真 gap"分开
- 中间件与频率对齐：策略频率 + 底层 PD 频率、动作/状态归一化在仿真与真机的一致性
- 固件调度、总线抖动和驱动响应分别在哪个环节可测？哪些只在仿真中建了模型？
- ONNX 导出与机载推理 runtime 选型；渐进式真机 SOP（吊架 → 空转 → 落地）与系统排障

### 推荐做什么
先用相同起点和指令跑无故障基线，再按下表选择可验证的环节。故障注入放在仿真或具备隔离保护的台架，整机仅在已批准的受保护工况下复测。

| 验证范围 | 接入与练习 | 如何判断通过 |
|---|---|---|
| T3 软件在环（SIL） | 控制软件与仿真机器人闭环。分别模拟观测超时、指令迟到与断流。模拟接管后恢复通信，依次注入旧控制源的过期指令和新指令。 | 正常跟踪误差在容限内。拒绝过期指令，看门狗在规定时限内触发保护。接管后旧控制源的指令均不得生效。状态检查、复位与重新授权完成后才允许该控制源恢复。 |
| T4 处理器在环（PIL，选做） | 在目标板运行部署代码，接入仿真环境。给仿真外设响应加入抖动，测执行耗时、超期率和输出偏差。 | 对照 SIL 核验数值容差与调度预算。使用处理器仿真时仅报告模拟结果。 |
| T4 硬件在环（HIL，选做） | 将实际控制器或驱动接口接入实时仿真，先核验隔离、限幅和独立停机，再从仿真侧模拟总线超时。 | 实测接入部件的保护响应符合时限，故障解除前不能重新使能。未接真实驱动时标明驱动响应待测。 |
| T4 整机（选做） | 核验急停、限幅、防护和接管权限后，按平台规程从受保护的低风险工况开始，演练人工接管与复位。 | 接管在约定时限内生效，原控制源失去指令权，复位前不会自行恢复运动。记录实际工况和复测结果。 |

有第二套仿真器时，按 [Sim2Real 检查单](../wiki/queries/sim2real-checklist.md) 复跑同一批用例，单列 sim2sim 差异。研究练习可在仿真中保持平均延迟相同，对比固定延迟与突发抖动下的跟踪误差和超时保护触发率。

<a id="lab-d23"></a>

### 单次失败复跑 · 沿控制时钟找出第一处偏差

在仓库根目录运行[共用 CPU 样例](../examples/roadmap/README.md)。第一条命令生成整批结果。保留代码版本和 `failure.json`，在全新进程中只执行第二条命令，检查能否独立复现选中的失败。

```bash
python3 examples/roadmap/run.py
python3 examples/roadmap/run.py --replay runs/roadmap/failure.json
```

1. **核对条件。** 从 `runs/roadmap/summary.json` 找出清单对应的控制器与种子，核对模型、初态、指令、周期和限幅。对照正常（`nominal`）、观测延迟（`delayed`）和修复（`repaired`），保持其他条件不变。
2. **定位故障。** 在 `runs/roadmap/steps.csv` 中按同一控制时刻对齐，计算观测年龄 `t_s − sensor_s`。把首个异常采样、估计位置 `est_x_m` 相对真值 `x_m` 的偏差、限幅前后 `cmd_zmp_m` 与 `zmp_m` 的差和终止状态依次标出。真值仅供离线核对。复跑时对照原记录的首个失败时刻和原因，若不一致，先核对版本和配置。
3. **验证修复。** 本例恢复正确的采样索引。对照正常回合复算质心均方根误差、饱和占比和最大约束残差。只有时序恢复、失败消失且指标满足事先冻结的条件才算修复通过。用独立校准集选容差，记录单位和版本，不因某次失败而放宽判据。

**带回 [M08](motion-control.md#module-m08)。** 交一份能单独复跑的失败清单和三组对照，标明 [M03 观测](motion-control.md#module-m03)与 [M05 控制器](motion-control.md#module-m05)或 [M07 策略](motion-control.md#module-m07)各自的版本。这个 T3 练习只验证模拟的采样延迟。上表的断流、接管与重新授权仍需逐项测试，未接入的目标板、驱动和整机均标为待验证。

**再验证版本回退。** 复跑[实时系统的故障实验](depth-realtime-systems.md#lab-n3)。筛选 `runs/roadmap/n3/events.csv` 的 `scenario=rollback`，按 `t_ms` 还原 v2 异常、保护接管、回退至 v1、显式授权和首个放行包。核查回退本身不会交还控制权，旧版本残包不得执行。对照 `timing.csv` 的 `response_ms` 和 `age_ms`，分开报告按时响应与观测过期。该记录来自虚拟时钟，仅覆盖软件逻辑，不能填写目标设备的时延栏。

### 推荐读什么
- [Xbotics-Embodied-Guide](../wiki/entities/xbotics-embodied-guide.md) — 起步导航：从仿真学习与 LeRobot 示例定位 Sim2Real 方向；并非独立部署框架，逐项落地仍用下列工程检查单
- [Query：Sim2Real Checklist](../wiki/queries/sim2real-checklist.md) — 完整工程清单（含 3 分钟快速版）
- [处理器在环 Sim2Real](../wiki/concepts/processor-in-the-loop-sim2real.md)
- [Software-in-the-Loop](../wiki/concepts/software-in-the-loop.md) 与 [Hardware-in-the-Loop](../wiki/concepts/hardware-in-the-loop.md) — 把上一条补成 SIL → PIL → HIL 的完整在环阶梯：哪些环节可以留在纯软件回归（仿真机器人 + ROS 2 bridge），哪些必须把真实控制器 / 驱动 / 总线接进实时闭环再上整机；含 OPAL-RT 与 RHILS 的一手工程口径，并与同缩写的 Hybrid Imitation Learning 消歧
- [Query：RL 策略真机调试 Playbook](../wiki/queries/robot-policy-debug-playbook.md)
- [NVIDIA Nsight Systems](../wiki/entities/nvidia-nsight-systems.md) — 对齐 CPU 与 GPU 时间线，定位拷贝、同步和推理等待；端到端时延另用设备时间戳验收。
- [Beszel：轻量自托管主机监控](../wiki/entities/beszel.md) — 给训练、仿真与推理主机补资源历史和告警；控制周期仍用独立时间戳或 trace 验收。
- [ONNX](../wiki/entities/onnx.md) · [ONNX Runtime vs MNN vs TensorRT](../wiki/comparisons/onnxruntime-vs-mnn-vs-tensorrt.md)
- [智元灵渠 OS（Link-U OS）](../wiki/entities/agibot-link-u-os.md) — A2 Alpha 的 Isaac Gym → ONNX → MuJoCo / 真机控制链，重点对照并联踝映射及策略与控制循环的不同节拍。
- [Open Duck Mini](../wiki/entities/open-duck-mini.md) — 低成本平台全链路 sim2real 公开参考
- [NVIDIA Isaac Lab · Spot Locomotion Sim2Real](../wiki/entities/nvidia-isaac-lab-spot-locomotion-sim2real.md) — 官方教程：Isaac-Velocity-Flat-Spot-v0 训平地速度跟踪，Jetson Orin 上 ONNX 推理 + Spot SDK 零样本部署
- [NVIDIA Isaac Lab · UR10e Industrial Assembly Sim2Real](../wiki/entities/nvidia-isaac-lab-ur10e-industrial-assembly-sim2real.md) — 官方案例：RL 出 motion/insertion、Isaac ROS 做 6D 感知、UR Direct Torque 阻抗环 500 Hz 真机执行的零样本装配
- [Query：机器人低延迟推理与 GPU 排障速查](../wiki/queries/robot-inference-deployment-profiling.md) — 在目标机载板上拆解主机派发、推理后端与 CUDA kernel 延迟瓶颈的排障指南
- [VLA-HIL：嵌入式 VLA 硬件感知闭环评测](../wiki/entities/paper-vla-hil.md) — 真实 Jetson Orin NX 跑策略并与 Isaac Sim 仿真机器人闭环配对记录延迟、能耗、jerk 与成功率

### 学完输出什么
- **T3 仿真**　提交可复跑的基线、扰动配置和失败回放。逐项记录故障位置、注入与保护触发时刻、控制权切换和恢复授权。标出误接受的指令与超时项，列出待实测项。
- **T4 实测（选做）**　附部署规程、软硬件版本与保护措施。目标板时延、驱动响应和整机接管分别给出实测与复测记录，台架结论限于接入的部件。

---

## Stage 5 真机适应、Real2Sim 与评测

### 前置知识
- 已完成 Stage 4 仿真回归。开展真机微调前，还需在目标平台实测保护、人工接管与版本回退。

**方向 A：真机安全微调与少样本适应**
- [SGFT：仿真价值引导真机微调](../wiki/entities/paper-sgft.md) — 冻结仿真价值函数作为势函数，缩短在线真实RL的有效搜索视野，以短模型滚动适应低层动力学错设。
- 冻结仿真策略 + 低秩残差（LoRA）+ 安全壳的收尾范式；只改执行映射不改任务意图的少样本动力学对齐
- 关键词：[真机安全 RL 微调](../wiki/concepts/safe-real-world-rl-fine-tuning.md)、[ASRC（有限真机异步仿真—实机同策略训练）](../wiki/entities/paper-asrc-sim-real-cotraining.md)（清华/华为，arXiv:2612.16584）、[SLowRL](../wiki/entities/paper-slowrl-safe-lora-locomotion-sim2real.md)、[FADA](../wiki/entities/paper-fada-humanoid.md)、[LIFT](../wiki/entities/lift-humanoid.md)、[SplitAdapter](../wiki/entities/paper-splitadapter-load-aware-loco-manipulation.md)

- [ShadowMimic：冻结本体响应模型做真机维护](../wiki/entities/paper-shadowmimic.md) — 短时延迟在线补偿，持续的执行器或惯量偏差走日志辨识、离线重训与回归；低地面摩擦另做诊断。
- [URA / WAV](../wiki/entities/paper-ura-humanoid.md) — 读懂真机日志校准动力学、机外更新已有跟踪器与留出动作复测的闭环。分别核算采集时长与 GPU 更新时长。
- [WMsysID](../wiki/entities/paper-wmsysid.md) — 从真机短窗异步估计摩擦与左右手负载，把估计值和不确定度送给条件策略，并用固定中点作对照。

**方向 B：Real2Sim 与数字孪生**
- [ASID：主动探索辨识仿真参数](../wiki/entities/paper-asid.md) — 先在粗略模拟器训练信息性探索策略，再用一次真机探索辨识物理参数，更新模拟器优化下游任务策略。
- 从单目/真机视频构造接触动力学可信的仿真资产与 digital cousins，反向补齐仿真侧；本方向的完整展开见 [Real2Sim 纵深](depth-real2sim.md)（本路线的反向补集）
- [EVA：从虚拟练习到真机经验回流](../wiki/entities/paper-eva-self-improving-embodied-agents.md) — 阶段 5 的综述参考；对照冷启动证据和上线后的仿真再校准，不把概念路线当成已验证部署协议。
- 关键词：[CRISP](../wiki/methods/crisp-real2sim.md)、[SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md)、[PhysX-Omni](../wiki/entities/physx-omni.md)

**方向 C：评测基础设施与 sim-vs-real 评测 gap**
- 可信仿真作为闭环评测基础设施：real-to-sim 相关性、可复现性 vs 真实代表性的取舍
- 关键词：[仿真评测基础设施](../wiki/concepts/simulation-evaluation-infrastructure.md)、[Sim vs Real 评测 gap](../wiki/concepts/sim-vs-real-eval-gap.md)、[Genesis World 1.0](../wiki/entities/genesis-world-10.md)

**方向 D：跨具身迁移与整机栈汇合**
- 换机体后是否需要重跨 domain gap；sim2real 在 VLA / BFM 整机栈中的位置
- 关键词：[跨具身策略迁移选型指南](../wiki/queries/cross-embodiment-transfer-strategy.md)、[RL 纵深](depth-rl-locomotion.md)、[BFM 纵深](depth-bfm.md)、[VLA 纵深](depth-vla.md)

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 域差画像与方法三分 | [Sim2Real](../wiki/concepts/sim2real.md) |
| Stage 1 | 资产与执行器对齐 | [System Identification](../wiki/concepts/system-identification.md) |
| Stage 2 | 训练期鲁棒化 | [Domain Randomization](../wiki/concepts/domain-randomization.md) |
| Stage 3 | 感知与视觉迁移 | [GR00T-VisualSim2Real](../wiki/entities/gr00t-visual-sim2real.md) |
| Stage 4 | 部署工程闭环 | [Sim2Real Checklist](../wiki/queries/sim2real-checklist.md) |
| Stage 5 | 真机适应 / Real2Sim / 评测 | [真机安全 RL 微调](../wiki/concepts/safe-real-world-rl-fine-tuning.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)（本路线是 L6 的展开版）
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [RL 运动控制](depth-rl-locomotion.md) — 本路线最常见的策略训练上游
  - [Real2Sim](depth-real2sim.md) — 反向补集：修仿真资产 vs 把策略搬上真机
  - [机器人建模与数字孪生](depth-robot-modeling-digital-twin.md) — 上游正向建模与 V&V 标定底座（Stage 1 执行器与模型对齐直接消费其标定资产）
  - [具身测评](depth-embodied-eval.md) — sim↔real 校准与评测 gap
  - [力矩电机设计](depth-torque-motor-design.md) — 执行器层 gap 的硬件源头
  - [AI 竞速无人机](depth-drone-racing.md) — 残差气动辨识 + 感知延迟分布对齐实操（Swift / MonoRace）
  - [AI 竞速赛车](depth-car-racing.md) — CMA-ES 轮胎刚度/摩擦辨识（F1TENTH `TunerCar`）与低秩残差过弯适配（RACER）
  - [跨具身迁移](depth-cross-embodiment.md) — 同本体动力学/视觉对齐与跨本体策略迁移的边界对照
  - [火箭回收控制](depth-rocket-landing.md) — 质心/气动参数辨识与半实物全剖面迁移对照

## 参考来源

- [Sim2Real 概念页](../wiki/concepts/sim2real.md) 与 [Sim2Real 方法横向对比](../wiki/comparisons/sim2real-approaches.md)
- Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World* (2017, [arXiv:1703.06907](https://arxiv.org/abs/1703.06907))
- [RMA: Rapid Motor Adaptation for Legged Robots](https://arxiv.org/abs/2107.04034) — RMA（RSS 2021）
- [Xbotics-Embodied-Guide（Xbotics 社区具身智能学习指南）](../wiki/entities/xbotics-embodied-guide.md) — Sim2Real 学习导航（上游只提供路线与示例，不是完整可运行 SOP）
- [SAGE: Sim2Real Actuator Gap Estimator](https://github.com/isaac-sim2real/sage) — 执行器层 gap 度量工具链
- [Train an SO-101 Robot From Sim-to-Real With NVIDIA Isaac](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/index.html) — DR / Co-training / Cosmos / SAGE+GapONet 四类策略对照
- Tobin et al. 2017（Domain Randomization 奠基）；Peng et al. 2018（Dynamics Randomization）

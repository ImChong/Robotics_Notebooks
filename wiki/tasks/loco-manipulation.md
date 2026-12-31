---
type: task
tags: [loco-manipulation, humanoid, whole-body, manipulation, locomotion]
status: complete
summary: "Loco-Manipulation 关注机器人边移动边操作的全身协调问题。2025-2026 年的趋势正从分层控制扩展到生成模型、VLA 与触觉增强的统一全身感知控制。"
updated: 2026-12-31
original:
  - ../../sources/papers/humanoid_loco_manipulation_survey_reading_arxiv_2501_02116.md
sources:
  - ../../sources/papers/pivot_arxiv_2611_36906.md
  - ../../sources/papers/pgx_arxiv_2611_26596.md
  - ../../sources/papers/locomanilab_arxiv_2610_30876.md
  - ../../sources/sites/locomanilab-project.md
  - ../../sources/papers/whole_body_dexterity_arxiv_2610_22184.md
  - ../../sources/sites/wholebodydex-project.md
  - ../../sources/papers/cowboy_arxiv_2610_28948.md
  - ../../sources/sites/cowboy-manip.md
  - ../../sources/papers/precise_se3_end_effector_tracking_resgac_arxiv_2610_09479.md
  - ../../sources/blogs/figure_ai_helix_25_zero_shot_30_home_generalization.md
  - ../../sources/papers/roboreact_arxiv_2608_03387.md
  - ../../sources/papers/smpc2rl_arxiv_2608_12063.md
  - ../../sources/papers/lucid_arxiv_2608_07746.md
  - ../../sources/papers/fwbc_vla_arxiv_2609_03889.md
  - ../../sources/papers/agile_arxiv_2603_20147.md
  - ../../sources/papers/pot_vla_arxiv_2607_18016.md
  - ../../sources/papers/faro_arxiv_2607_18362.md
  - ../../sources/papers/fastgrasp_arxiv_2604_12879.md
  - ../../sources/blogs/wechat_embodied_ai_lab_loco_manip_8_papers_survey.md
  - ../../sources/papers/loco_manip_8_papers_catalog.md
  - ../../sources/papers/dit4dit_arxiv_2603_10448.md
  - ../../sources/papers/motionwam_arxiv_2606_09215.md
  - ../../sources/papers/omega0_arxiv_2608_06375.md
  - ../../sources/papers/fiber_arxiv_2610_24675.md
  - ../../sources/sites/fiber.md
  - ../../sources/repos/fiber.md
  - ../../sources/papers/motiondisco_arxiv_2606_06139.md
  - ../../sources/papers/halomi_arxiv_2606_18772.md
  - ../../sources/papers/egoalign_arxiv_2609_38046.md
  - ../../sources/papers/coordex_arxiv_2606_23680.md
  - ../../sources/papers/mpc_rl_arxiv_2606_05687.md
  - ../../sources/papers/pilot_arxiv_2601_17440.md
  - ../../sources/papers/teleoperation.md
  - ../../sources/papers/diffusion_and_gen.md
  - ../../sources/papers/humanoid_touch_dream.md
  - ../../sources/repos/isaaclab_decoupled_wbc.md
  - ../../sources/papers/exoactor.md
  - ../../sources/papers/doorman_opening_sim2real_arxiv_2512_01061.md
  - ../../sources/papers/video2door_traversal_arxiv_2608_20251.md
  - ../../sources/papers/interprior_arxiv_2602_06035.md
  - ../../sources/papers/legs_arxiv_2606_01458.md
  - ../../sources/blogs/current_robotics_curr0_loco_dexterous_manipulation.md
  - ../../sources/blogs/current_robotics_currentworld.md
  - ../../sources/papers/splitadapter_arxiv_2606_03297.md
  - ../../sources/repos/awesome-humanoid-robot-learning.md
  - ../../sources/papers/omniretarget_arxiv_2509_26633.md
  - ../../sources/papers/resmimic_arxiv_2510_05070.md
  - ../../sources/papers/visualmimic_arxiv_2509_20322.md
  - ../../sources/papers/dreammimic_arxiv_2608_22278.md
  - ../../sources/papers/cwi_arxiv_2606_27676.md
  - ../../sources/papers/omnicontact_arxiv_2606_26201.md
  - ../../sources/papers/abot_m05_arxiv_2607_00678.md
  - ../../sources/blogs/flexion_reflect_v1_0.md
  - ../../sources/papers/humanoidmimicgen_arxiv_2605_27724.md
  - ../../sources/papers/3d_ic_icml_2026.md
  - ../../sources/blogs/gemini_robotics_2_whole_body.md
  - ../../sources/blogs/symbiosis_dpc_direct_perception_control.md
  - ../../sources/sites/symbiosis-robotics-dpc.md
  - ../../sources/sites/workhorse.md
  - ../../sources/papers/workhorse_arxiv_2610_09117.md
  - ../../sources/papers/rfpo_arxiv_2610_10453.md
  - ../../sources/papers/hulk_arxiv_2610_08970.md
  - ../../sources/papers/oclo_arxiv_2610_05678.md
  - ../../sources/papers/roboduet_arxiv_2403_17367.md
  - ../../sources/sites/roboduet.md
  - ../../sources/repos/roboduet.md
  - ../../sources/repos/roboduet_deployment.md
---

# Loco-Manipulation (移动操作)

**移动操作（Loco-Manipulation）**：机器人在运动（行走/移动）的同时执行操作任务（抓取/推动/交互），要求同时具备行走能力和上肢操作能力。

## 一句话定义

让机器人**边走边动手**——不是先停下来再操作，而是行走和操作在动力学层面高度耦合、在控制层面完全协调。

## 术语辨析：Loco-Manipulation vs Mobile Manipulation

两个术语在中文里常被同译为"移动操作"，但学术社区的默认所指不同：

| | Mobile Manipulation | Loco-Manipulation |
|------|---------------------|-------------------|
| 移动方式 | 通常为**轮式底座** + 机械臂（Stretch / Fetch / Mobile ALOHA / TidyBot） | **腿式**平台（人形 / 四足），行走本身就是不稳定的动力学控制问题 |
| 动力学耦合 | 底座与臂基本解耦，底座不会摔倒 | 手臂用力扰动质心平衡、步态振动扰动末端精度，**全身强耦合** |
| 核心问题 | 导航–操作协调、底座停靠位姿、OVMM、长时程任务规划 | 全身控制（WBC）、足端 + 末端并发接触管理、平衡 |
| 所属社区 | 具身智能 / 导航规划 | 腿足运动控制 / RL / WBC |

二者关系：loco-manipulation 可视为 mobile manipulation 在腿式平台上的特化——移动能力从"底盘导航"换成"动态行走"后，问题重心从任务规划下沉到全身动力学协调。

轮式移动操作的系统级实例见 [BEHAVIOR Robot Suite](../entities/behavior-robot-suite.md)：JoyLo 提供全身遥操作数据入口，WB-VIMA 学习底盘、躯干和双臂的协同动作。

**本页约定**：
- 中文"移动操作"作为 **Loco-Manipulation** 的译名与统称使用；本页以腿式（人形）loco-manipulation 为主线。
- 少量轮式 / 移动底座工作（[ABot-M0.5](../entities/paper-abot-m05-mobile-manipulation-wam.md)、[FastGrasp](../entities/paper-fastgrasp-mobile-dexterous-grasping.md)、[3D-IC](../entities/paper-3d-ic-joint-navigation-manipulation-planning.md) 等）按学术定义属 mobile manipulation，因方法论相通收录进本页对应技术路线（ABot-M0.5 在[世界–动作模型](#世界-动作模型-用未来预测驱动全身动作)组，FastGrasp / 3D-IC 在[轮式 / 移动底座对照](#轮式-移动底座对照-学术定义属-mobile-manipulation)组），小节内已标注"轮式 / 移动底座"；实体层用 `mobile-manipulation` tag 区分。
- 系统学习路径见 [Loco-Manipulation 纵深路线](../../roadmap/depth-loco-manipulation.md)。
- **双人形机器人共载：** [PIVOT](../entities/paper-pivot-cooperative-humanoid-transport.md) 用共享载荷坐标系融合双机观测，并联合规划载荷及两个载体姿态；真机评估应区分完成率、无环境接触完成率和耗时。
- **长程任务执行接口：** [PGX：Physically Grounded Execution](../entities/paper-pgx-2611-26596.md) 将任务进度交给物理谓词 FSM，VLA 只负责操作阶段，WCL 在世界坐标系保持站位和精密接触目标；应区分同权重消融与技能重训的结果。
- **机构演示跟踪：** [STRIDER（X-Humanoid）](../entities/paper-strider-multi-gait-loco-manip.md) 公开 **multi-gait stepping + 分层 3D loco-manip** demo（2026-09，尚无论文）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 统一分配行走与上肢任务的协调层 |
| VLA | Vision-Language-Action | 高层语义/任务接口，低层全身执行 |
| MPC | Model Predictive Control | 滚动优化质心/接触的经典分层路线 |
| HLC | High-Level Control | 给出末端或技能目标的上层模块 |
| LLC | Low-Level Control | 跟踪全身参考或力矩的底层策略 |

## 为什么重要

- 人形/足式机器人要进入家庭、工厂、仓储等场景，必须能在移动中操作物体；行走与操作被拆开处理（行走时上身固定、操作时下身不动）是早期框架的做法，限制了任务范围（综述 arXiv:2501.02116 §II）。
- 人形重心高、支撑区小，上肢运动与外部物体载荷会直接扰动平衡，因此这是人形从实验室走向通用场景的关键瓶颈之一。
- 类人形态可利用人类视频、动捕等数据获得技能，使 loco-manipulation 成为连接 VLA、生成模型与全身控制的汇合点。

## 全身协调流程总览

```mermaid
flowchart TD
  L[行走与平衡<br/>步态 / 落脚 / 质心]
  M[上肢操作<br/>抓取 / 推 / 端持]
  C[全身协调层<br/>WBC / MPC / RL 分层 / 生成式序列 / VLA]
  O[统一力矩或参考轨迹输出]

  L --> C
  M --> C --> O
```

- **近期无示范姿态补全路线：** [OCLO](../entities/paper-oclo-online-posture-compliant-loco-manipulation.md)（UCSD / Yonsei，arXiv:2610.05678）以双末端目标为接口，解析可达性先验在线补骨盆/躯干姿态，并用弹簧-阻尼参考偏移学习全身顺应；其“dataset-free”指不使用人体动作数据，而非免除策略训练。代码/数据状态待项目页核实。

## 核心挑战

### 攀爬与易碎物维护评测

[Fiatlux](../entities/paper-fiatlux.md)把 G1 搬梯、上下梯、换灯与旧灯处置连接为十二子任务，并分别评分进度、成功和物品完整性。代码/仿真数据已公开；八个非攀爬子任务有成功遥操作，四个攀爬子任务仍缺通过门控的示范。优先把**梯上站稳、从地面上梯、持物下梯、完整任务切换**作为不同验收项。

### 1. 全身动力学耦合
手臂运动会干扰质心平衡，步态振动会干扰操作精度。**独立优化行走和操作再简单合并通常无法实现复杂动作。**

### 2. 接触丰富与多约束
涉及足端地形接触与末端物体接触的并发管理，接触序列的规划空间巨大。

**全身接触重定位实例：** [Whole-Body Dexterity](../entities/paper-whole-body-dexterity.md) 将手臂和躯干用作物体支撑面，通过学习接触区域之间的转换，在 Unitree G1 上完成箱体腋下夹持、搬运和放置。

**视频驱动的人形搬运：** [MOVER](../entities/paper-mover-humanoid-carrying.md) 将人类搬运视频重定向并扩增为物体/接触参考，再通过三阶段 RL、DAgger-PPO 与 QuatNet 迁移到天工 3.0 的 RGB-D 无动捕搬运；视觉真机每个摆放点仅 10 次测试。

### 3. 高动态与精细度平衡
在进行跑酷或球类运动（高动态）的同时，需要保持末端对物体（球拍、托盘）的精密控制。产业侧 [Skild Physical Self-Play](../entities/skild-physical-self-play.md) 以 **Isaac Sim 人形足球自博弈** 演示 **score-only RL** 涌现运球/铲球并 Sim2Real（闭源、无公开 benchmark）。

## 技术路线演进 (2024-2026)

下面 32 条路线按「**控制栈的哪一层被替换、动作与数据从哪来**」分 7 组；分组是本页阅读编排，不是学界公认 taxonomy，每条路线的方法归属仍以其自身描述为准。

| 分组 | 这一组在回答什么 | 代表路线 |
|------|------------------|----------|
| [分层控制与接触规划](#分层控制与接触规划-经典栈-mpc-rl-接口诊断) | 谁给目标、谁做执行，接触序列怎么搜 | 经典分层 / MPC-over-RL / MotionDisco / FARO |
| [感知统一低层控制器](#感知统一低层控制器-地形-载荷与攀爬) | 低层要不要自己看地形与载荷 | PILOT / RPL / LadderMan |
| [冻结先验之上](#冻结先验之上-模仿-残差与在线适配) | 已有全身先验时，任务能力怎么叠加 | VisualMimic / ResMimic / SplitAdapter / CoorDex |
| [生成式与 VLA 全身基础模型](#生成式与-vla-全身基础模型) | 语义指令怎么落到全身动作 | 统一生成式 / VLA 路线 / POT-VLA |
| [世界–动作模型](#世界-动作模型-用未来预测驱动全身动作) | 预测未来能不能换来更好的动作 | DiT4DiT / MotionWAM / ABot-M0.5 / LUCID |
| [数据入口](#数据入口-无机器人示范-视频生成与合成演示) | 一小时可用全身数据从哪来 | ExoActor / BifrostUMI / LEGS / Curr-0 |
| [轮式 / 移动底座对照](#轮式-移动底座对照-学术定义属-mobile-manipulation) | 换成轮式底座后问题重心怎么变 | FastGrasp / 3D-IC |

### 分层控制与接触规划：经典栈、MPC × RL、接口诊断

共同点是**接口写在高层与低层之间**：高层给目标或接触计划，低层做全身执行；难点在接触序列怎么搜、分层接口本身可不可靠。

#### 经典分层路线 (Modular/Hierarchical)
- **HLC (高层控制)**：VLA 或 RL 给出末端轨迹目标。
- **LLC (底层控制)**：WBC + MPC 负责全身执行。
- **代表作**：Humanoid Hanoi (2026), HiWET (2026)。
- **双策略协作全身控制（RoboDuet，2025）**：四足平台挂载 ARX5 机械臂，以独立的 locomotion policy 与 arm policy 协作；先训练稳健盲行走，再联合训练移动操作。loco policy 会根据 arm policy 的指令调整动作。论文报告 Go1+ARX5 训练策略零样本迁移到 Go2+ARX5，并在较难移动操作任务上比 AFB+ID 基线高 23% 成功率。详见 [RoboDuet 项目实体](../entities/paper-roboduet-loco-manipulation.md)。

- **ALORE（2026，T-RO）**：B2 + Z1 固定低层 WBC，在多物体已抓持训练环境学平面物体速度；上层 TAMP 与运动规划串联，32 次连续椅子重排使用动捕，单椅约 40 m 才是机载感知（仍含 AprilTag）。公开代码默认规划器与论文有差异，详见 [ALORE](../entities/paper-alore.md)。

#### 反向层级架构 (MPC-over-RL)
- **核心**：底层使用通用的 RL WBC 策略（如 Relic）提供稳定的运动基座；高层使用基于采样的 MPC（如 CEM）在底层策略的命令空间内进行在线规划。
- **代表作**：[Sumo](../methods/sumo.md) (2026) 实现了 Spot 和 G1 操纵比自身更重、更大的物体（如扶起轮胎、拖拽大型护栏）。
- **离线对照（同实验室）：** [SMPC-to-RL](../entities/paper-smpc2rl-loco-manipulation.md)（RAI/TUM/ETH，arXiv:2608.12063）把 SMPC **只放在仿真当专家数据机**，再用稀疏奖励 FastTD3 训高层；低层仍是冻结 ReLIC。Spot 推箱/扶胎/滚胎与 G1 推箱真机可部署，策略比教师更快；**截至 2026-08-17 未开源**（judo 只是对照工具箱）。与 Sumo 的差别是 **在线规划 vs 离线教书**。

#### 训练期质心 MPC 地标奖励 + 部署期纯 RL（CD-MPC · πⁿ MPC）
- **核心**：**训练时** 用 **质心动力学 MPC（CD-MPC）** 批求解预测轨迹，转为 **landmark guidance reward** 监督 PPO；**部署时** 仅 MLP 关节策略（无在线 MPC）；配套 **[πⁿ MPC](../methods/pi-mpc.md)** 实现长时域 × 数千环境 GPU 批 ADMM。
- **代表作**：[KINO](../entities/paper-kino.md)（ETH Coros，arXiv:2609.18869）— VLM 选 **whole-body keyframe** → 场景重定向 → RL WBC；G1 pickup/transport/place；saliency 采样 **44%→92%**；代码待发布。
- **Cluttered 持物穿越（势场 + dual-agent RL）：** [HOTICE](../entities/paper-hotice.md)（USC，arXiv:2609.25363）— **HOD-PF** 解耦人形/物体避障引导 + 上下身 dual-agent + 75→1 specialist 蒸馏；MuJoCo **88.5%** SR、G1 真机 side/overhead/ground **6/6·5/6·5/6**；代码待发布。
- **代表作**：[MPC-RL](../entities/paper-mpc-rl-humanoid-locomotion-manipulation.md) (Caltech/JHU, 2026, arXiv:2606.05687) — Themis 真机行走、推恢复、未知负重与 **290 kg 推车** loco-manipulation；[junhengl/mpc-rl](https://github.com/junhengl/mpc-rl) 开源。

#### LLM 引导程序搜索 + 接触显式轨迹优化（Motion Discovery · 无示范）
- **核心**：把长时程 loco-manip 拆成 **离散接触模式序列** 的程序搜索问题；**LLM 进化式变异** Python 接触计划（`walk` / `append_mode` 等 API），由 **顺序运动学剪枝 + kinodynamic TO** 评分并返回 **文本失败反馈** 闭环指导下一轮变异；发现轨迹经 **DeepMimic 式 RL 跟踪** 在真机零样本部署——**不依赖遥操作或人体重定向**。
- **代表作**：[MotionDisco](../entities/paper-motiondisco-extreme-humanoid-loco-manipulation.md) (TUM / NYU / CMU, 2026, arXiv:2606.06139) — **8** 项任务（攀台、穿障、桌下取放等）；相对单次 LLM 调用，进化搜索 + 文本反馈显著提高有效接触计划比例；**G1** 真机据作者称首个完全由自动化进化搜索发现并执行的长时程 loco-manipulation。

#### 嵌套可行性剪枝加速接触模式搜索（FARO）
- **核心**：给定候选接触模式序列，用 **mode/edge IK → KSO → 全动力学 TO** 的嵌套必要检验早停不可行分支，并缓存 mode/edge 结果；同一模块可接 **可行性引导树搜索、LLM 计划采样、人类指定计划**，产物经 RL 跟踪上真机。
- **代表作**：[FARO](../entities/paper-faro-feasibility-aware-robot-motion-optimization.md) (TUM MIRMI / CMU, 2026, arXiv:2607.18362) — Hard box-placement 上 **M,E,KSO** 平均 **26.4** 解 vs TO-only **0**；KSO 相对 TO 约 **100×** 加速且作过滤器 **FNR≈0**；与 MotionDisco 同团队谱系、互补「剪枝层级 vs 进化程序发现」。

#### 分层 policy–GMT 接口基准（HumanoidArena · 双 tracker 扰动诊断）
- **核心**：将 egocentric 全身学习表述为 **高层策略 → 40D 中间全身动作 → 低层 GMT**；在 **7 项下肢关键 HOI/HSI** 上，从 **视觉/语义/执行扰动** 与 **TWIST2↔SONIC 跨 GMT** 两轴诊断 **policy–tracker 接口**——而非只报端到端成功率。
- **代表作**：[HumanoidArena](../entities/paper-humanoidarena.md) (HKUST-GZ 等, 2026, arXiv:2606.17833) — PICO+GMR 采集 → Isaac Lab NPZ → LeRobot 训练；**代码/数据/模型已开源**（multicam 待发布）；实验显示分层控制能解多样腿关键交互，但 **性能强 tracker 条件化**、**跨 GMT 迁移脆弱**。

### 感知统一低层控制器：地形、载荷与攀爬

把感知直接塞进低层：单策略吃高程图/多向深度并输出全身指令，给上层 VLA、遥操作或分层 RL 留一个稳健的 loco-manip API。

#### 感知统一低层 LLC（单阶段全身 RL + 高程图）
- **核心**：**单策略 PPO** 同时输出 **行走与上肢** 力矩/关节目标；机载 **LiDAR 高程图** 经 **跨模态编码**（本体预测 + 注意力地形）进入 **MoE** 全身 actor；上肢 **残差** 跟踪 $q^{\mathrm{upper}^*}$；**渐进命令课程** 替代 MoCap，作为上层 VLA/遥操作/分层 RL 的 **稳健低层 API**。
- **代表作**：[PILOT](../entities/paper-pilot-perceptive-loco-manipulation.md) (上海交大, 2026, arXiv:2601.17440) — G1 真机楼梯/高台等非结构化 **loco-manipulation**；相对 HOMIE/FALCON/AMO 跟踪误差更低；全地形 stumble 消融验证感知、注意力与 MoE。

#### 多向深度感知行走 + 载荷（FALCON 解耦 + 分地形蒸馏）
- **核心**：**FALCON 式双智能体**（下身条件 **多视角深度**，上身 **盲策略**）；Stage 1 用 **特权高程图** 训 **分地形专家** 并加 **末端力课程** 面向载荷；Stage 2 **DAgger** 蒸馏为统一深度 Transformer，辅以 **DFSV**（速度选相机）与 **RSM**（窄地形泛化）；配套 **Warp 多深度射线渲染** 降低训练成本。
- **代表作**：[RPL](../entities/paper-rpl-robust-humanoid-perceptive-locomotion.md) (Amazon FAR, 2026, arXiv:2602.03002) — G1 **前后双深度** 双向楼梯/坡/垫脚石；**2 kg 载荷** loco-manipulation；相对单前向深度方法强调 **多向与非对称感知**。

#### 梯上稳定操作（攀爬策略 + 双智能体遥操作）
- **核心**：先学 **深度 visuomotor 攀爬策略** 到梯顶；再训 **双智能体 manipulation**——下身 $\pi^l$ 维持梯子接触与骨盆姿态，上身 $\pi^u$ 跟踪 VR 遥操作目标；相对现成 **全身遥操作**（如 TWIST2）在梯顶切换后更不易失稳。
- **代表作**：[LadderMan](../entities/paper-ladderman-humanoid-perceptive-ladder-climbing.md) (Amazon FAR 等, 2026, arXiv:2606.05873) — G1 **零样本 sim-to-real** 多样梯子双向攀爬；梯顶 **调画 / 换灯泡 / 高处递箱**；深度经 **VFM + RFM** 桥接真机。

### 冻结先验之上：模仿、残差与在线适配

共同前提是**不从零学平衡与步态**——先有全身跟踪器、WBC 或 AMP 先验，再用残差、适配器或复合模仿把任务能力叠上去。

#### Counterfactual V2V + 接触锚定 Real2Sim2Real（深度 + 摇杆 carry）
- **核心**：**Video-to-video** 在少量真人 seed 上合成 **counterfactual 人–物交互**（换物体且人的行为随 affordance 变）；**CRISP 类 Real2Sim** 扩展动态物体，**接触锚** 贯穿 pose 优化、重定向与 RL；**co-tracking teacher** → **DAgger+PPO** 蒸馏为 **机载深度 + 摇杆** 统一策略，**无 MOCAP/参考 motion**。
- **代表作**：[PRISM](../entities/paper-prism-real2sim2real.md) (Amazon FAR×Berkeley×Stanford×CMU, CoRL 2026, arXiv:2609.38172) — 4 seed→256 V2V；G1 真机 **20+ 物体** zero-shot pick–carry–drop；相对 OMOMO-only 在 PRISM OOD **12.5%→72.92%**；项目页 Code 链 **待公开**（入库日 GitHub 404）。

#### 视觉分层 Sim2Real（Keypoint Tracker + Depth Visuomotor）
- **核心**：**任务无关低层** 从人类动作蒸馏 **关键点跟踪器**（motion teacher → keypoint student）；**任务专用高层** 从特权物体状态教师蒸馏 **egocentric 深度 visuomotor 生成器**；接口为 root + 头/双手/双足共 5 点，共享低层、逐任务训高层。
- **稳定技巧**：低层训时命令噪声；高层动作 clip 到人类动作空间（HMS）；仿真深度 heavy masking 抗 visual gap。
- **代表作**：[VisualMimic](../entities/paper-notebook-visualmimic.md) (Stanford, 2025, arXiv:2509.20322) — 真机零样本 **push / lift / kick / dribble**；**3.8 kg** 大箱全身 push 与 **户外** 泛化；相对 [TWIST](../entities/paper-twist.md) 补视觉、[VideoMimic](../entities/videomimic.md) 补 loco-manip、[VIRAL](../entities/paper-viral-humanoid-visual-sim2real.md) 走 **关键点+深度** 而非 RGB 大规模蒸馏。
- **世界模型辅助蒸馏对照**：[DreamMimic](../entities/paper-dreammimic.md) (Independent / 清华, IROS 2026, arXiv:2608.22278) — RSSM 潜对齐 + PCG 把 InterMimic 特权教师蒸成深度+分割学生；OMOMO Succ. **92.2%**；**无真机、代码 Coming soon**。与 VisualMimic 的差别是 **关键点分层 vs 端到端 RSSM 学生**。

#### 身体图式上的视觉模仿（BSP）
- [BSP](../entities/paper-body-schema-policy.md) 将关节与连杆布置在机器人运动学树上，各身体部位读取视觉 patch 后去噪自身动作；仍用独立低层执行。和 VLA 对照时应区分任务专用模仿与通用语义能力，也要核对低层命令是否保留关节语义。

#### 残差与自适应学习 (Residual & Adaptive)
- **核心**：在 **预训练全身先验**（GMT、WBC 等）或高层规划输出之上，用轻量 RL 学习 **残差修正**，注入物体条件、地形或扰动补偿，避免每条任务从零学平衡与步态。
- **代表作**：[ResMimic](../entities/paper-resmimic.md) (Amazon FAR, 2025, arXiv:2510.05070) — **GMT 预训练 + 物体条件残差**、点云/接触奖励与虚拟力课程，G1 真机 **4.5–5.5 kg** 全身接触搬运；[SteadyTray](../entities/paper-notebook-steadytray.md) (UCSD, 2026, arXiv:2603.10306) — **ReST-RL 托盘残差平衡**，G1 真机零样本 sim-to-real，**已开源**；[LocoWM](../entities/paper-locowm.md) (CASIA 等, 2026, arXiv:2609.39179) — **WM 预测 substate 的 preactive 残差**，主实验 **Go2-W** 背载平台真机三类精度任务，附录 G1 托盘仿真 **94.1%**，**已开源**；SEEC (2025)。 [ResGAC](../entities/paper-resgac-precise-se3-end-effector-tracking.md) (UC Berkeley / Amazon FAR / CMU, 2026, arXiv:2610.09479) — **几何导纳控制 + 残差 RL** 联合跟踪双手 SE(3)，以 G1 真机验证站立、移动基座与行走干扰下的精度；项目页未提供公开代码。

#### 触觉增强的行为克隆路线 (Touch-Aware BC)
- **核心**：把接触信号纳入全身操作策略训练，而不是只依赖视觉与本体感受。
- **代表作**：[Humanoid Touch Dream](../entities/paper-humanoid-touch-dream.md) / [HTD 方法](../methods/humanoid-transformer-touch-dreaming.md) (IROS 2026) 使用 [解耦 WBC / LBC](../entities/paper-humanoid-touch-dream.md) 保持全身稳定，并在模仿学习中预测未来手部力和触觉 latent，提升插入、折叠、工具使用和端杯移动等接触丰富任务的成功率。WBC 训练与 G1 部署已开源；HTD 策略代码截至 2026-09-03 仍待发布。

#### DP 规划器 + RL 跟踪器联合微调（REFINE-DP · 规划–控制同分布）
- **核心**：高层 **Diffusion Policy** 只出 **基座速度 + 双手 SE(3)** 笛卡尔动作块；低层 **RL loco-manip**（足端落点 + 手姿跟踪）转关节参考；再用 **DPPO/PPO 联合微调** 两者，缩小规划命令与跟踪器输入的分布错配——相对「只扩示教」或「冻结 DP + 残差 RL」。
- **代表作**：[REFINE-DP](../entities/paper-loco-manip-161-157-refine-dp.md) (Georgia Tech, IEEE RA-L / arXiv:2603.13707) — Booster T1 开门/长程搬箱等；仿真 **>90%** SR，约 **50** 条遥操作微调 ≈ 纯预训练 **1000** 条；真机 Task1–3 约 **70% / 50% / 75%**（N=20）；**训练代码截至 2026-08-02 未开源**。

#### 冻结策略 + 因子化在线适配（负载 × 动力学解耦）
- **核心**：先 **AMP/RL 预训练** 全身搬箱策略并 **冻结**；再用 **观测–动作历史** 学 **物体/负载** 与 **动力学** 双 latent，以 **分裂世界模型预测** + **GRL 交叉对抗** 减少混编，经 **分层 FiLM** 注入冻结网络；面向 **质量/搬放高度** 变化与 sim–real 动力学差的 **零样本真机** 部署。
- **代表作**：[SplitAdapter](../entities/paper-splitadapter-load-aware-loco-manipulation.md) (Samsung, 2026, arXiv:2606.03297) — 在 PhysHSI 类基策略上，MuJoCo sim-to-sim **86/90** vs **71/90** Full-task；G1 真机 **96.3%** vs **59.3%**，**6 kg** 与 **0 cm 地面搬起** 增益最大。

#### 协调 body–hand 潜先验 + 连续 dexterous 残差 RL（CoorDex）
- **核心**：反对 **停走式** loco-manip 与 **夹爪级** 末端接口；将 **29-DoF 全身** 与 **20-DoF 五指手** 分别训成 **privileged tracking teacher → VAE 蒸馏的冻结潜先验**（body 16-D / hand 12-D），下游 PPO 在潜空间输出 **协调残差**——**共享任务上下文 trunk + 分体 body/hand 头**，而非单 MLP 或全关节探索。
- **不对称先验：** body prior 负责步态、躯干与 **腕位涌现**；**wrist-stabilized hand prior** 在仿真中运动学固定腕、只学指协调，避免手潜码容量被 6D 腕运动占用。
- **代表作**：[CoorDex](../entities/paper-coordex-dexterous-humanoid-loco-manipulation.md) (UNC / Berkeley, 2026, arXiv:2606.23680) — Isaac Lab **G1+WUJI** 仿真 **边走边抓瓶（55%）/ 后退开门（66%）/ 转身持物（89%）**；WalkGrab 消融：关节空间 PPO 与 Monolithic 潜残差在同奖励下 **0%**，凸显 **潜接口 + body–hand 结构** 必要性；真机视频为 **G1+Dex3-1** 轨迹回放定性验证。

#### 复合全身模仿：上身全库 + 下身双 AMP + 多 critic（CWI）
- **核心**：**不解耦成两个策略**，而是 **按角色解耦 MoCap**——**AMASS 上身全库** 保留多样操作参考（基座系、未过滤），**精选行走/蹲起小库** 经 **双 AMP 判别器** 提供稳定下身风格先验；**multi-critic PPO** 分离 locomotion / manipulation / style 优势估计；**师生蒸馏** 将稠密上身 teacher 压到 **双手 9D keypoint + 速度/身高** 部署接口。
- **代表作**：[CWI](../entities/paper-cwi-composite-humanoid-whole-body-imitation.md) (LimX / HKU / SUSTech / HKUST / ZJU-UIUC, 2026, arXiv:2606.27676) — **LimX Oli** 31-DoF 仿真优于重实现 HOVER*/FALCON*/HOMIE*；真机拧盖/开门/搬箱等；**Meta Quest VR** 无全身 MoCap；消融：去蒸馏手端误差 **42.9→173.2 mm**，去 AMP 风格 DTW **0.45→1.41**。

### 生成式与 VLA 全身基础模型

把全身动作当成可生成的序列或 token：扩散 / 流匹配负责多模态运动，VLA 负责语义接口，长时程再用对象状态闭环兜底。

#### 统一生成式路线 (Unified Generative)
- **核心**：利用扩散模型（Diffusion）或概率流（Flow Matching）生成物理可行的全身运动序列。
- **特点**：天然支持多模态，能够生成极其自然的全身协调动作。
- **代表作**：SafeFlow (2026), DreamControl (2025), BeyondMimic (2025)。

#### 基础模型路线 (Foundation Models / VLA)
- **核心**：将视觉、语言和全身动作（Whole-body Actions）映射到统一的 Token 空间。
- **趋势**：强调从互联网规模的人类视频中学习，而非依赖昂贵的机器人演示。
- **代表作**：Ψ₀ (2026), WholeBodyVLA (2025), SENTINEL (2025), [DAJI](../entities/paper-daji-anticipatory-joint-intent.md)（2026，语言条件预期关节意图接口）；[OpenHLM](../entities/paper-loco-manip-161-154-openhlm.md)（2026，关节级全身遥操作 + π₀.₅ 系 VLA + HuMI 共训的全身原生配方，**已开源**）；[HAF](../entities/paper-haf-humanoid-vla-adaptation.md)（2026，三阶段 action flow + DCT 潜空间 SAC 把通才 VLA 适配到天工家庭 loco-manipulation，**未开源**）；[FWBC-VLA](../entities/paper-fwbc-vla.md)（2026，无 F/T 的残差力同时条件化 π₀.₅ 与轮足底盘补偿；擦白板终段 64%、开门 52%，**未开源**）；[Uni-VLaT](../entities/paper-uni-vlat.md)（2026，全身触觉 + 触觉锚定多模态未来预测适配 GR00T/π0.5，G1 五任务 **75%** 均值，**未开源**）；[Holo-M](../entities/paper-holo-m.md)（2026，离散 token 全身 VLA + SIMPLE **163/180** specialist，**代码待发布**）。

#### 持久 3D 对象 token + 几何谓词闭环（POT-VLA · object-state divergence）
- **核心**：长时程人形 VLA 中，**动作条件用的对象状态** 与 **验收用的对象状态** 易分叉；用 RGB-D 维护 **角色索引持久 3D 对象记录**，同一记忆条件化全身动作头并做几何谓词验收 / 局部恢复。
- **代表作**：[POT-VLA](../entities/paper-pot-vla.md) (BUAA / BZA / TJU / DeepCybo / ZGCI, 2026, arXiv:2607.18016) — **GR00T-N1.7** 匹配对照 **39/80→71/80**（Unitree G1 八类）；消融显示 **token 条件化主增益、谓词防假完成**；截至入库日 **未开源**。

### 世界–动作模型：用未来预测驱动全身动作

先预测未来（像素、潜表征或技能级宏动力学），再让动作头读这份未来；本组也收明确反对「冻结运动接口 + 未来预测」的对照工作。

#### 冻结 BFM 的动作对齐潜空间规划（FIBER）
- **核心：** 各任务专家先独立训练，再由 **LPP** 将其控制响应投影到冻结 **AH-BFM** 的可执行潜变量；随后汇总闭环潜轨迹，离线训练一个以深度、本体状态和指令为条件的感知 flow planner。部署时 planner 以 **5 Hz** 重规划，BFM 以 **50 Hz** 反馈执行。
- **代表作：** [FIBER](../entities/paper-fiber-action-aligned-latent-planning.md)（Amazon FAR / CMU / Stanford，arXiv:2610.24675）— G1 真机箱子拾取、开门、物体抓取；在任务间共享“由其诱发动作定义”的技能接口。该方法与 WAM 同属潜空间规划路线，但核心是动作对齐的 BFM latent，而不是预测未来视频状态。
- **复现边界：** 官方 [代码仓库](../../sources/repos/fiber.md) 已公开，但 README 标注代码 coming soon，当前尚无可运行训练/推理实现。

#### 实时 World Action Model + 统一全身 motion token（双 DiT · SONIC 解码）
- **核心**：**Video DiT** 在 **单次前向**（固定 flow 步隐状态）提供 egocentric **动力学先验**，**Motion DiT** 在同一 **SONIC motion token** 空间预测 **locomotion / 躯干 / 身高 / 足端 / 双手**；替代「上身关节 + 下身基座命令」分层，使腿能执行 **踩踏板、踢球** 等任务驱动足部行为；三阶段 **大规模 egocentric 视频 → 跨具身 G1 动作 → 全身 VR 遥操作微调**。
- **代表作**：[DiT4DiT](../entities/paper-dit4dit-video-action-model.md) (Mondo Robotics / HKUST, 2026, arXiv:2603.10448) — 双 DiT **联合** flow matching，G1 三项全身 + 八项桌面；前序 VAM 基座；[MotionWAM](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md) (arXiv:2606.09215) 将其推到 **实时九项全身 loco-manip**（**76.1%** vs GR00T-N1.7 **43.9%**，**4.9 Hz**）。
- **异构身–手 WAM 预训练（清华 IIIS 等）：** [WB-WAM](../entities/paper-wb-wam.md)（arXiv:2609.34199）— **72-D** body/root/Wuji 监督注入 video 预训练；**1880.2 h** 九源 → **PICO 22 h** 任务对齐 mid-training → **SONIC** 真机 **3.37 h**；[HumanoidArena](../entities/paper-humanoidarena.md) **81.9%**、真机五任务 **84.0%**；代码待发布。
- **潜空间 foresight 对照**：[ω-0](../entities/paper-omega-0.md) (NTU/PKU/BAAI/HKUST-GZ, 2026, arXiv:2608.06375) — 用 **未来观测 embedding**（非像素视频重建）耦合扩散全身动作 latent + SONIC；ω-HOME 40h+；G1 家务 11 任务 Omni **SR 81.8%**（代码/数据 WIP）。

#### 去掉运动接口的直接感知控制（Direct-Joint · 无冻结 System 0）
- **核心：** 把 System 1 → \(Z_t\) → 冻结 System 0（如 SONIC tracker）写成三条瓶颈——运动学接口丢掉任务控制信息、分训合推导致未来视觉梯度到不了解码器、最终动作被冻结解码器像 \(M_h\) 卡住；改为单一模型把视觉/语言/本体直接映射到 **G1 关节 + 手部 PD 目标**，用 **Symbiotic Attention** 耦合感知–控制，用 **DriftDistill**（Offline BC + 冻结教师纠正漂移态）扩大可执行分布。
- **代表作：** [DPC](../entities/paper-dpc.md)（Symbiosis Robotics, 2026-08 博客）— 自报 **15,010 h** 统一关节语料；移动拾放 / 受限全身 / 手–眼–脚演示。**截至 2026-08-17 确认未开源**，无公开成功率表；适合当「WAM+SONIC」的反对命题，不能当复现基线。

#### 移动操作 WAM：latent action 桥接 + D-MoT 解耦 + Dream Forcing（ABot-M0.5）
- **核心**：**Wan2.2** 视频骨干预测未来 **video latent**；**帧级 latent action**（ALAM encoder）桥接粗粒度视觉与细控制；**双层 MoT** 将动作拆为 **移动 $a^{\mathrm{move}}$** 与 **操作 $a^{\mathrm{manip}}$**；**Dream Forcing** 在 **自生成 $\hat{z}, \hat{m}$** 上训逆动力学，对齐自回归部署；渐进 **世界模型预训练 → latent action 预训练 → SFT1/SFT2**。
- **代表作**：[ABot-M0.5](../entities/paper-abot-m05-mobile-manipulation-wam.md) (AMAP CV Lab / 阿里巴巴, 2026, arXiv:2607.00678) — **RoboCasa365** +Condensed Memory **46.6%**、Target 100% **54.2%**；**RoboTwin 2.0** **94.1%**；**LIBERO-Plus** 零样本 WAM 对照 **83.4%**；真机 Agilex Piper 长程摆盘/摆花等；[代码仓库](https://github.com/amap-cvlab/ABot-Manipulation)（M0.5 权重 coming soon）。

#### 潜空间 video-motion 先验 + action expert 接地（Being-M0.7）
- **核心：** **>1 万小时** 人中心三流数据（配对 video–motion / 仅视频 / 仅动作）预训练 **video-motion MoT**；视觉用 **冻结 DINO latent**（非像素）；motion 为 **head-root 紧凑头/双手/双脚** 表示，可与人形 FK 轨迹对齐；**future-conditioned action expert** 单向读取 prior 多层隐状态 + 当前观测，输出 **action chunk**；推理 **低频 prior 刷新 + 高频 expert**。
- **代表作**：[Being-M0.7](../entities/paper-being-m07-humanoid-latent-wam.md) (BeingBeyond, 2026-07) — **G1** + Linker O6 + **PICO VR** 全身遥操作后训练；真机 Mirror/Fish 等 **7/15** vs GR00T-N1.6 **2/15**、Ψ0 **3/15**；与 [Being-H0.7](../methods/being-h07.md) 同机构潜空间 WAM，与 [MotionWAM](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md) 的 Joint 双 DiT 路线对照。

#### 产业实例：脑–全身控制器协同 + real-to-sim-to-real（Δ₀ · 闭源）
- **核心：** **MoT 潜空间 world–action brain**（DINO 未来特征 + 全身 motion，四模式训练）与 **69-DoF 学习式 controller** **协同扩展**；**motion command / delta-action** 统一遥操作、策略与 HIL；**>1 万 h** 配对 egocentric 人数据预训练 + **180 维 padded 跨 embodiment 动作空间**；**real-to-sim-to-real** 重建场景筛 checkpoint，**value + HIL** 真机 RL 后训练。
- **代表作**：[Δ₀（Delta-0）](../entities/delta-0-humanoid-foundation-model.md)（Delta Intelligence，2026-09 博客）— 家务级演示（铺床、洗碗机、脚踏垃圾桶等）；控制器 zero-shot 跟踪称优于 HEFT / MimicLite / SONIC / ScaleBFM XL（第三方 leaderboard 协议）；洗碗机 OOD 布局 **4/20→13/20**（公司自报）；**截至入库日未开源**。

#### 结构化 latent LLC + 技能级世界模型想象 HLC（LUCID · 长时程重排）
- **核心**：反对脚本 FSM / 顺序单物体策略的长链交接；**Stage 1** 用对抗模仿训 **结构化 skill-anchor latent** 条件 LLC 并冻结；**Stage 2** 联合训 **macro-dynamics 世界模型**（预测技能诱导的任务状态变化，非关节级逐步动力学）与 Dreamer 式 HLC，在 **想象宏轨迹** 上优化有序多物体重排。
- **代表作**：[LUCID](../entities/paper-lucid.md) (曼彻斯特大学 / IIT, 2026, arXiv:2608.07746) — HITR 衍生 ID/OOD 重排；ID **SR2 73.4%** vs 最强基线 HumanVLA **39.8%**；五物体链仍约 **SR5 21%**；结构化接口消融：无结构 latent **SR2=0**；**截至入库日未开源**。

### 数据入口：无机器人示范、视频生成与合成演示

瓶颈不在控制器而在数据：这一组比的是**一小时可用数据从哪来、怎么对齐到目标本体**。

#### 视频生成驱动路线 (Video-Generation-Driven)
- **核心**：把第三人称视频生成模型当成"想象出来的示教源"，再用动作估计 + 通用动作跟踪把视频翻译为机器人可执行轨迹，端到端避免任务级真实数据采集。
- **代表作**：[ExoActor](../methods/exoactor.md) (BAAI, 2026) — 在 Unitree G1 上做零样本任务的 B/A/S 三级评测，覆盖从基础导航到精细多步操作（如把瓶子直立放进篮子）。
- **egocentric 关键帧蒸馏对照：** [RoboReact](../entities/paper-roboreact.md)（港中深 / 京东 / 清华，arXiv:2608.03387）用 **单帧第一人称 RGB-D** 生成人类交互视频，编译成物体中心关键帧技能；冻结 VLM 在标定 rollout 上做有界编辑，测试时去掉 VLM、靠物体位姿再接地 + HOMIE。G1 四任务长程双臂均值 SR **81.3%**，与真人视频先验持平；**截至 2026-08-14 未开源**。与 ExoActor 的差别是 **第三人称 GMT 跟踪 vs 第一人称物体中心关键帧**。

#### 无机器人示范 + 分层 visuomotor（Robot-Free → SKR → WBC）
- **核心**：采集阶段用便携 VR/夹爪设备记录 **稀疏关键点 + 腕部视觉**（无需目标人形）；高层 **Diffusion Policy** 预测任务空间轨迹，经 **SKR** 保留度量几何后接 **全身 IK + WBC** 在 G1 上执行 loco-manipulation。
- **代表作**：[BifrostUMI](../entities/paper-bifrost-umi.md) (BAAI Aether, 2026) — 杂乱桌面 pick-place 与桌下全身处置；受 [UMI](https://arxiv.org/abs/2402.10329) 启发。

- **协调全身人到人形迁移**：[EgoHumanoid-V2](../entities/paper-egohumanoid-v2.md)（arXiv:2609.37181）把 GoPro 第一视角和 PICO 动捕送入 SONIC 全身控制器，离线经 IK 修正与执行响应精炼后训练 π₀.₅ VLA；四项 G1 真机任务的 200 条/任务均分为 51.67%。动作对齐已开源，视觉、策略训练与部署流水线仍待发布。

- **人类示范、免遥操作路线**：[Workhorse](../entities/workhorse-humanoid-loco-manipulation.md)（arXiv:2610.09117，2026-10）用五链路人体 tracker 数据分别训练视觉 flow-matching planner 与 RL 全身 tracker；G1 真机演示分拣、接物与行李箱交互。仿真分拣成功率 77%，40 N·s 推扰下 64%；官方代码尚未发布。

#### 光真实感合成演示 + VLA 微调（3DGS × 程序化 motion）
- **核心**：用 **3DGS 背景 + mesh 前景** 合成接近真机头摄的图像，在 **MuJoCo + 低层 WBC（SONIC）** 上程序化生成 loco-manip 演示；**motion 与外观解耦** 后可 GPU 重渲染增广，再微调预训练 **VLA**（ψ0 / π0.5 / GR00T 等）。
- **代表作**：[LEGS](../entities/paper-legs-embodied-gaussian-splatting-vla.md) (Stanford, 2026, arXiv:2606.01458) — 无遥操作合成数据在 G1 上匹配或超过 50-demo teleop，长时程 Task 3 上 teleop 可全线失败而 LEGS 仍成功。

#### 混合数据入口周报（ego / 生成 / 仿真 / 触觉 / 跨本体 teleop）
- **核心**：2026-06 周报将 loco-manip 数据生产拆为 **四组入口**——第一视角语义与全身动作（Ego-Pi、EgoPriMo）、生成视频与仿真 teleop（GenHOI、OASIS）、解耦命令与统一 WBC（VAIC、M3imic）、触觉与跨本体遥操作（WT-UMI、X-OP）；强调 **对齐、接触、命令接口与跨平台复用** 比单点真机采集更关键。
- **策展地图**：[Loco-Manip 8 篇技术地图](../overview/loco-manip-8-papers-technology-map.md)（具身智能研究室微信公众号，2026-06-14）；[161 篇十方向全景](../overview/humanoid-loco-manip-161-papers-technology-map.md)（2026-06-26）；[接触五段链路地图](../overview/loco-manip-contact-technology-map.md)（2026-07-03）。

#### 可穿戴人类数据 + 三系统耦合单策略 + 世界模型迭代环（HumanEx · Curr-0 · CurrentWorld-0）
- **核心**：用软可穿戴 **HumanEx** 在野外采集 **embodied + interactive + retargetable** 人类演示（含 **incidental behavior**），将缩放律从 **robot-hour** 推向 **human-task-hour**；**System 2（推理接地）→ System 1（全身平衡与可达）→ System 0（21-DoF 灵巧手物交互）** 在 **70+ DoF** 人形上 **端到端单策略** 闭环，反对「先走再手」流水线；**CurrentWorld-0** 把世界模型做成跨本体 / 多视角 / 力触觉的 **交互模拟器**，作可扩展评测与 **Human-in-the-World-Model** 部署后纠正（失败态可保存、回滚、分支）。
- **代表作**：[Curr-0](../entities/current-robotics-curr0.md) (Current Robotics, 2026-06) — 博客报告 **21k h** 人类数据 / **2.8k h** 全身演示；演示泡茶、盖章、点香、踩踏板倒垃圾、肘推门送玩偶等 **loco-dexterous** 任务。[CurrentWorld-0](../entities/current-robotics-currentworld.md) (2026-08) — 不统一低层动作空间的跨本体 WM；π0 / π0.5 / DP 后训练叙事；**确认未开源**。

#### MimicGen 式全身规划合成示范（HumanoidMimicGen · 单 demo → 千级 IL 数据）
- **核心**：将 **object-centric 技能片段适配**（MimicGen / SkillGen / DexMimicGen 谱系）扩展到 **双足 G1 loco-manipulation**；**Homie RL 下肢 + 上身关节** 混合控制，**静态操作 / 动态行走** 解耦规划，**cuRobo 全身 IK + 碰撞规划** 交织技能 DAG 执行；**motion noise + init randomization** 提升 IL 鲁棒性。
- **代表作**：[HumanoidMimicGen](../entities/paper-humanoidmimicgen.md) (NVIDIA / UT Austin, 2026, arXiv:2605.27724) — **九任务 G1 仿真基准**；单 VR 示范 → **1000** 轨迹，VLA（GR00T N1.6）平均 PSR **0.89** vs DexMimicGen+ **0.33**；真机 **sim-and-real co-training +20%**。

### 轮式 / 移动底座对照（学术定义属 mobile manipulation）

按上文术语辨析，这两条严格说属 mobile manipulation；因方法论与腿式路线相通，收在本页作对照。

#### 轮式移动全身 RL + 点云抓取引导 + 二值触觉（FastGrasp · 高速灵巧抓取）
- **核心**：**两阶段**——预训练 **CVAE** 从腕摄点云生成多样抓取候选，经 **GWC/GDC 包络度** 选最优引导；**PPO** 同步控制 **移动底盘、臂与 16-DoF 手**；**二值压力触觉** 观测与奖励支撑冲击接触下的实时收紧；**15 Hz** 控制与 **DR + LPF + 触觉适应** 完成 sim2real。
- **代表作**：[FastGrasp](../entities/paper-fastgrasp-mobile-dexterous-grasping.md) (上海科技大学, 2026, arXiv:2604.12879) — Agilex Bunker Mini + Dobot CR5 + LeapHand；仿真 unseen **50.09%** S.R.（全点云）/ **38.51%**（部分点云）；真机高速 **32%**、半速 **34.62%**；相对反应式移动操作 [3] 与单阶段 PointNet 基线显著领先。

#### 共享 3D 地图的导航–操作联合路点链（3D-IC · OVMM 规划）
- **核心**：面向 **开放词汇移动操作（OVMM）**，在 **共享 3D 特征图** 上为导航与操作生成 **阶段对齐交互路点**，串联为 **候选交互链**；**分层策略** 用 **VLM 路点级可行性** + **转移代价** 选链，**下一路点执行 + 观测重规划** 闭环。
- **代表作**：[3D-IC](../entities/paper-3d-ic-joint-navigation-manipulation-planning.md) (ICT CAS / UCAS, 2026, ICML) — 仿真与 **Stretch 3** 真机；相对分阶段 OVMM 提升 **任务成功率与轨迹效率**；与 [REALM](../entities/paper-realm-last-3-meter-vln-grounding.md) 等同平台、互补 **VLN 末段接地** 问题。

## 工程实践

- **分层优先：** 模型方法（简化质心 MPC + 任务空间 WBC）运动精度高，RL 鲁棒性强，IL 技能多样性高；综述（§IX-A）认为三者互补，工程上常见 MPC/RL 分层或「高层规划 + 低层跟踪」。
- **物体处理：** 手持物体可建模为外部 wrench，或并入统一机器人-物体动力学（综述 §V、§VI）。
- **Sim2real：** 依赖域随机化、系统辨识与域适应；仿真接触建模（MuJoCo 软接触、PhysX 摩擦锥）仍有差距（§VII）。
- **数据入口：** 遥操作、动捕、人类视频、合成演示均需处理形态差距与重定向，详见上文「数据入口」小节。
- **算力：** 板载算力与推理延迟决定了常采用云端/高层大模型 + 板载低层控制的分层部署（§VIII）。

## 局限

- 纯 RL 在多数人形 loco-manipulation 任务上难以直接成功；VLA 在人形全身技能上的有效性尚未被令人信服地证明（综述 §VII、§IX-A）。
- 多接触规划存在接触模式组合爆炸，CITO 尚难做到实时（§IV）。
- 缺少统一基准，文献性能多为个案、难以数值比较；数据稀缺。
- 硬件：电池续航（约 2-4 小时）、执行器发热与功率密度限制长时间作业（§IX-B）。
- 本页大量 2025-2026 新工作条目来自各自论文归档，未逐篇通读；上述综述结论为通读综述所得，对新方法的优劣不作外推。

## 重点应用领域

| 领域 | 典型任务 | 代表研究 |
|------|---------|---------|
| **家务/生活** | 开门、端托盘、整理箱子 | BEHAVIOR Robot Suite (2025), StageACT (2025) |
| **体育竞技** | 网球、羽毛球、足球、滑板 | [AdaPT](../entities/paper-adapt.md) (2026), LATENT (2026), **LHBS** (2026), HITTER (2025), HUSKY (2026) |
| **极端环境** | 跑酷、徒步、复杂室内穿越 | [Perceptive Humanoid Parkour (PHP)](../entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md) (RSS 2026), Hiking in the Wild (2026) |
| **人类协作** | 共同搬运物体、人机交互 | Human-Humanoid Interaction (2026) |

## 关联页面

- [OpenHumaniom](../entities/openhumaniom.md)：高层视频—动作联合预测与同一参考空间的 WBC 采集、部署链；G1 真实五项家务联合微调评测，非零样本。

- [Gamma-Zero](../entities/paper-gamma-zero.md)：S2 手物交互隐藏状态单向引导 S1 全身动作；区分真实 ECHO 和公开 SONIC 仿真接口。

- [QuadArm-VLA](../entities/paper-quadarm-vla.md)：四足机械臂先发现协调、再用结构化12D高层和腿部跟踪执行；区别任务阶段进度与成功率。

- [AWKN-Mark](../entities/paper-awkn-mark.md) — 18个T800 Pro任务/62阶段和真仿同权重比较。

- [DAPR](../entities/paper-dapr.md)：在线估计密度，同时用反事实监督预测需放松的身体区域；七任务结果为固定几何的仿真，补充材料待核验。

- [SteerWBC](../entities/paper-steerwbc.md)：可变稀疏关键点的全身控制执行层；同一仿真上层策略的控制器对照，以及依赖外部动捕的真实 G1 三任务。

- [Emelia](../entities/paper-emelia.md)：以过程筛选、闭环跟踪与 DAgger 扩展目标条件移动操作。

- [WholeDex](../entities/paper-wholedex.md)：以抓取几何组合人体视频动作与目标物体，生成离线参考后另训跟踪策略。

- [HuScale](../entities/paper-huscale.md)：物体系关键点标定与原子技能组合生成示教，区分数据采集的真机验证和 KeypointVLA 部署。

- [AutoStageRL](../entities/paper-autostagerl.md)：用人类视频生成阶段奖励，在各本体冻结低层上分别训练；评测是仿真，并含环境提供行为。

- [SParseToBody](../entities/paper-sparsetobody.md)：Agent 生成稀疏移动操作计划，冻结 WBC 通过四种机型的 MuJoCo 验证；真机只在后续计划。

- [Ψ0.1](../entities/paper-psi-01.md)：短期视觉目标引导全身动作，区分五分钟例程的里程碑进度与无协助完成。

- [Humanoid World](../entities/paper-humanoid-world.md)：按基础交互、灵巧操作与长程组合划分仿真和真机评测。

- [SomaWAM](../entities/paper-somawam.md)：训练期双视角力矩骨架和接触关系监督；对照 SIMPLE 成功率与 G1 分阶段进度。

- [ADLIB](../entities/paper-adlib.md)：快模块先修正当前全身动作，局部不再可行才让高层重选技能。

- [RAPID](../entities/paper-rapid-humanoid-post-training.md)：用黑箱教师训练轻量全身学生并经人工纠正精炼；区分 LimX Oli 真机结果和仿真跨教师验证。

- [PoolBot](../entities/paper-poolbot.md) 将人形机器人站位纳入击球规划，并把行走与接触控制分开训练；全桌清台结果目前仅在仿真中验证。

- [Embo Cortex](../entities/embo-cortex.md)：35B 模型生成姿态目标、System 0 兜底平衡；厂商视频展示移动、家务组合与扰动后恢复，尚无公开可复现资产。

- [Language-Forcing](../entities/paper-language-forcing.md) — 对齐动作条件下的未来视觉特征与短窗任务进度；对照 G1 真机闭环和 SONIC 命令接口。

- [FineDex](../entities/paper-finedex.md)：从手–物交互生成到含灵巧手的人形仿真预演，真机仍是固定摆放的开环执行。

- [协同物体搬运](../concepts/collaborative-object-transport.md) 与 [双/多机器人协作纵深路线](../../roadmap/depth-multi-robot-collaboration.md) — 从单机移动操作拓展至双/多机共同承重搬运与异步交接。
- [EgoLoAF](../entities/paper-egoloaf.md) — 用胸前手机收集人体示范，从同一记录生成躯干/双手动作与手物相对位姿，训练与真机评测分开核对。

- [PushMimic](../entities/paper-pushmimic.md) — 从一条名义参考生成动力学可行的接触变体，以奖励解耦学习在不同箱重与坡度下调整姿态。
- [人形机器人重箱支点交替搬运](../entities/paper-pivot-walking-heavy-box-transport.md) — 不抬箱，利用地面支点和全身步态连续前进；区分仿真支撑角测力与真机短程迁移。

- [Functionally Compliant Humanoid Whole-Body Manipulation｜功能性柔顺的人形机器人全身操作](../entities/paper-learning-functional-compliance.md) — WBC² 通过 IK 柔顺参考、力和平衡估计，实现全身协调与任务级标量刚度调节。

分组与上文 **技术路线演进** 对应，便于从某一组的问题直接跳到对应详情页。

### 先读：上游任务与概念

先把 loco-manipulation 放回任务与控制栈的坐标系，再读下面任何一组。

- [Humanoid Locomotion](./humanoid-locomotion.md)
- [Manipulation](./manipulation.md)
- [Humanoid SRL](../entities/paper-humanoid-srl.md) — 超冗余机械臂扩展下的人形三臂移动操作与全身协调
- [Whole-Body Control](../concepts/whole-body-control.md)
- [Teleoperation](./teleoperation.md)
- [Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md)
- [Motion Retargeting](../concepts/motion-retargeting.md) — 人形搬运/攀台等技能的上游映射层

### 分层控制、低层执行与接口基准

对应技术路线的前两组：分层接口、接触规划、低层执行栈与接口诊断。

- [SMPC-to-RL（论文实体）](../entities/paper-smpc2rl-loco-manipulation.md) — SMPC 仿真专家 + 稀疏 offline-to-online RL；Spot/G1 真机（arXiv:2608.12063；截至 2026-08-17 未开源）
- [ReCo（论文实体）](../entities/paper-reco.md) — 响应整形四足 RL 策略 + 闭环响应辨识，由策略感知 MPC 联合规划底盘命令与机械臂速度（Go2+ARX X5；arXiv:2610.01612；未核验到官方代码）
- [AGILE（论文实体）](../entities/paper-agile-humanoid-loco-manipulation.md) — NVIDIA Isaac Lab 人形 RL 工作流：核验→训练→评测→描述符部署（G1/T1；arXiv:2603.20147）
- [LAC](../entities/paper-lac.md) — G1 上身线+角柔顺；拧腕/托物可读 \(K_\theta\)（部分开源）
- [HTD 解耦 WBC](../entities/paper-humanoid-touch-dream.md) — HTD 开源下肢+腰控制器（Isaac Lab，G1 零样本）
- [PILOT（论文实体）](../entities/paper-pilot-perceptive-loco-manipulation.md) — LiDAR 高程图 + MoE 单阶段感知全身 LLC（arXiv:2601.17440）
- [MotionDisco（论文实体）](../entities/paper-motiondisco-extreme-humanoid-loco-manipulation.md) — LLM 进化接触计划搜索 + TO 反馈 + G1 真机运动发现（arXiv:2606.06139）
- [FARO（论文实体）](../entities/paper-faro-feasibility-aware-robot-motion-optimization.md) — 嵌套可行性剪枝（mode/edge→KSO→TO）加速接触搜索（arXiv:2607.18362）
- [OmniContact（论文实体）](../entities/paper-omnicontact-humanoid-loco-manipulation.md) — Contact Flow 分层 meta-skill 链式组合、50 Hz 重规划与 VLM 语义任务（arXiv:2606.26201）
- [HumanoidArena（论文实体）](../entities/paper-humanoidarena.md) — egocentric 分层全身 benchmark：7 项腿关键 HOI/HSI + 双 GMT 扰动/迁移诊断（arXiv:2606.17833）
- [GR00T-WholeBodyControl（实体）](../entities/gr00t-wholebodycontrol.md) — NVIDIA 解耦 WBC / SONIC / MotionBricks 统一仓

### 全身模仿、视觉 sim2real 与跟踪先验

对应「冻结先验之上」的模仿与视觉 sim2real 一侧：教师蒸馏、跟踪器与真机迁移。

- [GLoRI](../entities/paper-glori-humanoid-loco-manipulation.md) — 全局-局部参考交互闭环全身跟踪；G1 搬箱/捡包 + VIVE 根定位（arXiv:2609.05994；未见代码）
- [VIRAL（论文实体）](../entities/paper-viral-humanoid-visual-sim2real.md) — 人形 loco-manipulation 视觉 Sim2Real 全栈（arXiv:2511.15200）
- [DoorMan（论文实体）](../entities/paper-doorman-opening-sim2real-door.md) — 人形纯 RGB 开门铰接操作与 GRPO 自举（arXiv:2512.01061）
- [InterPrior（论文实体）](../entities/paper-interprior.md) — 物理 HOI 生成式先验：模仿专家 → 变分蒸馏 → RL 微调（arXiv:2602.06035）
- [GR00T-VisualSim2Real](../entities/gr00t-visual-sim2real.md) — VIRAL / DoorMan 官方开源框架
- [ResMimic（论文实体）](../entities/paper-resmimic.md) — GMT 预训练 + 残差后训练的全身 loco-manipulation（arXiv:2510.05070）
- [VisualMimic（论文实体）](../entities/paper-notebook-visualmimic.md) — 视觉分层 sim2real + 关键点 tracker 全身 loco-manipulation（arXiv:2509.20322）
- [DreamMimic（论文实体）](../entities/paper-dreammimic.md) — RSSM + PCG 视觉全身蒸馏；OMOMO 92.2%；代码 Coming soon（arXiv:2608.22278）
- [CWI（论文实体）](../entities/paper-cwi-composite-humanoid-whole-body-imitation.md) — 复合全身模仿：AMASS 上身 + 双 AMP 下身 + multi-critic + VR 双手接口（arXiv:2606.27676）

### 残差适配、接触与触觉增强

同一组的另一侧：在冻结策略上做残差、负载适配，或把接触与触觉显式接进来。

- [Humanoid Touch Dream（论文实体）](../entities/paper-humanoid-touch-dream.md)
- [Humanoid Transformer with Touch Dreaming（方法）](../methods/humanoid-transformer-touch-dreaming.md)
- [REFINE-DP（论文实体）](../entities/paper-loco-manip-161-157-refine-dp.md) — DP 规划器 + RL 跟踪器联合微调的人形 loco-manip（arXiv:2603.13707，Booster T1）
- [SplitAdapter（论文实体）](../entities/paper-splitadapter-load-aware-loco-manipulation.md) — 冻结 AMP 搬箱策略 + 因子化世界模型/FiLM 负载感知适配（arXiv:2606.03297）
- [CoorDex（论文实体）](../entities/paper-coordex-dexterous-humanoid-loco-manipulation.md) — body/hand 潜先验协调残差、连续高 DoF dexterous loco-manipulation（arXiv:2606.23680）
- [WEAVE（论文实体）](../entities/paper-weave.md) — SMPL-X HOI → 接触感知重定向 + Kimodo；G1+Inspire 九物体 PPO tracking（arXiv:2609.16683；已开源）
- [SceneBot（论文实体）](../entities/paper-scenebot.md) — contact-prompted 单策略 WBT：自由空间+地形+搬箱/上楼；hindsight 场景重建数据引擎（arXiv:2606.27581）
- [ContactMimic（论文实体）](../entities/paper-contactmimic.md) — keypoint + per-body contact 指令；增广解耦与 G1 真机 contact ✔/✘ controllability（arXiv:2607.08742）

### 生成式与 VLA 全身基础模型

语义接口与全身动作生成，含产业形态与长时程对象状态闭环。

- [Diffusion-based Motion Generation](../methods/diffusion-motion-generation.md) — 2026 年的主流高层运动生成技术
- [VLA](../methods/vla.md)
- [Gemini Robotics](../entities/gemini-robotics.md) — DeepMind GR2：闭源全身 VLA + ER 编排的产业对照（权重未开源）
- [Helix 2.5](../entities/helix-25.md) — Figure Index 预训练 + 30 家庭零样本 locomanipulation（整理/叠毛巾/铺床；Index ablation 9%→56%，2026-09 博客）
- [FetchMan（论文实体）](../entities/paper-fetchman.md) — MolmoSpaces 15 万场景 BC+Flow-GRPO；G1 真机 loco-manip 73.3% zero-shot（arXiv:2608.17027；仿真源码、公开数据与固定 reset 基准已发布）
- [Flexion Reflect v1.0](../entities/flexion-reflect-v1.md) — 产业长程自主栈：Reflect-VLM mission + VLA/RL 运动 + Reflex WBC + FlexComm（2026-06 博客）
- [OpenHLM（论文实体）](../entities/paper-loco-manip-161-154-openhlm.md) — 全身原生人形 VLA 经验配方（arXiv:2606.22174，已开源）
- [HAF（论文实体）](../entities/paper-haf-humanoid-vla-adaptation.md) — 三阶段 action flow + DCT 潜空间 SAC 适配通才 VLA 到天工家庭 loco-manipulation（arXiv:2608.16837，未开源）
- [POT-VLA（论文实体）](../entities/paper-pot-vla.md) — 持久 3D 对象 token + 几何谓词可验证闭环；G1 上 GR00T-N1.7 **39/80→71/80**（arXiv:2607.18016）
- [HomeBody（论文实体）](../entities/paper-homebody.md) — **GPT Astra 直接编排技能库** + 探索持久空间记忆 + 自采 Real2Sim（Isaac Sim）；G1 真机长程厨房 demo；正式 arXiv:2612.36163v1；SIM/REAL2SIM/REAL 已公开（默认3技能及记忆，比论文完整演示覆盖窄），真机独立抓放各18/21；长程真机无整体SR

### 世界–动作模型与未来预测

把未来预测接进动作头的实例，以及对应的概念页与基准。

- [World Action Models（WAM）](../concepts/world-action-models.md) — 联合未来–动作建模与 VLA/世界模型分界（综述资源入口）
- [WEM（论文实体）](../entities/paper-wem-world-ego-modeling.md) — 混合导航–操作长程 **视频世界模型** 与 **HTEWorld** 基准（arXiv:2605.19957，BEHAVIOR-1K）
- [DiT4DiT（论文实体）](../entities/paper-dit4dit-video-action-model.md) — 双 DiT 联合 VAM，G1 全身 loco-manip 前序（arXiv:2603.10448）
- [MotionWAM（论文实体）](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md) — 实时 WAM + 统一全身 token 的人形 loco-manip（arXiv:2606.09215）
- [WB-WAM（论文实体）](../entities/paper-wb-wam.md) — 异构 72-D 身–手 video WAM 预训练 + PICO mid-training + SONIC 真机（arXiv:2609.34199）
- [Rolling-WAM（论文实体）](../entities/paper-rolling-wam.md) — **滚动 partial joint denoise** 降 replan 延迟；G1 真机 SR **85.0%**（arXiv:2609.30247；代码待发布）
- [ω-0（论文实体）](../entities/paper-omega-0.md) — 潜空间 foresight + 扩散全身 latent 的并发家务 loco-manip（arXiv:2608.06375）
- [Being-M0.7（论文实体）](../entities/paper-being-m07-humanoid-latent-wam.md) — 潜空间 video-motion 先验 + action expert 人形 loco-manip（BeingBeyond, 2026-07）
- [ABot-M0.5（论文实体）](../entities/paper-abot-m05-mobile-manipulation-wam.md) — 移动操作 WAM：latent action + D-MoT + Dream Forcing（arXiv:2607.00678）
- [LUCID（论文实体）](../entities/paper-lucid.md) — 结构化 latent LLC + macro-dynamics 想象 HLC 的长时程多物体重排（arXiv:2608.07746）

### 数据入口：无机器人示范、可穿戴与合成演示

对应「数据入口」组：采集设备、重定向、视频生成与合成数据工厂。

- [RoboReact（论文实体）](../entities/paper-roboreact.md) — 生成 egocentric 视频蒸馏物体中心全身操作技能；G1 四任务均值 SR 81.3%（arXiv:2608.03387；未开源）
- [ExoActor](../methods/exoactor.md) — 视频生成驱动的零样本人形交互行为生成
- [Video2DoorTraversal（论文实体）](../entities/paper-video2door-traversal.md) — 单 RGB 视频 DoorTwin + ArticuACT；轮足 A2-W 推门穿越 96.57%（arXiv:2608.20251；代码待发布）
- [BifrostUMI（论文实体）](../entities/paper-bifrost-umi.md) — 无机器人示范 + 扩散高层 + SKR + G1 WBC（arXiv:2605.03452）
- [EgoHumanoid-V2（论文实体）](../entities/paper-egohumanoid-v2.md) — 第一视角人类数据经 SONIC 执行器感知动作对齐，迁移协调全身 G1 移动操作（arXiv:2609.37181）
- [LEGS（论文实体）](../entities/paper-legs-embodied-gaussian-splatting-vla.md) — 3DGS 合成演示 + VLA 微调，无遥操作 loco-manip 数据工厂（arXiv:2606.01458）
- [OASIS（论文实体）](../entities/paper-loco-manip-04-oasis.md) — 仿真 VR teleop + 视觉域随机化 + Flow Matching 层级策略，纯仿真数据零样本 G1（arXiv:2606.08548）
- [OmniRetarget（论文实体）](../entities/paper-hrl-stack-03-omniretarget.md) / [holosoma](../entities/holosoma.md) — 交互保留重定向与 loco-manipulation 参考数据生成
- [Curr-0（Current Robotics）](../entities/current-robotics-curr0.md) — HumanEx 可穿戴数据 + 三系统单策略 + 世界模型评测/后训练全栈（2026-06 博客）
- [CurrentWorld-0](../entities/current-robotics-currentworld.md) — 跨本体 / 多视角 / 力触觉交互世界模拟器；Curr-0 的评测与 Human-in-the-World-Model 环（2026-08；确认未开源）
- [HALOMI（论文实体）](../entities/paper-halomi-humanoid-loco-manipulation.md) — UMI+egocentric 无机器人示范、BFM-Zero 流形头手 WBC、π₀.₅ VLA 与 G1 主动颈（arXiv:2606.18772）
- [EgoAlign（论文实体）](../entities/paper-egoalign.md) — 将第一视角人类示范适配为控制器兼容的动作与因果状态监督；π₀.₅ 在 G1 上零样本完成长距离搬运、导航与脚踩交互（arXiv:2609.38046；代码待发布）
- [WARP（论文实体）](../entities/paper-warp-whole-body-retargeting.md) — Meta Quest 离线人演示 → 闭式 c-SEW 全身重定向 → BC；RB-Y1 零样本 loco-manip（arXiv:2606.29940；未开源）
- [HumanoidMimicGen（论文实体）](../entities/paper-humanoidmimicgen.md) — MimicGen 式全身规划合成 loco-manip 示范 + G1 九任务基准 + co-training（arXiv:2605.27724）

### 策展地图与技术全景

成批收录论文的入口页，适合做面上的补漏。

- [Loco-Manip 8 篇数据入口技术地图](../overview/loco-manip-8-papers-technology-map.md) — 2026-06 周报：四组数据入口（Ego-Pi/OASIS/VAIC/WT-UMI 等 8 篇）
- [人形 Loco-Manip 161 篇技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md) — 2026-06 长文：十类能力形成顺序（94+ 篇已挂接既有实体）
- [Loco-Manip 接触五段链路技术地图](../overview/loco-manip-contact-technology-map.md) — 2026-07 纵深：接触数据→表示→生成补数→接触后稳定→VLA/WM（复用既有论文实体，不重复建节点）

### 轮式 / 移动底座与导航–操作

严格属 mobile manipulation 的对照工作，以及导航–操作联合规划。

- [轮式人形形态感知重定向](../entities/paper-morphology-aware-retargeting-wheeled-humanoid.md) — 三轮底座 + BaseDecode 21 维策略（arXiv:2609.11357；未见代码）
- [TONAV](../entities/paper-tonav.md) — 四足铰接物体：任务导向导航 + 位置–速度动作块（arXiv:2608.22296）
- [PADP（论文实体）](../entities/paper-padp-projection-legged-loco-manipulation.md) — RA-L：策略动作→全身动力学投影；Go2/LYNX M20 + Z1（DOI:10.1109/lra.2026.3734869；未见代码）
- [FastGrasp（论文实体）](../entities/paper-fastgrasp-mobile-dexterous-grasping.md) — 轮式移动全身 RL + CVAE 抓取引导 + 二值触觉高速灵巧抓取（arXiv:2604.12879）
- [3D-IC（论文实体）](../entities/paper-3d-ic-joint-navigation-manipulation-planning.md) — 共享 3D 地图的 OVMM 交互路点链联合规划（ICML 2026，Stretch 3）

### 应用与专项方向

体育、维修拆解、社交与情感等专项落点，非本页主线但共享全身协调问题。

- [Immersive Social VR+LLM（论文实体）](../entities/paper-immersive-social-vr-llm-humanoids.md) — AVP + LLM 语音高层 locomotion + 双向音频社交（H1；未开源）
- [PAMoR（论文实体）](../entities/paper-pamor.md) — UCL：运动学闭式 V-A + 可组合潜扩散，G1 实时情感全身运动；感知 Top-1 0.384（arXiv:2608.28213；未开源）
- [Argus（论文实体）](../entities/paper-argus-dynamic-symmetry.md) — 球形 20 腿平台运动中 ToF 点云推/跟物体；非常规形态 loco-manipulation（Science Robotics 2026）
- [GOLEM](../entities/paper-golem-humanoid.md) — H1-2 模块化电池拆解；抓取 97→87→37%（arXiv:2608.21550）
- [视觉特权表征运球（论文实体）](../entities/paper-vision-dribbling-humanoid-soccer-privileged-representation.md) — RMA 式深度蒸馏 + 对手感知运球（arXiv:2607.12702，Booster T1 仿真）
- [语义音频驱动 WBC（论文实体）](../entities/paper-semantic-audio-wbc-humanoid.md) — 音频指纹/语音语义在线调度 BeyondMimic 技能库（arXiv:2607.14182，G1 真机）

## 参考来源

- [Fiatlux 论文与评测边界](../../sources/papers/fiatlux_arxiv_2609_38216.md)
- [MOVER 视频驱动的人形搬运](../../sources/papers/from_video_to_vision_arxiv_2610_14561.md)

- [gemini_robotics_2_whole_body.md](../../sources/blogs/gemini_robotics_2_whole_body.md) — Gemini Robotics 2 全身 loco-manip 产品叙事归档
- [awesome-humanoid-robot-learning](../../sources/repos/awesome-humanoid-robot-learning.md) — 持续更新的人形机器人学习论文集
- [Awesome-Legged-Robot-Learning（ClearLab）](../entities/awesome-legged-robot-learning-clearlab.md) — SUSTech 腿足/WBC arXiv 精选
- [ULTRA 论文实体](../entities/paper-notebook-ultra-unified-multimodal-control-for-autonomous.md) — UIUC 统一多模态 G1 loco-manipulation（arXiv:2603.03279；[ultra-survey 摘要](./ultra-survey.md)）
- [arXiv 2603.23983](https://arxiv.org/abs/2603.23983), *SafeFlow: Real-Time Text-Driven Humanoid Whole-Body Control* (2026)
- **ingest 档案：** [sources/papers/diffusion_and_gen.md](../../sources/papers/diffusion_and_gen.md) — 包含 ACT / Diffusion Policy 等基础
- **ingest 档案：** [sources/papers/teleoperation.md](../../sources/papers/teleoperation.md) — HOMIE / ALOHA / OmniH2O 
- **ingest 档案：** [sources/papers/humanoid_touch_dream.md](../../sources/papers/humanoid_touch_dream.md) — HTD / Touch Dreaming 触觉增强人形移动操作
- **ingest 档案：** [sources/repos/isaaclab_decoupled_wbc.md](../../sources/repos/isaaclab_decoupled_wbc.md) — HTD 解耦 WBC 训练与 G1 部署
- **ingest 档案：** [sources/papers/roboreact_arxiv_2608_03387.md](../../sources/papers/roboreact_arxiv_2608_03387.md) — RoboReact：生成 egocentric 视频蒸馏全身操作（arXiv:2608.03387）
- **ingest 档案：** [sources/papers/exoactor.md](../../sources/papers/exoactor.md) — ExoActor 视频生成驱动的人形控制
- **ingest 档案：** [sources/papers/doorman_opening_sim2real_arxiv_2512_01061.md](../../sources/papers/doorman_opening_sim2real_arxiv_2512_01061.md) — DoorMan：人形 RGB 开门视觉 Sim2Real（arXiv:2512.01061）
- **ingest 档案：** [sources/papers/refine_dp_arxiv_2603_13707.md](../../sources/papers/refine_dp_arxiv_2603_13707.md) — REFINE-DP：DP+RL 联合微调人形 loco-manip（arXiv:2603.13707）
- **ingest 档案：** [sources/papers/interprior_arxiv_2602_06035.md](../../sources/papers/interprior_arxiv_2602_06035.md) — InterPrior：物理 HOI 生成式控制（arXiv:2602.06035）
- **ingest 档案：** [sources/papers/x2n_transformable.md](../../sources/papers/x2n_transformable.md) — 具有轮足混合双模态与上肢操作能力的可变形人形机器人，用于展示强化学习的统一控制。
- **ingest 档案：** [sources/papers/bifrost_umi_arxiv_2605_03452.md](../../sources/papers/bifrost_umi_arxiv_2605_03452.md) — BifrostUMI：无机器人全身示范与 G1 部署（arXiv:2605.03452）
- **ingest 档案：** [sources/papers/legs_arxiv_2606_01458.md](../../sources/papers/legs_arxiv_2606_01458.md) — LEGS：3DGS 无遥操作 VLA loco-manip 数据（arXiv:2606.01458）
- **ingest 档案：** [sources/papers/splitadapter_arxiv_2606_03297.md](../../sources/papers/splitadapter_arxiv_2606_03297.md) — SplitAdapter：负载感知因子化适配与人形搬箱 sim2real（arXiv:2606.03297）
- **ingest 档案：** [sources/papers/pilot_arxiv_2601_17440.md](../../sources/papers/pilot_arxiv_2601_17440.md) — PILOT：感知统一 loco-manipulation 低层控制器（arXiv:2601.17440）
- **ingest 档案：** [sources/papers/omniretarget_arxiv_2509_26633.md](../../sources/papers/omniretarget_arxiv_2509_26633.md) — OmniRetarget：交互保留人形重定向（ICRA 2026）
- **ingest 档案：** [sources/papers/resmimic_arxiv_2510_05070.md](../../sources/papers/resmimic_arxiv_2510_05070.md) — ResMimic：GMT→残差全身 loco-manipulation（arXiv:2510.05070）
- **ingest 档案：** [sources/papers/visualmimic_arxiv_2509_20322.md](../../sources/papers/visualmimic_arxiv_2509_20322.md) — VisualMimic：视觉分层 sim2real + 关键点 tracker loco-manipulation（arXiv:2509.20322）
- **ingest 档案：** [sources/papers/dreammimic_arxiv_2608_22278.md](../../sources/papers/dreammimic_arxiv_2608_22278.md) — DreamMimic：RSSM 辅助视觉全身蒸馏（arXiv:2608.22278）
- **ingest 档案：** [sources/papers/dit4dit_arxiv_2603_10448.md](../../sources/papers/dit4dit_arxiv_2603_10448.md) — DiT4DiT：双 DiT 联合 VAM 与 G1 全身 loco-manip（arXiv:2603.10448）
- **ingest 档案：** [sources/papers/motionwam_arxiv_2606_09215.md](../../sources/papers/motionwam_arxiv_2606_09215.md) — MotionWAM：实时 WAM 人形全身 loco-manipulation（arXiv:2606.09215）
- **ingest 档案：** [sources/papers/omega0_arxiv_2608_06375.md](../../sources/papers/omega0_arxiv_2608_06375.md) — ω-0：潜空间 foresight 人形并发 loco-manipulation（arXiv:2608.06375）
- **ingest 档案：** [sources/blogs/symbiosis_dpc_direct_perception_control.md](../../sources/blogs/symbiosis_dpc_direct_perception_control.md) — DPC：去掉 SONIC 式运动接口的直接感知控制（Symbiosis, 2026-08）
- **ingest 档案：** [sources/papers/being_m07.md](../../sources/papers/being_m07.md) — Being-M0.7：潜空间 video-motion 先验 + G1 action expert 人形 loco-manipulation（BeingBeyond, 2026-07）
- **ingest 档案：** [sources/papers/abot_m05_arxiv_2607_00678.md](../../sources/papers/abot_m05_arxiv_2607_00678.md) — ABot-M0.5：移动操作 WAM（latent action + Dream Forcing，arXiv:2607.00678）
- **ingest 档案：** [sources/blogs/wechat_embodied_ai_lab_loco_manip_8_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_loco_manip_8_papers_survey.md) — Loco-Manip 8 篇数据入口周报（`Ez87ljBYmCyIpLKjMjEyaQ`）
- **ingest 档案：** [sources/papers/motiondisco_arxiv_2606_06139.md](../../sources/papers/motiondisco_arxiv_2606_06139.md) — MotionDisco：LLM 引导运动发现与人形 loco-manipulation（arXiv:2606.06139）
- **ingest 档案：** [sources/papers/faro_arxiv_2607_18362.md](../../sources/papers/faro_arxiv_2607_18362.md) — FARO：可行性感知接触剪枝与运动优化（arXiv:2607.18362）
- **ingest 档案：** [sources/papers/halomi_arxiv_2606_18772.md](../../sources/papers/halomi_arxiv_2606_18772.md) — HALOMI：主动感知无机器人示范→人形 loco-manipulation（arXiv:2606.18772）
- **ingest 档案：** [sources/papers/coordex_arxiv_2606_23680.md](../../sources/papers/coordex_arxiv_2606_23680.md) — CoorDex：body/hand 潜先验协调残差 dexterous loco-manipulation（arXiv:2606.23680）
- **ingest 档案：** [sources/papers/cwi_arxiv_2606_27676.md](../../sources/papers/cwi_arxiv_2606_27676.md) — CWI：复合全身模仿 loco-manipulation（arXiv:2606.27676）
- **ingest 档案：** [sources/papers/omnicontact_arxiv_2606_26201.md](../../sources/papers/omnicontact_arxiv_2606_26201.md) — OmniContact：Contact Flow meta-skill 链式 loco-manipulation（arXiv:2606.26201）
- **ingest 档案：** [sources/papers/humanoidmimicgen_arxiv_2605_27724.md](../../sources/papers/humanoidmimicgen_arxiv_2605_27724.md) — HumanoidMimicGen：全身规划驱动 loco-manip 合成示范（arXiv:2605.27724）
- **ingest 档案：** [sources/papers/humanoidarena_arxiv_2606_17833.md](../../sources/papers/humanoidarena_arxiv_2606_17833.md) — HumanoidArena：egocentric 分层全身 benchmark + 双 GMT 接口诊断（arXiv:2606.17833）
- **ingest 档案：** [sources/papers/contactmimic_arxiv_2607_08742.md](../../sources/papers/contactmimic_arxiv_2607_08742.md) — ContactMimic：keypoint + per-body contact 指令与 G1 真机 contact controllability（arXiv:2607.08742）
- **ingest 档案：** [sources/blogs/flexion_reflect_v1_0.md](../../sources/blogs/flexion_reflect_v1_0.md) — Flexion Reflect v1.0：长程 NL mission 跨楼层 loco-manip 产业演示（2026-06）
- **ingest 档案：** [sources/blogs/limx_cosa_05_release_2026-07-15.md](../../sources/blogs/limx_cosa_05_release_2026-07-15.md) — LimX COSA 0.5：S2/S1/S0 调度 V³-0 VLA + WBT，Oli 一镜到底家务 Demo（2026-07）
- **ingest 档案：** [sources/papers/lucid_arxiv_2608_07746.md](../../sources/papers/lucid_arxiv_2608_07746.md) — LUCID：技能级世界模型想象控制长时程人形 loco-manipulation（arXiv:2608.07746）
- **ingest 档案：** [sources/papers/fwbc_vla_arxiv_2609_03889.md](../../sources/papers/fwbc_vla_arxiv_2609_03889.md) — FWBC-VLA：无传感器接触残差 + 轮足全身补偿（arXiv:2609.03889）

## 推荐继续阅读

- [机器人论文阅读笔记：HOMIE Humanoid Loco-Manipulation with Isomorphic Exoskeleton Cockpit](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/HOMIE_Humanoid_Loco-Manipulation_with_Isomorphic_Exoskeleton_Cockpit/HOMIE_Humanoid_Loco-Manipulation_with_Isomorphic_Exoskeleton_Cockpit.html)
- [机器人论文阅读笔记：BEHAVIOR Robot Suite Streamlining Real-World Whole-Body Manipulation](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/BEHAVIOR_Robot_Suite_Streamlining_Real-World_Whole-Body_Manipulation/BEHAVIOR_Robot_Suite_Streamlining_Real-World_Whole-Body_Manipulation.html)

## 一句话记忆

> Loco-Manipulation 正在从“行走 + 操作”的简单叠加，演变为基于生成式模型、VLA 与触觉增强行为克隆的全身统一感知控制，是实现人形机器人从实验室走向通用场景的关键瓶颈。

## 重载牵引实例

- [Humanoid Rickshaw Pulling](../entities/paper-humanoid-rickshaw-pulling.md) — Unitree G1 以单一全身策略牵引空车及 loaded rickshaw mass 最高 115 kg 的人力车（arXiv:2610.04238）。
- [HULK](../entities/paper-hulk-forceful-loco-manipulation.md) — 载荷感知 MPC + 双 teacher 蒸馏；G1 推 / 拉手推车最高 300 kg，并评测负重行走及躯干抱持（arXiv:2610.08970；官方仓库尚未核实）。
- [Equipment-Aware Whole-Body Learning](../entities/paper-equipment-aware-wheeled-maneuvering.md) — 面向轮椅与工业平板推车等非完整约束轮式设备，以单点椭球轮接触 + 载荷比例库仑滚阻与设备速度奖励训练非对称 PPO，G1 无设备运动反馈下直行漂移较 FALCON+FF 降 91.9%，转向收益零样本迁移至工业推车（arXiv:2612.30814；未开源）。


## 低延迟生成式控制

- [RFPO](../entities/paper-rfpo-rectified-flow-policy-optimization.md) — 以 reward-aware online reflow 与多预算蒸馏把具身 flow policy 推理缩短为单步 Euler 更新；论文报告 Go2 单步保留 98.5% 的 64 步 reward（arXiv:2610.10453）。

- [Embodied Human Simulation](../entities/embodied-human-simulation.md) — 以肌肉骨骼数字人仿真评估外骨骼与协作人形机器人的交互，并联合优化结构与控制参数（arXiv:2603.09218）。

## 四足长时程操作实例

- [RobotMover](../entities/paper-robotmover.md) — 从人类动捕提取交互链，训练 Spot 在稳定抓持后搬动大件；区分人工建联与自主移动。
- [Rubik Skills](../entities/paper-rubik-skills.md) — ANYmal-D 将多视角魔方感知、技能规划与足端转层串成长时程自主操作。


## 场景几何驱动的移动抓取

- [COWBOY](../entities/paper-cowboy-contextual-whole-body-manipulation.md) — 将环境感知全身控制、局部接触 RL 与多教师蒸馏结合；项目页报告在 24 个真实场景、100 多种物体上达到 91% 抓取成功率。


## 多阶段策略优化

- [阶段条件 PPO](../entities/paper-phase-conditioned-loco-manipulation.md) — 训练期以阶段预测、门控奖励和重置课程引导单一高层策略；在 G1 与带臂 Spot 验证。

## 新增接口路线

- [ATLAS：Agentic Harness](../entities/atlas-agentic-harness.md) — 一段人类示范视频与提示词，经 System 2 VLM 编写任务规格、冻结 ScaleBFM（System 0）跟踪，再以在线模型式 RL 修正末端接触误差并自动重试；截至 2026-11-13 框架源码尚无公开入口。

- [SP-HLM：稀疏姿态驱动的人形全身控制](../entities/paper-sp-hlm.md) — 用骨盆、双腕、双踝五点目标表达任务意图，并由 motion latent 补全全身协调。

## 时空重定向与接触感知控制

- [STR](../entities/paper-str-spatiotemporal-retargeting.md) — 对任务关键帧、身体部位与物体接触分配重定向优化，再用于 G1 仿真和 R1 真机移动操作（arXiv:2610.30540）。


## 统一测试床与系统级评测

- [LocoManiLab](../entities/paper-locomanilab.md) — 将任务、示范数据、策略、全身控制器与仿真到真机评测整合进同一人形移动操作测试床（arXiv:2610.30876）。

## 多人形机器人分散式协作

- [Heave-Ho：分散式多机协同搬运](../entities/paper-heave-ho-2611-22275.md) — 冻结 SONIC 与多智能体残差学习共同载荷耦合，领队经语音广播团队技能并通过共享时间格同步；机器人之间无需网络消息，官方代码尚待发布。

## 显式力命令接口

- [Ctrl-F](../entities/paper-ctrl-f.md)：无物体反向力训练低层，高层以物体反馈在线调力；G1验证推踢与增载适应，尚不支持未见动作直接泛化。

## 双人形协同搬运案例

- [EgoCo](../entities/paper-egoco-collaborative-carrying.md)：以共享物体为中心，在双 G1 上用机载 LiDAR 与无线共识过门搬箱。

## 带预载中间状态与目标条件强化学习

- [ResetBot](../entities/paper-resetbot.md)：恢复带预载与控制器历史的支撑状态，使用冻结全身跟踪器做 RL 探索。

- [YanLing](../entities/paper-yanling.md)：以移动表面局部锚点与接触时间窗协调G1+O6重定向、布局变体与物体反馈；区分参考、独立电机回放、真实任务。

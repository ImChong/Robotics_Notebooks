---
type: concept
tags: [manipulation, contact, force-control, impedance-control, tsid]
status: complete
updated: 2026-12-27
summary: "Contact-Rich Manipulation 指需要持续建模接触、摩擦和力约束的操作任务，难点不在于碰到物体，而在于控制接触过程本身。"
related:
  - ../entities/paper-sutar.md
  - ../entities/paper-dextrust.md
  - ../entities/talk-xianyi-cheng-contact-robotic-dexterity.md
  - ../entities/paper-egophi.md
  - ../queries/contact-wrench-closed-loop.md
  - ../entities/paper-flying-knots.md
  - ../entities/paper-scenebot.md
  - ../entities/paper-chord-contact-wrench-dexterous-manipulation.md
  - ../entities/paper-trex-tactile-reactive-dexterous-manipulation.md
  - ../entities/paper-omnitactune-tactile-residual-adaptation.md
  - ../entities/paper-touchworld-tactile-foundation-dexterous-manipulation.md
  - ../entities/paper-vtap-gripper.md
  - ../entities/paper-taco-tactile-sensor-benchmark.md
  - ../entities/paper-softvtbench.md
  - ../entities/paper-fm-vla.md
  - ../entities/paper-fa-rdp.md
  - ../entities/paper-teledexter.md
  - ../entities/paper-nestdex.md
  - ../entities/yale-openhand.md
  - ../entities/neoteai.md
  - ../entities/paper-n0-foundation.md
  - ../entities/paper-n0-twam.md
  - ../entities/humantouch.md
  - ../tasks/manipulation.md
  - ../entities/dexbench.md
  - ../entities/project-superdex.md
  - ../entities/paper-dexholdem.md
  - ../entities/paper-robot-juggling-athenazero.md
  - ../entities/paper-artmanip.md
  - ./contact-dynamics.md
  - ./tsid.md
  - ./whole-body-control.md
  - ../tasks/loco-manipulation.md
  - ../methods/grasp-pose-estimation.md
  - ../queries/grasp-policy-selection.md
  - ../comparisons/anygrasp-vs-graspnet.md
  - ./visuo-tactile-fusion.md
  - ../methods/tactile-impedance-control.md
  - ../entities/paper-ila-interaction-latents-as-actions.md
  - ../entities/paper-accrue-continual-off-policy-rl.md
  - ../entities/paper-imitation-learning-contact-rich-tasks-survey.md
  - ../entities/paper-genesis-handover.md
original:
  - ../../sources/papers/contact_rich_il_survey_tsuji_reading_2506_13498.md
sources:
  - ../../sources/papers/contact_planning.md
  - ../../sources/papers/contact_dynamics.md
  - ../../sources/papers/chord_nvidia_video_to_data_2026.md
  - ../../sources/papers/vtap_gripper_arxiv_2607_15448.md
  - ../../sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md
  - ../../sources/papers/softvtbench_arxiv_2607_04234.md
  - ../../sources/sites/humantouch-xsparkai.md
  - ../../sources/papers/n0_foundation.md
  - ../../sources/papers/n0_twam.md
  - ../../sources/papers/teledexter_arxiv_2607_11481.md
  - ../../sources/papers/nestdex_arxiv_2608_13362.md
  - ../../sources/papers/robot_juggling_arxiv_2608_26800.md
  - ../../sources/papers/fa_rdp_arxiv_2607_28596.md
  - ../../sources/papers/distributed_whole_arm_interaction_soft_robot_arxiv_2608_30773.md
  - ../../sources/papers/contact_rich_imitation_learning_survey_doi_10_1177_02783649261417694.md
  - ../../sources/papers/genesis_handover_arxiv_2610_08003.md
---

# Contact-Rich Manipulation（接触丰富型操作）

**Contact-Rich Manipulation**：那些必须利用接触力、摩擦、约束和接触序列本身才能完成的操作任务，例如插拔、拧瓶盖、推门、卡扣装配、双手推箱等。

## 一句话定义

这类任务的难点不是“让手碰到物体”，而是“碰到以后如何稳定地利用接触”。

近期可对照两类学习路线：[ILA](../entities/paper-ila-interaction-latents-as-actions.md) 将接触与施力演化编码为动作潜变量；[ACCRUE](../entities/paper-accrue-continual-off-policy-rl.md) 则研究接触丰富装配任务序列中的持续离策略学习。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CRM | Contact-Rich Manipulation | 多指/多接触约束下的操作任务 |
| WBC | Whole-Body Control | 移动操作中协调力与运动的全身层 |
| IL | Imitation Learning | 接触策略常从示教或扩散策略学习 |
| RL | Reinforcement Learning | 探索接触模式与力控制的路线 |
| 6DoF | Six Degrees of Freedom | 物体位姿级抓取/操作表示 |

## 为什么重要

非接触抓取更多是在自由空间里规划轨迹；接触丰富型操作则必须面对：
- 法向力与切向力约束
- 接触点切换与滑移
- 任务目标与安全约束冲突
- 视觉误差放大为接触失败

这也是为什么操作从 demo 走向工业部署时，往往卡在接触阶段而不是感知阶段。

## 和普通 manipulation 的区别

| 维度 | 无/弱接触操作 | 接触丰富型操作 |
|------|---------------|----------------|
| 控制重点 | 末端到位、抓取姿态 | 接触力、摩擦、阻抗、约束一致性 |
| 失败模式 | 抓空、对不准 | 卡住、打滑、过力、振荡 |
| 建模难点 | 几何位姿 | 动力学 + 接触模型 |
| 常用执行层 | 位置控制即可 | 往往需要阻抗 / 力控 / WBC / TSID |

## 关键组成

### 1. 接触模型
要知道接触在哪、法向朝哪、接触力是否满足摩擦锥，典型形式是 $\|f_{xy}\| \le \mu f_z$。

### 2. 阻抗 / 力控制
完全刚性的轨迹跟踪在插孔、装配、擦拭等任务里很脆弱；允许一定柔顺性才能吸收模型误差。

### 3. 接触时序
很多任务不是单一接触，而是“接近 → 轻触 → 施力 → 滑动/旋转 → 脱离”的阶段切换问题。

### 4. 全身协调
对人形和移动操作平台来说，手在施力时身体也要提供支撑，任务会自然连到 WBC、TSID 和 loco-manipulation。

## 典型任务

- 插头插座 / peg-in-hole
- 旋钮、门把手、抽屉
- 推箱子、扶墙支撑
- 双手装配、擦拭、打磨
- 绳索/链 **自碰撞成结**（[Flying Knots](../entities/paper-flying-knots.md) 的 flying knot 任务）

## 抓取 → 插装 → 精细操作（级联视角）

接触丰富型操作并不是孤立环节，而是一条「抓取 → 插装 → 精细操作」流水线的**中段**：上游决定「能否稳定持握工具或工件」，下游决定「能否在持续接触中输出可控力学」，本页讨论的接触建模与执行层是连接两端的枢纽。

| 阶段 | 主导问题 | 主导模态 | 代表页面 |
|------|----------|----------|----------|
| **① 抓取（pre-contact）** | 在哪儿落爪、怎么转、张多大 | 视觉（RGBD / 点云） | [Grasp Pose Estimation](../methods/grasp-pose-estimation.md)、[AnyGrasp](../entities/anygrasp.md)、[ContactNet](../methods/contact-net.md)、[抓取策略选型 Query](../queries/grasp-policy-selection.md)、[AnyGrasp vs GraspNet](../comparisons/anygrasp-vs-graspnet.md) |
| **② 插装（make-contact）** | 接触瞬间几何/力学的耦合误差 | 视觉自遮挡、触觉瞬态 | 本页 + [Visuo-Tactile Fusion](./visuo-tactile-fusion.md)、[Contact Dynamics](./contact-dynamics.md)、[Hybrid Force-Position Control](./hybrid-force-position-control.md) |
| **③ 精细操作（in-contact）** | 持续力跟踪、滑移检测、阻抗调节 | 触觉 + 本体感受 | [Impedance Control](./impedance-control.md)、[Tactile Impedance Control](../methods/tactile-impedance-control.md)、[TSID](./tsid.md) / [WBC](./whole-body-control.md) |

> **工程含义**：现成的检测式 grasp（① 阶段产物）只交付一个 $(R, t, w, q)$ 候选，**它并不保证 ② 阶段的接触一致性**——夹爪能落到位姿上，不代表落到位姿上之后还能稳定承担插装的法向/切向力。这也是为什么把 ① 单独跑通的 demo，一旦串到真实装配/灵巧任务，往往卡在 ② 与 ③ 的衔接：上游候选必须留出**接触面冗余**（多 Top-K + 摩擦锥过滤），下游执行层必须能在 ② 阶段切到力控/阻抗，否则 ① 越准反而越容易在 ② 撞死。

## 与现有页面的关系

- [Contact Dynamics](./contact-dynamics.md) 提供接触力、摩擦锥和约束一致性的物理基础。
- [TSID](./tsid.md) / [Whole-Body Control](./whole-body-control.md) 提供多任务和力约束执行层。
- [SceneBot](../entities/paper-scenebot.md) — 人形 **contact-prompted tracking** 侧接触接口。
- [CHORD](../entities/paper-chord-contact-wrench-dexterous-manipulation.md) — **接触位置 vs 接触力旋量** 的演示迁移；CWS 奖励覆盖推/撬/滑等瞬态接触阶段。
- [TeleDexter](../entities/paper-teledexter.md) — 灵巧遥操作的 **hand–object co-tracking**：操作员给指尖+物体目标，仿真 RL 学接触切换；工具使用与手内重定向真机平均 **75.2% SR**。
- [NestDex](../entities/paper-nestdex.md) — 本体感觉内层手技能闭环适应接触；时间集成降低闭合后力矩突变（arXiv:2608.13362）。
- [T-Rex](../entities/paper-trex-tactile-reactive-dexterous-manipulation.md) — **学习式触觉反应 VLA**：12 项双手力控/形变/协调真机任务与 **开源触觉 play 数据集**；强调 **异步高频触觉专家** 而非朴素模态拼接。
- [OmniTacTune](../entities/paper-omnitactune-tactile-residual-adaptation.md) — **冻结视觉 + 触觉残差真机 RL**：单臂 xArm7 上四接触丰富任务（插装/开盖/杠杆），**40–80 min** 在线练习、**无需离线触觉演示**；与 T-Rex 形成「短预算插件式适应」vs「大规模触觉 mid-training」对照。
- [FA-RDP](../entities/paper-fa-rdp.md) — **频率自适应视觉–力扩散**：接触前低频多步保接近模态，接触后指示器切 30 Hz 流形蒸馏一步采样；Flexiv 三任务平均 **81.7%**（代码 coming soon）。
- [TouchWorld](../entities/paper-touchworld-tactile-foundation-dexterous-manipulation.md) — **预测–反应式触觉基础模型**：人形 **Wuji** 平台上 **六任务长程** benchmark（浇花/清桌面/杯与插头插入/擦锅/抽纸巾），含 **人为扰动** 设置；**Tactile World Model** 预测视触觉子目标 + **TRT** 高频残差，干净 **65.0%**、扰动 **53.7%** 宏平均。
- [VTAP Gripper](../entities/paper-vtap-gripper.md) — **硬件级指–掌协同**：视触觉主动掌 + FlexiTac 指尖；反应抓取 / 手内 singulation / 1 mm peg-in-hole（arXiv:2607.15448，确认未开源）。
- [TacO](../entities/paper-taco-tactile-sensor-benchmark.md) — **跨模态触觉传感器选型基准**：六硬件 × 三真机任务统一 ACT；插入/重定向等接触丰富场景上 **无通用最佳传感器**。
- [SoftVTBench](../entities/paper-softvtbench.md) — **可变形过程安全评测**：Goal vs Safety Success；FEM 特权态暴露过压「虚假成功」，触觉主要抬高 Safety。
- [Distributed Whole-Arm Interaction](../entities/paper-distributed-whole-arm-interaction-soft-robot.md) — 软臂用嵌入式 IMU 本体感觉历史，从交互中推断物体并组织全臂包裹抓取（arXiv:2608.30773）。
- [Flying Knots](../entities/paper-flying-knots.md) — 绳段 **自碰撞（critical point）** 的动态操作；用 **任务级 ILC + 逆模型 QP** 而非阻抗执行层直接闭环。
- [接触丰富任务中的模仿学习综述](../entities/paper-imitation-learning-contact-rich-tasks-survey.md) — 汇总接触任务的示教采集、视触觉/力觉模态与 IL 方法，补充本页的接触控制视角。
- [Robot Juggling / AthenaZero](../entities/paper-robot-juggling-athenazero.md) — 多指 **抛/接间歇接触**；真机 **正则化记忆学习** 修正落点，**MRS** 保证连续动态动作不撞限位（arXiv:2608.26800；未开源）
- [Project SuperDex](../entities/project-superdex.md) — Meta **接触优先物理 + Studio 资产 + Lab RL** 的灵巧操作全栈平台（已开源；Teleop 计划 Q4 2026）。
- [ArtManip](../entities/paper-artmanip.md) — **铰接物体手内操作**：在自由漂浮基座上 **抓稳 + 推动内部关节** 的双目标耦合；程序化功能抓取 + Teacher–Student RL（[ArtGym](https://github.com/youngcv/artgym) 已开源）。
- [GENESIS-Handover](../entities/paper-genesis-handover.md) — **人机递物的接触边界**：VLM 生成多种任务条件化手-物交互假设，按接收者实时手型选定并持续更新末端目标；ANYmal 移动操作真机 12 人、两方法各 60 次，「无需调整即可使用」6/60 → 16/60（对照 AFT-Handover；arXiv:2610.08003，CoRL 2026，未见官方代码）。接触发生在人手与物体之间，机器人侧解决的是交接前的目标调整，而非持续力控。
- [Manipulation](../tasks/manipulation.md) 是更上层的任务总览；本页强调其中“最难的接触子域”。

## 核心原理

> 本节依据 Tsuji 等人的接触丰富模仿学习综述（arXiv:2506.13498，[通读归档](../../sources/papers/contact_rich_il_survey_tsuji_reading_2506_13498.md)）归纳；标「推断」处为本页整合，非原文表述。

- **为什么常走数据驱动路线**：接触动力学强非线性、对微小位姿偏差敏感，经典阻抗 / 混合力位控制难以随间隙、材料、表面几何扩展；RL 需大量试错且受 sim-to-real 与真机磨损限制，IL 则能直接从人类示教学到力与位置的细微调节。
- **模态分工**：位置管空间对齐，力管柔顺与防损伤，视觉给语境但易被遮挡且无法直接测力，触觉直接反映摩擦 / 滑移 / 形变；多模态融合比单一模态更稳。
- **示教与学习的四象限**：在线 / 离线示教 × 在线 / 离线学习 → 交互式模仿、示教增强 RL、直接模仿、观察学习；接触任务需示教端同时采到力（含力反馈遥操作、力传感工具、触觉手套）。
- **方法族**：BC（RNN / ACT / Diffusion / Mamba）、DMP 及其力感知变体、VAE / 扩散 / VLA 等生成式、IRL / GAIL、多模态 IL、离线 RL 预训练 + 微调；常见组合是「IL 初始化 + RL 精修 / 残差」。
- **推断**：这与本页「接触模型 → 阻抗力控 → 接触时序 → 全身协调」的执行层视角互补——学习策略负责产生意图与参考，柔顺执行层负责吸收接触误差。

## 工程实践

- **先选示教通道**：需要力信息时优先带力反馈的遥操作或 kinesthetic 示教；纯视频观察示教质量高但缺力，且人机动力学不同。
- **执行层保留柔顺**：即使没有触觉 / 力传感，也可用阻抗控制间接调力（综述指出视觉等间接模态无法提供精确力控）。
- **补偿复合误差**：BC + action chunking 会放大误差，可叠加残差 RL、纠正标签或 DAgger 类人工纠正。
- **仿真补数据要配 sim-to-real 手段**：域随机化、物理增强、可微仿真、少量真机微调；接触越多差距越大。
- **按阶段挑传感器**：触觉传感器耐久与集成仍是瓶颈，选型证据见 [TacO](../entities/paper-taco-tactile-sensor-benchmark.md)。

## 局限

- 力 / 触觉数据稀缺，现有机器人数据集规模（约 10 万–百万级）远小于视觉语言数据；触觉硬件多停留在研究阶段。
- 基础模型 / VLA 的成功多在准静态位置控制任务（推物、叠布），**需要调力的动态接触任务仍是开放问题**（综述 §4.3.2）。
- 第三人称示教存在视角与外观差距，接触区遮挡使视觉下任务「非完全可观」。
- BC 类方法缺乏自适应、受复合误差影响；IRL 存在奖励歧义。
- 本节依据的综述为方法分类，不提供统一的定量基准；本页所列各论文的具体数字以其各自来源页为准。

## 机制与关系图

```mermaid
flowchart TD
    S1["1. 抓取 (pre-contact): 视觉 RGBD/点云定位候选位姿"] --> S2["2. 插装 (make-contact): 视触觉与接触建模应对瞬间误差"]
    S2 --> S3["3. 精细操作 (in-contact): 触觉 + 本体感受持续调力与防滑移"]
    Pol["上层策略学习 (IL / RL / VLA 产生意图与参考轨迹)"] --> Exec["柔顺执行层 (阻抗 / 力位混合 / WBC / TSID)"]
    Exec --> Phys["接触物理硬边界: 法向非负, 摩擦锥 ||f_xy|| <= μ f_z, 接触时序切换"]
    Phys -->|"触觉与力反馈信号"| Pol
    S3 -.-> Exec
```

## 常见误区

- **误区 1：接触丰富型操作就是更难的抓取。**
  不完全对。抓取强调是否抓住，contact-rich 更强调持续接触中的力学控制。
- **误区 2：只要视觉足够准，就不需要力控。**
  接触几何误差通常会被放大，纯视觉定位很难替代柔顺执行。
- **误区 3：接触力不需要物理约束。**
  错。摩擦锥、法向非负和接触一致性是执行层的硬边界。

## 参考来源

- [sources/papers/contact_planning.md](../../sources/papers/contact_planning.md) — 接触隐式优化、多接触规划与接触序列组织
- [sources/papers/contact_dynamics.md](../../sources/papers/contact_dynamics.md) — 接触力、摩擦约束与动力学建模基础
- [sources/papers/vtap_gripper_arxiv_2607_15448.md](../../sources/papers/vtap_gripper_arxiv_2607_15448.md) — VTAP 指–掌协同接触丰富夹爪
- [sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md](../../sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md) — TacO 跨模态触觉真机 IL 基准
- [sources/papers/softvtbench_arxiv_2607_04234.md](../../sources/papers/softvtbench_arxiv_2607_04234.md) — SoftVTBench 可变形视触觉安全基准
- [sources/papers/teledexter_arxiv_2607_11481.md](../../sources/papers/teledexter_arxiv_2607_11481.md) — TeleDexter hand–object co-tracking 灵巧遥操作
- [sources/papers/nestdex_arxiv_2608_13362.md](../../sources/papers/nestdex_arxiv_2608_13362.md) — NestDex：闭环本体感觉手技能 + 时间集成
- [sources/papers/fa_rdp_arxiv_2607_28596.md](../../sources/papers/fa_rdp_arxiv_2607_28596.md) — FA-RDP 频率自适应反应扩散
- [sources/papers/genesis_handover_arxiv_2610_08003.md](../../sources/papers/genesis_handover_arxiv_2610_08003.md) — GENESIS-Handover 生成式任务导向人机递物
- Mordatch et al., *Contact-Invariant Optimization for Hand Manipulations*

## 关联页面

- [ALK Retarget](../entities/paper-alk-keypoint-retargeting.md)：单次接触丰富示范的关键点锚定与柔顺重放。

- [SuTaR](../entities/paper-sutar.md) — 通过训练期代理模型搜索并验证触觉残差目标，部署移除搜索；区分已公开仿真检查点与真机权重。

- [DexTrust](../entities/paper-dextrust.md) — 用接触门控决定残差 RL 可相信的参考，区分接触前手物距离和接触后物体运动。

- [Xianyi Cheng Stanford 接触与灵巧性讲座](../entities/talk-xianyi-cheng-contact-robotic-dexterity.md) — 从接触模式、方向柔顺、环境辅助与不确定性收敛理解操作鲁棒性。

- [Query：接触力旋量闭环知识链](../queries/contact-wrench-closed-loop.md) — 本页是四层闭环链的 **④ 接触丰富操作策略层**，感知→力旋量→控制的最终落地
- [Manipulation](../tasks/manipulation.md)
- [Grasp Pose Estimation](../methods/grasp-pose-estimation.md) — 上游 ① 抓取阶段的感知主线
- [抓取策略选型 Query](../queries/grasp-policy-selection.md) — ① 阶段的方案选型
- [AnyGrasp vs GraspNet](../comparisons/anygrasp-vs-graspnet.md) — ① 阶段检测式 grasp 家族对比
- [ContactNet](../methods/contact-net.md) — 基于点云的接触面预测模型
- [Contact Dynamics](./contact-dynamics.md)
- [TSID](./tsid.md)
- [Whole-Body Control](./whole-body-control.md)
- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [Impedance Control](./impedance-control.md)
- [Tactile Impedance Control](../methods/tactile-impedance-control.md)
- [Hybrid Force-Position Control](./hybrid-force-position-control.md)
- [DexBench](../entities/dexbench.md) — 工业侧把插入/紧固/擦拭/倾倒收成 OSC 诊断 + 状态终态规格
- [DexHoldem](../entities/paper-dexholdem.md) — 薄牌/筹码真机接触：做成但扫飞邻物记 DC，不算 SPSR
- [FWBC-VLA](../entities/paper-fwbc-vla.md) — 无传感器接触残差支撑擦白板 / 带闭门器开门的轮足 loco-manip
- [Visuo-Tactile Fusion](./visuo-tactile-fusion.md)
- [TacO（触觉传感器操作基准）](../entities/paper-taco-tactile-sensor-benchmark.md) — 接触丰富任务上的跨模态触觉选型证据
- [SoftVTBench（可变形视触觉安全基准）](../entities/paper-softvtbench.md) — 过程级物理安全 vs 终端 Goal
- [HumanTouch（人手全掌触觉采集）](../entities/humantouch.md) — 可规模化人侧接触–运动–视觉数据（压阻手套；首批约 100 h 已公开）
- [Nimo Robotics：N1 Glove / D1 Hand / Nimo Core](../entities/nimo-robotics-contact-intelligence.md) — 厂商首发的匹配运动学示教与视觉/触觉/声音接触操作方案，尚无公开可复现评测或源码。
- [NeoteAI 𝒩₀-Foundation / TWAM](../entities/neoteai.md) — NeoReal/NeoSim 接触套件 + 触觉原生 WAM
- [EgoPHI](../entities/paper-egophi.md) — **ego 视觉** 预测双手–物体 mesh **per-vertex 接触与 3D 力**；SOFA 仿真监督 + 透光真机 sim-to-real（arXiv:2608.13014；ETH SIPLAB）
- [FM-VLA](../entities/paper-fm-vla.md) — 力觉长程记忆 VLA：接触事件计数与非马尔可夫接触操作（arXiv:2607.18231）
- [FA-RDP](../entities/paper-fa-rdp.md) — 频率自适应视觉–力扩散：接触前保多模态、接触后 30 Hz 一步反应（arXiv:2607.28596）
- [TF²-Steering](../entities/paper-tf2-steering-tactile-forecast.md) — 触觉预测与实时触觉在速度场上修正动作，双手灵巧真机六任务平均进度得分 71.5%（PSR，非二值成功率；arXiv:2611.01483）
- [Yale OpenHand Model F3](../entities/yale-openhand.md) — 腕相机形变估力、免 FT 力控擦拭/插销/书法（硬件已开源，力估论文审稿中）
- [TF-ART 触觉/力觉综述](../entities/paper-tf-art-tactile-force-survey.md) — 接触学习的多模态+多阶段坐标（arXiv:2608.07558）
- [Query：接触丰富操作实践指南](../queries/contact-rich-manipulation-guide.md)
- [DAPL 杂乱场景外在灵巧](../entities/paper-dapl-extrinsic-dexterity-clutter.md)
- [PRISM](../entities/paper-prism.md) — 无 force/触觉输入的多项式本体柔顺；LIBERO 接触力曲线（arXiv:2607.23473）


- [接触丰富任务中的模仿学习综述（SAGE / IJRR）](../../sources/papers/contact_rich_imitation_learning_survey_doi_10_1177_02783649261417694.md)

## 推荐继续阅读

- Posa et al., *Trajectory Optimization with Discontinuous Contact Dynamics*
- 接触隐式优化 / 阻抗控制综述
- [Query：做机器人操作用模仿学习还是 RL？](../queries/il-for-manipulation.md)

## 本体感知盲装配实例

- [Blind Precise Assembly](../entities/paper-blind-proprioceptive-assembly.md) — 仅用关节状态与动作历史完成多样零件精密装配；`mjfit` 为训练提供带真实间隙的 MuJoCo 几何。

### 灵巧手的任务、动作与接触三层

[灵巧操作分层策略综述](../entities/paper-hierarchical-dexterous-policy-survey.md) 按职责拆分任务决策、动作生成和接触执行，强调在动作更新间响应滑移，并按层验收接触恢复和整任务成功。

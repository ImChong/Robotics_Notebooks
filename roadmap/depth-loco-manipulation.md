# 移动操作（Loco-Manipulation）

**首屏导读**：

- **为谁**：想让机器人边走边动手（搬箱、开门、端托盘）的人。
- **路径**　Stage 0–3 从行走与操作耦合到搬运技能。接触、导航和触觉任务可直接去 Stage 5。选用统一模型时加读 Stage 4。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支。

## 按目标选读

<a id="study-guide"></a>

- **起步**　已有行走控制器与桌面抓放基线，先读[全身协调](../wiki/concepts/whole-body-coordination.md)。在固定脚位下改变箱体位置，查清哪一步先碰到手臂可达或支撑边界。
- **任务选读**　按[搬运分段验收](#lab-d16)做 T3 仿真。无可行接近路径时停止下发抓取，换站位后重新观测。只做接触或导航，可从 Stage 3 直接到 Stage 5。
- **研究复现**　对读 [HOMIE](../wiki/entities/paper-loco-manip-161-040-homie.md) 的上半身控制接口和 [PILOT](../wiki/entities/paper-pilot-perceptive-loco-manipulation.md) 的统一控制。固定箱体、起点和训练预算，两种控制方式在负载变化时各在哪一段失效？
- **带回主线**　给 [M12](motion-control.md#module-m12) 交各段进入数、成功数、全程成功率和运输失衡的首帧。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>全景与前置<br/><em>行走 × 操作耦合问题</em>"]
  S1["<b>Stage 1</b><br/>全身控制基座<br/><em>WBC / 上下身解耦分层</em>"]
  S2["<b>Stage 2</b><br/>数据入口<br/><em>遥操作 / 无机器人示范 / 合成</em>"]
  S3["<b>Stage 3</b><br/>全身技能学习<br/><em>跟踪 + 残差 / 视觉分层</em>"]
  S4["<b>Stage 4</b><br/>统一模型<br/><em>生成式 / VLA / WAM</em>"]
  S5["<b>Stage 5</b><br/>进阶方向<br/><em>接触 / 导航联合 / 产业栈</em>"]

  S0 --> S1 --> S2 --> S3
  S3 -->|"接触 / 导航 / 触觉"| S5
  S3 -. "选做统一模型" .-> S4
  S4 --> S5

  classDef stage fill:#142a3a,stroke:#3498db,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是已经分别摸过 locomotion 和 manipulation、想把两者在动力学与控制层面真正耦合起来的人
- 核心心智模型：移动操作不是"行走 + 操作"的简单叠加——手臂运动会干扰质心平衡，步态振动会干扰操作精度，**全身协调层**才是主角
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么

**和主路线的关系：**
- 带 [M05 传统控制](motion-control.md#module-m05)或 [M07 学习控制](motion-control.md#module-m07)中的一条可复跑行走基线，再加 [M09 桌面抓放](motion-control.md#module-m09)。
- 上肢精细接触问题在 [接触操作纵深](depth-contact-manipulation.md) 展开，本路线聚焦"移动中的操作"
- 需要语义指令时参考 [VLA 纵深](depth-vla.md)，使用 [BFM 纵深](depth-bfm.md)的全身行为先验时接入[目标过期与恢复记录](depth-bfm.md#lab-d26)。

---

## Stage 0 全景与前置：行走 × 操作的耦合问题

**先建立问题意识：为什么"独立优化行走和操作再简单合并"通常不可行。**

### 前置知识
- 理解浮动基、质心与接触约束。独立跑通过一种行走控制器和一项桌面操作。
- 使用全身控制器时补主路线 L4 的 WBC。仿真即可。

### 核心问题
- 全身动力学耦合：手臂运动如何干扰质心平衡、步态如何干扰末端精度
- 接触丰富与多约束：足端地形接触与末端物体接触怎么并发管理
- 移动操作任务谱系：家务 / 体育 / 极端环境 / 人机协作各自考验什么能力

### 推荐做什么
- 在仿真里给行走中的人形加一个 2 kg 手持负载，观察不做补偿时的失稳模式
- 读任务页把 2024–2026 技术路线（分层 / 生成式 / VLA / 残差 / 触觉增强）过一遍，画一张自己的分类表

### 推荐读什么
- [移动操作中的全身协同 PAC 综述](../wiki/entities/paper-whole-body-coordination-mobile-manipulation.md) — 从站位、动作生成与实时反馈责任划分切入，附录 B/C 核对动作宽度与评测条件。
- [HSI 与 HOI 六条全身接触路线](../wiki/overview/humanoid-hsi-hoi-six-contact-routes.md) — 按目标来源、技能接口与反馈/预测区分方法，适合先建立任务分类坐标。
- [Loco-Manipulation 任务页](../wiki/tasks/loco-manipulation.md) — 本路线的任务地图与技术路线总入口
- [Whole-Body Control](../wiki/concepts/whole-body-control.md) 与 [Whole-Body Coordination](../wiki/concepts/whole-body-coordination.md)
- [Manipulation 任务地图](../wiki/tasks/manipulation.md) 与 [Humanoid Locomotion](../wiki/tasks/humanoid-locomotion.md)
- [ULTRA 统一移动操作综述](../wiki/tasks/ultra-survey.md)

### 学完输出什么
- 能解释移动操作为什么比"行走 + 操作"难，难在哪一层
- 拿到一篇新论文能判断它属于分层、生成式、VLA 还是残差路线

---

## Stage 1 全身控制基座：WBC 与上下身解耦分层

**工程上最常见的第一步：下身管平衡与行走，上身管操作目标，中间用接口解耦。**

### 前置知识
- Stage 0 内容
- 采用已有控制器时核对可用指令、观测和控制周期。自行训练行走策略时再补 [RL 纵深路线](depth-rl-locomotion.md) Stage 0–2。

### 核心问题
- 经典分层（HLC 给末端目标 + LLC 全身执行）与端到端全身策略的取舍
- HOMIE / FALCON 一系上下身解耦的接口设计：上身关节目标 + 下身速度/姿态命令
- 感知怎么进低层：高程图 / 深度如何让 LLC 在楼梯与非结构化地形上稳住操作（PILOT）
- 力交互场景（推重物、拖拽）下 MPC 与 RL 怎么组合

### 推荐做什么
- 复现一个上下身解耦的开源工作（如 HOMIE 思路）：下身 RL 行走 + 上身关节直接跟踪
- 对比"上身固定 / 上身随机动作"两种课程下，下身策略的抗扰能力

### 推荐读什么

- [ORCS](../wiki/entities/orcs.md) — 在 SONIC 或 SuperMimic 冻结基座上做特权 LoRA 后训练，核对仿真真值与部署观测的边界。
- [运动基座与全身跟踪（loco-manip 161 分类）](../wiki/overview/loco-manip-161-category-01-motion-base-wbt.md) 与 [上身接口](../wiki/overview/loco-manip-161-category-02-upper-body-interface.md)
- [MPC-WBC 集成](../wiki/concepts/mpc-wbc-integration.md)
- [HOMIE](../wiki/entities/paper-loco-manip-161-040-homie.md) 与 [FALCON](../wiki/entities/paper-loco-manip-161-109-falcon.md) — 上下身解耦锚点
- [PILOT](../wiki/entities/paper-pilot-perceptive-loco-manipulation.md) — 感知统一低层 LLC
- [AGILE](../wiki/entities/paper-agile-humanoid-loco-manipulation.md) — NVIDIA Isaac Lab + RSL-RL 全生命周期工作流（Prepare→Train→Evaluate→Deploy），描述符驱动 Sim2Sim/真机 I/O；G1 与 Booster T1 双机验证 locomotion/recovery/motion imitation/loco-manipulation 五类技能，上身专家微调 GR00T N1.5 仿真闭环 pick&place 90%；已开源
- [HTD 解耦 WBC](../wiki/entities/paper-humanoid-touch-dream.md)（CMU/UTA/Bosch，IROS 2026）— Humanoid Touch Dream 的下肢+腰控制器实现：Isaac Lab 单 GPU 训 teacher，再 BC→DAgger 蒸馏出可部署 student，跟踪速度与极端躯干姿态并零样本落到 G1；把"上下身解耦"从接口图落成可跑代码（BSD-3-Clause 已开源），VR 遥操作与上层 HTD 策略仍待发布
- [Agility WBC Foundation Model（Motor Cortex）](../wiki/entities/agility-wbc-foundation-model.md) — 面向物流搬运的闭源 WBC 接口样本：用自由空间 SE(3) 手/躯干目标 + 根位置跟踪（而非关节角或纯速度）驱动 `<1M` LSTM，配合全工作空间均匀采样支撑 23 kg 级重物抗扰与迈步复原
- [FORGE：力感知多粒度移动操作](../wiki/entities/paper-forge-force-aware-loco-manipulation.md) — 速度/足端/双腕/载荷命令与冻结 locomotion 先验的残差协调。
- [PolyMorphWBC：跨臂形态四足移动操作](../wiki/entities/paper-polymorphwbc-quadruped.md) — 用末端轨迹预览自动协调底座与机械臂 IK。
- [ALORE](../wiki/entities/paper-alore.md) — 固定四足 WBC + 物体速度策略 + TAMP，理解大件推拉的高低层接口及论文、代码、真机感知条件差异。
- [Floating-Base Distillation：低层仿真替身加速上层技能](../wiki/entities/paper-floating-base-distillation.md) — 用同一冻结 WBC 接口训练高层技能，比较 Direct 与轨迹对齐 Mimic FBC，重点核对站立任务失败率和摊销采样时间（仅仿真）。
- [Humanoid Hanoi：共享 WBC 的长程技能组合](../wiki/entities/paper-notebook-humanoid-hanoi-investigating-shared-whole-body-c.md) — Stage 1 的统一低层控制接口与技能交接故障诊断；七次搬箱 DR 仿真 Extended 47%、Digit V3 真机 6/15，官方只开源基准环境。
- [ACAP｜单机异步控制组调度](../wiki/entities/paper-acap.md) — 区分同一机器人内的多控制组异步并行调度与多机器人协作；用真机耗时对照并核对任务失败口径。

### 学完输出什么
- 一个"下身行走 + 上身跟踪"的分层全身控制 demo
- 能说清解耦接口（关节 / 末端 / 速度命令）各自的表达力边界

---

## Stage 2 数据入口：遥操作、无机器人示范与合成数据

**移动操作的数据比桌面操作贵一个量级：全身遥操作、可穿戴采集与合成生成是三大入口。**

### 前置知识
- Stage 1 内容

### 核心问题
- 全身遥操作的方案谱系：外骨骼 / VR / 动捕，各自的带宽与成本
- 无机器人示范（UMI 一系、可穿戴设备）怎么绕过昂贵的真机采集
- 合成数据路线：单条演示怎么扩成千条轨迹（HumanoidMimicGen）、3DGS 合成怎么替代遥操作（LEGS）
- 人类视频（egocentric）到机器人动作的映射还差什么

### 推荐做什么
- 用键盘 / VR 在仿真里遥操作一个人形完成"走过去 + 拿起箱子"，感受接口带宽瓶颈
- 读 HumanoidMimicGen 的技能片段适配管线，画出"1 条演示 → 1000 条轨迹"的数据流图

### 推荐读什么

- [Hi-H2H](../wiki/entities/paper-hi-h2h.md) — 把同步人类全身运动和第一视角视频用作中期训练，比较不同动作监督空间及真机示教成本。

- [InterHarness](../wiki/entities/interharness.md) — 目标机体技能组合与视觉 critique 转为可执行质量门控；公开回放子集并非完整动力学数据。

- [HuScale：用物体关键点扩增移动操作数据](../wiki/entities/paper-huscale.md) — 以可复用原子技能生成全身参考，再用闭环跟踪器采样成功示教；与直接用人体动作训练区分。

- [ReEnact](../wiki/entities/paper-reenact.md) — 先提取视频任务语义，再面向 G1 合成经仿真验收的示范；区分闭环模拟与真机。
- [Teleoperation 任务页](../wiki/tasks/teleoperation.md)
- [数据与遥操作（loco-manip 161 分类）](../wiki/overview/loco-manip-161-category-07-data-teleop.md) 与 [Loco-Manip 8 篇数据入口技术地图](../wiki/overview/loco-manip-8-papers-technology-map.md)
- [HumanoidMimicGen](../wiki/entities/paper-humanoidmimicgen.md) 与 [LEGS](../wiki/entities/paper-legs-embodied-gaussian-splatting-vla.md)
- [RobotMover](../wiki/entities/paper-robotmover.md) — 无机器人示范分支：从人—物动捕抽取交互链，在仿真学 Spot 已抓持后的大件移动，不包含自主抓取。
- [EgoLoAF](../wiki/entities/paper-egoloaf.md) — 从胸前手机视频重建躯干与手部动作，无需穿戴式运动跟踪；查看动作监督、显式手物条件与人时对照的边界。
- [HumanX：XGen + XMimic](../wiki/entities/paper-hrl-stack-05-humanx.md) — 从单目人类视频重定向并合成锚点-物体交互数据，基于 PPO/DAggerBC 学全身交互；官方有 XGen 编辑器与 XMimic 仿真代码，完整真机部署仍需自建。
- [VIRGO：按参考执行的全身视觉扩散策略](../wiki/entities/paper-virgo-2611-35328.md) — 对照分组 PPO 教师、混合 BC/DAgger 和 G1 机载点云；区分轨迹进度与完整成功率。
- [SUGARv2：合成交互参考驱动的视觉全身操作](../wiki/entities/paper-sugarv2-humanoid-interaction-reference.md) — 无初始遥操作示范，用任务模板生成机器人—物体轨迹与手部接触标签；对比本阶段的演示扩增路线（论文 §3.2）
- [HALOMI](../wiki/entities/paper-halomi-humanoid-loco-manipulation.md) — 主动感知 + 无机器人示范
- [HALO：人机对齐的全身移动操作示教](../wiki/entities/paper-halo-2611-16439.md) — Stage 2 有机器人示教分支：在采集时保留底盘非完整运动约束，联合训练双臂与底盘速度，和 HALOMI 无机器人路径互为对照

### 学完输出什么
- 能为给定预算（有 / 无真机、有 / 无动捕）选出可行的数据采集方案
- 一份自己任务上的数据入口对比笔记（遥操作 / 无机器人示范 / 合成）

---

## Stage 3 全身技能学习：跟踪 + 残差与视觉分层

**有了数据和基座，怎么把"搬箱子、开门"这类全身技能真正学出来并迁移到真机。**

### 前置知识
- Stage 2 内容
- **按数据来源选先修**　目标机器人遥操作示范先检查对时和动作单位。跨骨架的人体参考接[模仿学习纵深](depth-imitation-learning.md) Stage 2，核对单段跟踪。合成示范须留出未见场景。仅在策略采用扩散模型时补该路线 Stage 3。

### 核心问题
- 预训练全身先验 + 物体条件残差（ResMimic）为什么比从零训任务策略高效
- 视觉分层 sim2real（VisualMimic）：关键点跟踪低层 + 深度 visuomotor 高层怎么切
- 负载与动力学变化怎么在线适配（SplitAdapter 的因子化 latent）
- 全身模仿的数据侧技巧：上身全库 + 下身精选库（CWI）解决什么问题

<a id="lab-d16"></a>

### 把“没抓住”拆成站位、抓稳与运送

先做[规划实验](depth-motion-planning.md#lab-n2)，读取 `runs/roadmap/n2/handoff.json`。`reroute` 到达 `ready` 后，将 `final_xy_m` 从基座系变换到任务系，复核目标是否可达。`blocked` 返回 `hold`、`reason=no_path` 且 `can_hold=true` 时停止下发抓取，记录换站位请求。若检查点返回 `unsafe`，中止仿真，不能假定原地保持仍然安全。换站后重新观测并重算，旧轨迹作废。平面规划只覆盖手臂接近，底盘、箱体与支撑碰撞另验。

在同一仿真搬箱任务中，交叉改变起点和负载，冻结抓取器与控制周期。逐回合检查到达可抓取站位、提起后无相对滑移、送到目标并平稳放下。分别报每段成功数与进入该段的回合数，再以所有起始回合为分母报端到端成功率。把站位不可达、接触失效与运输失衡分开，交给 [M12](motion-control.md#module-m12)。

**T3 对照**　用相同起点、箱体和负载，比较先定底盘再规划手臂与联合选择站位和末端姿态。若用 BFM，附同一轮的失衡和重授权时间线。进入 Stage 5 做接触或导航时，复用这份回放即可。

### 推荐做什么
- 在开源全身跟踪基座（GMT / SONIC 类）上加一个物体条件残差任务，跑通仿真搬箱
- 逐项消融：去掉预训练先验、去掉残差、去掉物体观测，记录哪个环节掉点最狠

### 推荐读什么

- [POINSOT](../wiki/entities/paper-poinsot.md) — 五点显式动作接口统一程序化示范、VLA 和冻结 WBC；用配对楼梯轨迹与位置反馈率消融区分表示、反馈与真实技能切换。
- [AnthroVLA](../wiki/entities/paper-anthrovla.md) — 四末端+冻结 S0，A-RTC 固定观测锚点、承诺前缀重表达和时间同步，G1 真机任务与仿真交接对照。
- [SteerWBC](../wiki/entities/paper-steerwbc.md) — 核对六关键点掩码、航向系位姿误差与 50 Hz 低层执行。官网提供 MuJoCo/ONNX 浏览器演示，[研究仓](https://github.com/zhangjingze21/SteerWBC)仍为发布占位，完整训练与真机部署代码待发布。
- [SIMON](../wiki/entities/paper-simon-agentic-humanoid.md) — 用冻结全身跟踪器执行搬箱参考，按参考与执行的偏差区分站位、接触和运输失败，再修订动作程序。
- [CoLM](../wiki/entities/paper-colm-humanoid.md) — 对物体姿态施加条件并以共享交互场跟踪参考；逐条训练策略，不是单一通用控制器。
- [Whole-Body Tracking Pipeline](../wiki/concepts/whole-body-tracking-pipeline.md)
- [ResMimic](../wiki/entities/paper-resmimic.md) 与 [VisualMimic](../wiki/entities/paper-notebook-visualmimic.md)
- [DAPR](../wiki/entities/paper-dapr.md) — 固定几何改变密度，用交互历史估计动力学与反事实区域依赖指导残差；区分执行失败和参考失配（补充材料待核验）。
- [KIT](../wiki/entities/paper-kit-keep-in-touch.md) — 生成视频接触记录贯通重定向和可微残差学习；分别验收交付、负荷及抓握几何。
- [FACET](../wiki/entities/facet-impedance.md) — 用虚拟阻抗目标训练柔顺移动，区分四足实机和移动操作仿真设置。
- [MotionRelay](../wiki/entities/paper-motionrelay.md) — 生成式参考与全身跟踪并行，评估动作续接、命令切换和执行缓冲。
- [Beyond Hitting：多技能羽毛球与定向回球](../wiki/entities/paper-beyond-hitting-2612-03794.md) — 对照多 AMP 先验和任务条件化选招；实机命中不等于落入目标区。
- [FreeStrike](../wiki/entities/paper-freestrike.md) — 以一次最近接触和事件门控兼容平衡、触球、出球，区分仿真落区与真机出球方向速度；源码与论文配置需分别验收。
- [RoboMo](../wiki/entities/paper-robomo.md) — 用运动跟踪器引导可微世界模型，连接动作生成与全身控制。
- [ADLIB](../wiki/entities/paper-adlib.md)：以运动库、快速感知适配和按需重规划为三层，对照持续调用上层与局部纠偏的代价。
- [Holosoma-Tracker：G1 局部与世界系全身跟踪](../wiki/entities/paper-holosoma-tracker.md) — 用同一评测协议对照局部参考与根位姿反馈；先做仿真，再分别验收真机漂移、腕姿和完成率。
- [SUGARv2：合成参考 → 特权教师 → 视觉学生](../wiki/entities/paper-sugarv2-humanoid-interaction-reference.md) — 以共同的 reference-based mimic 奖励连接教师训练、蒸馏和 PPO；注意五任务策略分别训练（论文 §3.3、§4.1）
- [BSP：身体图式连接视觉与高效移动操作](../wiki/entities/paper-body-schema-policy.md) — 关节与连杆 token 分部位查询图像并条件化动作去噪，再交给独立低层；用 SIMPLE 三难度、G1 真机对照及单种子消融理解关节空间接口的取舍。
- [CWI](../wiki/entities/paper-cwi-composite-humanoid-whole-body-imitation.md) 与 [CoorDex](../wiki/entities/paper-coordex-dexterous-humanoid-loco-manipulation.md)
- [SplitAdapter](../wiki/entities/paper-splitadapter-load-aware-loco-manipulation.md)
- [PushMimic：自适应人形推箱](../wiki/entities/paper-pushmimic.md) — 动态参考增强与单阶段蒸馏；跑台验证仍需动捕与改装平掌。
- [重箱支点交替搬运](../wiki/entities/paper-pivot-walking-heavy-box-transport.md) — 对照推滑：地面承重、进度相位训练与无箱体观测部署；真机步态迁移不等于能受控停车。
- [AutoStageRL：视频生成阶段奖励与技能接续](../wiki/entities/paper-autostagerl.md) — 对照基于示范轨迹的训练：视频只提取意图，先检查奖励形状再短训筛选；仿真换本体需分别重训，供给行为与学习策略分开验收。
- [SMPC-to-RL](../wiki/entities/paper-smpc2rl-loco-manipulation.md) — 仿真 SMPC 当可交互专家数据机，稀疏奖励 offline-to-online FastTD3 接冻结低层；Spot 推箱/扶胎与 G1 推箱真机可部署，策略比教师更快
- [FetchMan](../wiki/entities/paper-fetchman.md) — MolmoSpaces 15 万场景脚本演示 → BC → Flow-GRPO 突破 BC 天花板；G1 真机 loco-manip 零样本 73.3%；仿真源码、权重与固定 reset 基准已公开
- [OCLO](../wiki/entities/paper-oclo-online-posture-compliant-loco-manipulation.md) — 不用人体动作数据：从双末端目标在线生成骨盆/躯干姿态，并以力反馈参考偏移实现全身顺应
- [ResGAC](../wiki/entities/paper-resgac-precise-se3-end-effector-tracking.md) — 几何导纳控制（GAC）的 SE(3) 末端跟踪先验 + 残差 RL，G1 上协调手臂/腿/腰；站立插孔成功率 90%
- [RoboDuet](../wiki/entities/paper-roboduet-loco-manipulation.md) — locomotion 与 arm 两个协作策略控制带臂四足，移动中追踪末端 6D 位姿，并验证跨相近四足平台零样本迁移
- [WholeBodyMem](../wiki/entities/paper-wholebodymem.md) — 给人形 VLA 加对象引导的关键帧记忆，保留目标达成前事件，服务动态 loco-manipulation
- [MemSeek](../wiki/entities/paper-memseek.md) — 64对象地图与目标门控使视觉/记忆路径分工，记忆仅接管远距召回身体及视线；38任务公开数据，策略代码待发布。
- [PoolBot](../wiki/entities/paper-poolbot.md) — 站位与击球联合规划 + 行走策略到位复检 + 残差击球，仿真 G1 连续清台（`Alice-in-oven/PoolBot` 已开源）
- [RAPID](../wiki/entities/paper-rapid-humanoid-post-training.md) — 与教师架构无关的后训练：黑箱教师 BC → 学生访问状态蒸馏 → 人工纠正引导的块级 IQL 精炼全身操作策略
- [CURRY：敏捷全身移动操作的视觉条件残差学习](../wiki/entities/paper-curry.md) — 在本体感知基础策略的关节位置动作上叠加视觉残差，避免从深度图从零重学 29-DoF 全身控制
- [Thor：力自适应全身强接触控制](../wiki/entities/paper-hrl-stack-42-thor.md) — FAT2 准静态质心偏移目标 + 上/腰/下三分体共享观测 RL，在无外部力传感条件下提升 G1 持续强接触推拉能力（arXiv:2510.26280v4）
- [Thor2：对齐运动—力先验的人形全身控制](../wiki/entities/paper-thor2.md) — 同步采集 VR 姿态与双手三维力并经动力学可行缩放、有界特征残差训练，兼顾带载补偿与无载跟踪精度（arXiv:2612.05666v1）
- [Motion2Force：运动条件交互力增强](../wiki/entities/paper-motion2force.md) — 为同一重定向动作配上与姿态、足底支撑和关节力矩预算相容的双手力轨迹，以物理一致外载荷增强全身动作模仿训练
- [WBI-Arena：面向物理交互的人形全身智能基准](../wiki/entities/paper-wbi-arena.md) — 配对 600 条实测同步力回放与 10,080 回合分级物理难度闭环评测，暴露跨模式排名反转与接触→运动瓶颈（原 ThorArena，arXiv:2607.06052v2）
- [AWKN-Mark](../wiki/entities/paper-awkn-mark.md) — 保留各阶段之间的机器人和场景状态，比较阶段得分与整任务成功率。官网已列演示数据和 Awaken-HI 训练入口，评测模拟器仍待发布。
- [UpMimic：异构人—物交互的统一物理落地](../wiki/entities/paper-upmimic.md) — 面向异构人体运动与多样物体形状的统一物理落地全身控制框架
- [Equipment-Aware Whole-Body Learning：非完整轮式设备操控](../wiki/entities/paper-equipment-aware-wheeled-maneuvering.md) — 在 MuJoCo Warp 以单点椭球轮接触 + 载荷比例库仑滚阻与设备速度奖励训练非对称 PPO，G1 无需设备运动反馈即可控制轮椅并零样本迁移工业推车（arXiv:2612.30814；未开源）

### 学完输出什么
- 一个能在仿真里完成"走近 + 全身接触搬运"的技能策略
- 对"先验 + 残差"与"从零端到端"两条路线的成本收益判断

---

## Stage 4 统一模型：生成式、VLA 与 WAM

**前沿主战场：把视觉、语言和全身动作放进一个模型，或用世界模型联合预测未来与动作。**

### 前置知识
- Stage 3 内容
- [VLA 纵深](depth-vla.md) Stage 2 水平（知道 VLA 的三段式结构）

### 核心问题
- 统一生成式路线（diffusion / flow matching 全身序列）与分层路线的边界在哪
- 移动操作 WAM 怎么把"预测未来"与"移动 / 操作双动作头"联合（ABot-M0.5、MotionWAM）
- 统一全身 motion token 为什么能让腿执行任务驱动行为（踩踏板、踢球）
- VLA 扩展到全身移动操作还缺什么（数据、频率、安全）

### 推荐做什么
- 读 MotionWAM / ABot-M0.5 的架构图，标出"世界预测"与"动作生成"的信息流交汇点
- 用一个开源 VLA 在移动操作仿真基准（RoboCasa 类）上跑评测，记录失败模式

### 推荐读什么

- [BEHAVIOR Humanoid](../wiki/entities/paper-behavior-humanoid.md) — 统一 SONIC 80D 接口与 10,000 条遥操作示范，按有序阶段验证全身长程任务。

- [Gamma-Zero](../wiki/entities/paper-gamma-zero.md) — 粗交互与细全身运动共同去噪、单向注意力、原始论文接口与公开 checkpoint 分离。

- [QuadArm-VLA](../wiki/entities/paper-quadarm-vla.md) — 四足机械臂的臂体协调发现、解耦控制与结构化12D VLA动作，真机按阶段进度而非整任务成功率评分。

- [Nav2Manip：轮式全身导航与抓取 VLA](../wiki/entities/paper-nav2manip.md) — 22D状态、50×11动作与异步重规划；用规则专家合成数据和 Galbot G1 实机验证，区别人形平衡控制。
- [Σ₀（哈工大深圳）：双先验驱动人形移动操作](../wiki/entities/paper-sigma0-hitsz-loco-manipulation.md) — 对照分开的交互与运动预训练，以及 64 维 SONIC 身体潜变量和 14 维手目标的部署分工。

- [HEX：人形跨本体的形态感知动作专家](../wiki/entities/paper-loco-manip-161-038-hex.md) — 对照 VLM 历史缓存、本体状态预测与全身动作生成的接口。

- [SomaWAM](../wiki/entities/paper-somawam.md)：以力矩着色骨架和结构化接触关系建模全身交互；只在训练时预测骨架，真机以任务进度评估。
- [ζ0](../wiki/entities/paper-zeta0.md)：在 Ψ0 与 GR00T N1.7 上加入场景和身体前瞻，另可对照 G1 采集、训练及 RTC 部署接口。
- [VLA 与世界模型（loco-manip 161 分类）](../wiki/overview/loco-manip-161-category-09-vla-world-models.md)
- [World Action Models（WAM）](../wiki/concepts/world-action-models.md) 与 [VLA](../wiki/methods/vla.md)
- [人形 Loco-Manip 161 篇技术地图](../wiki/overview/humanoid-loco-manip-161-papers-technology-map.md) — 十类能力形成顺序全景
- [MotionWAM](../wiki/entities/paper-motionwam-humanoid-loco-manipulation-wam.md) 与 [ABot-M0.5](../wiki/entities/paper-abot-m05-mobile-manipulation-wam.md)
- [Embo Cortex：35B 统一人形策略](../wiki/entities/embo-cortex.md) — 对照云端姿态生成与机载传感闭环、低层平衡控制的接口；40+ 项真机任务和扩展规律为公司内部报告。
- [FineDex](../wiki/entities/paper-finedex.md) — 从细粒度手物交互生成进入人形仿真预演和真机示例，注意固定摆放与开环边界。
- [Nav4Manip](../wiki/entities/paper-nav4manip.md) — 用下游操作反馈细化接近姿态，避免将进入目标区域等同于末端可操作。
- [HumiAct：导航与操作共享全身 VLA](../wiki/entities/paper-humiact-2611-37799.md) — 把接近、站位和接触放进同一控制栈；对照配对路线的视觉干预、完整组合任务与少量真机试验。
- [WAM-Policy：四足前腿世界动作模型](../wiki/entities/paper-wam-policy.md) — 机械臂 WAM 跨形态迁移并经在线蒸馏和 RL 专家改进。
- [PGX：物理谓词阶段编排 + VLA 技能 + WCL](../wiki/entities/paper-pgx-2611-26596.md) — Stage 4 的分层执行对照：保持 VLA 权重不变，用真实物理事件守卫任务阶段并在世界系稳定站位/接触点；注意其不替代低层 WBC。
- [Awaken-HI：原人体运动 + 机器人动作共享专家](../wiki/entities/paper-awaken-hi.md) — Stage 4 的全身 40D VLA：50K h 人类预训练 + 150 h T800 后训练、八任务均值 93.75%（作者报告）；目前无可运行代码/权重。
- [Emelia](../wiki/entities/paper-emelia.md) — 以 WAM 辅助目标探索，合格轨迹经 PPO 与 DAgger 回流；真机蒸馏策略使用冻结 SONIC 解码器。
- [WEVO：G1 全身 VLA 的部署域视频 WM 后训练](../wiki/entities/paper-wevo-world-model-enabled-vla-loco-manipulation.md) — 用仿真初始化、接触/行走 play 与少量真实自主轨迹校准 WM，SONIC–MuJoCo 执行全身目标；DICE-RL 在视频 WM 中后训练，三任务真机平均成功率 75.0%。
- [DiPLO：自蒸馏扩散全身搬运规划](../wiki/entities/paper-diplo-self-distilled-diffusion-planning.md) — 先用 SBTO 动态可行轨迹训练 DiT + RL 跟踪器，再经 SD:DPO 去除 IK 先验依赖、DA:PPO 对齐物体目标；Stage 4 的生成式全身规划代表。
- [Language-Forcing](../wiki/entities/paper-language-forcing.md) — 全身 WAM 的离线语义监督；用 35D 参考动作和 SONIC 对照仿真与 G1 的闭环成功率。
- [Rhoda Mobile DVA](../wiki/entities/rhoda-direct-video-action.md) — 读详情页的 Mobile DVA 扩展一节。移动底盘和机械臂共享预测视频并统一解码动作，少量移动数据迁移与目标桌混淆均来自公司报告。
- [ω-0](../wiki/entities/paper-omega-0.md) — 潜空间未来观测 embedding 驱动的人形并发 loco-manipulation Joint WAM，G1 上 11 任务 Omni 成功率 81.8%；代码、数据与预训练检查点入口已公开，运行仍依赖外部模型资产（[官方 README](https://github.com/gentlefress/Omega-0/tree/2ca35a3ff9363c54c9c206ca101cdf58028824cb)）
- [HERON-E0：统一技能运动预训练](../wiki/entities/paper-heron-e0.md) — 约10,000小时共享运动latent、三维目标与分层控制；按G1/N3各自频率和目标本体微调协议评估。
- [CHAMP：全身运动先验与跨层动作专家](../wiki/entities/paper-champ-2611-30449.md) — 异构身体/手部运动预训练，SONIC 闭环回放接地后微调 CAE；读 §4.4 区分运动先验、控制接口与特征选层的作用。
- [Kimodo-Policy](../wiki/entities/paper-kimodo-policy.md) — 运动学生成骨干接视觉条件与实测历史，再由 SONIC 执行的 VLA 路线；与 WAM 对比时先检查是否显式预测世界后果，参见 [动作生成 Stage 4](depth-motion-generation.md)
- [HITCH：主动感知 + 分身体部位命令 + 学习型全身跟踪](../wiki/entities/paper-hitch.md) — 本 Stage 的**分层 Agent 基线**，不是端到端 VLA 或显式预测未来的 WAM；用仿真教师的五类基础任务轨迹训练 VLM 调用接口，真机 G1 搬箱 13/20、导航 6/10。比较时须对齐作者调整过的相机、任务指令与时限。
- [RoboReact](../wiki/entities/paper-roboreact.md) — 单帧 egocentric RGB-D + 语言生成人类交互视频并编译成物体中心关键帧技能，测试时去掉 VLM 靠再接地 + HOMIE 执行；G1 长程双臂操作四任务均值 SR 81.3%
- [HAF](../wiki/entities/paper-haf-humanoid-vla-adaptation.md) — 三阶段层次 action flow + DCT 频谱潜空间 SAC，把通才 flow-matching VLA 适配到天工全身 loco-manipulation；均分 70.5%，超 π₀.₅（53.3%）与 GR00T N1.7（38.1%）
- [VioLA](../wiki/entities/paper-viola-human-data-control.md) — 配对 human/robot 动作编码器建共享潜空间，策略预测身体与手部运动潜变量、冻结控制器执行（G1 locomotion 100%、manipulation 88.6%）
- [HUMANO](../wiki/entities/paper-humano-benchmark.md) — 共生知行 100 项人形移动操作大规模基准，统一 64D SONIC 接口测 ID / 七类 OOD / 长程组合与 G1 真机迁移（`Symbiosis-Robotics/HUMANO` 已开源）
- [LocoMan](../wiki/entities/paper-locoman-humanoid-benchmark.md) — 121 项仿真 G1 全身移动操作任务与 14,510 条演示，分开检验能力、控制器兼容与虚实迁移
- [RoboHome](../wiki/entities/paper-robohome.md) — RoboParty 真实户型约束全屋仿真与回滚验证多本体移动操作数据（`Roboparty/RoboHome` 已开源场景管线）
- [Query：人形 Loco-Manip Benchmark 选型指南](../wiki/queries/humanoid-loco-manipulation-benchmark-selection.md) — 从全身控制、分层接口、视觉移动操作、综合泛化与长程接触五视角对比十个基准，给出 G1 Sim2Sim 复现门槛与统一评测协议
- [EgoAlign](../wiki/entities/paper-egoalign.md) — 北航/上海创智学院/川大/阿里巴巴 ATH 提出的 PICO 4 Ultra + 双 GoPro 第一视角人类示范对齐框架，经人体→G1 上半身尺度对齐、两轮控制器在环正割增益细化（滞后补偿右手掌误差 14.27→1.65 cm）与 50 Hz SONIC–MuJoCo 因果重建，零样本真机部署 G1 10 m 搬运（Direct 65%；`LambdaHumanoid/EgoAlign` Apache-2.0 已开源）
- [BodyHarness：通用人形机器人自主系统编排](../wiki/entities/paper-bodyharness.md) — 上层 VLM 场景拆分与技能选择、下层共享骨干专用全身策略，精细抓取时以学习动力学模型预演修正运动 token（arXiv:2612.16041）
- [Ψ0.1：面向长程移动操作的可引导人形 VLA](../wiki/entities/paper-psi-01.md) — 用短期未来图像引导下一步移动与抓取方向，再由 VLA 与 SONIC 落实为全身动作（`physical-superintelligence-lab/Psi01-ImgWM`）
- [SParseToBody：智能体与稀疏全身控制自动生成移动操作](../wiki/entities/paper-sparsetobody.md) — 智能体编写稀疏身体姿势与抓握计划，由冻结平衡控制器执行并依据仿真日志迭代修复接触与完成状态
- [AgentHOI：为冻结全身控制器扩展交互技能](../wiki/entities/paper-agenthoi.md) — 在冻结 BFM 上借助仿真验证并保存新的接触交互程序，无需为新技能重训控制器

### 学完输出什么
- 能画出"分层 / 生成式 / VLA / WAM"四条路线的架构对比图
- 一份移动操作基准上的 VLA 评测与失败模式分析

---

## Stage 5 进阶方向

### 前置知识
- 完成 [Stage 3 的分段验收](#lab-d16)即可做接触、导航或触觉增强。只有研究统一模型与技能执行的联动时才需要 Stage 4。

**方向 A：接触丰富的全身交互**
- [足式机器人未来十年：使命就绪综述](../wiki/entities/paper-legged-robots-mission-readiness.md) — 移动/操作相互支援、接触模式与可行力边界，以及通过验证环境改造扩展后续可达性。
- 从"搬规则箱子"到倚靠、翻越、多点接触交互
- [The Blind Skateboarder](../wiki/entities/paper-blind-skateboarder.md) — 无视觉的动态板面接触与足位收敛，独立模仿技能通过前置/结束 idle 接续。
- 关键词：[Loco-Manip 接触五段链路技术地图](../wiki/overview/loco-manip-contact-technology-map.md)、[接触操作纵深路线](depth-contact-manipulation.md)

**方向 B：导航–操作联合**
- 开放词汇移动操作（OVMM）：导航到哪、以什么姿态到，直接决定操作成败
- 关键词：[3D-IC](../wiki/entities/paper-3d-ic-joint-navigation-manipulation-planning.md)、[LoNG（统一行走、导航与视线）](../wiki/entities/paper-long-humanoid-locomotion-navigation-gaze.md)、[导航纵深路线](depth-navigation.md)

**方向 C：触觉与力觉增强**
- 把接触信号纳入全身策略，而不是只靠视觉与本体感受
- 关键词：[Humanoid Transformer with Touch Dreaming](../wiki/methods/humanoid-transformer-touch-dreaming.md)、[视触融合](../wiki/concepts/visuo-tactile-fusion.md)
- [EgoTrack](../wiki/entities/paper-egotrack.md) — BFM 五点骨盆系增量统一 308K 公开视频与仿真 ILC+视角重建人类示范，G1 仅 5 条遥操作即达 63.2% 进程成功。

**方向 D：产业级长程自主栈与多机协作延伸**
- 跟踪工业界把移动操作串成长时程任务的整机方案，以及去中心化多人形协同搬运前沿
- 关键词：[阿里巴巴（Alibaba）](../wiki/entities/alibaba.md)、[Flexion Reflect v1.0](../wiki/entities/flexion-reflect-v1.md)、[Curr-0](../wiki/entities/current-robotics-curr0.md)、[周日机器人（Sunday Robotics）](../wiki/entities/sunday-robotics.md)、[ACT-1](../wiki/entities/sunday-robotics-act1.md)、[ACT-2（Sunday Robotics）](../wiki/entities/sunday-robotics-act2.md)、[Sunday Memo 家庭 Beta](../wiki/entities/sunday-memo-home-beta.md)（20 户真实家庭叠衣试点与自主占比/接管口径）、[Heave-Ho（去中心化长程多人形协作）](../wiki/entities/paper-heave-ho-2611-22275.md)（arXiv:2611.22275，多智能体身体耦合控制 + 语音领队—跟随者长程协作）

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 行走 × 操作耦合 | [Loco-Manipulation 任务页](../wiki/tasks/loco-manipulation.md) |
| Stage 1 | 全身控制基座 | [HOMIE](../wiki/entities/paper-loco-manip-161-040-homie.md) |
| Stage 2 | 数据入口 | [Loco-Manip 8 篇数据入口技术地图](../wiki/overview/loco-manip-8-papers-technology-map.md) |
| Stage 3 | 全身技能学习 | [ResMimic](../wiki/entities/paper-resmimic.md) |
| Stage 4 | 统一模型 | [人形 Loco-Manip 161 篇技术地图](../wiki/overview/humanoid-loco-manip-161-papers-technology-map.md) |
| Stage 5 | 进阶方向 | [Loco-Manip 接触五段链路技术地图](../wiki/overview/loco-manip-contact-technology-map.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [双/多机器人协作](depth-multi-robot-collaboration.md) — 从单机移动操作拓展到多机闭链共载搬运与协同交接
  - [RL 运动控制](depth-rl-locomotion.md) — 行走底座
  - [接触操作](depth-contact-manipulation.md) — 操作侧的接触力与 IL
  - [遥操作](depth-teleoperation.md) — 上下身解耦采集的常见入口
  - [导航](depth-navigation.md) — 到点移动与全身协调的交界

## 参考来源

- [Loco-Manipulation 任务页](../wiki/tasks/loco-manipulation.md) 与 [人形 Loco-Manip 161 篇技术地图](../wiki/overview/humanoid-loco-manip-161-papers-technology-map.md)
- "Coordinating Locomotion and Manipulation of a Mobile Manipulator" (Yamamoto & Yun, 1994) — 移动操作协调控制起点
- "HOMIE: Humanoid Loco-Manipulation with Isomorphic Exoskeleton Cockpit" (2025) — 上下身解耦与遥操作数据入口代表
- "ResMimic: Residual Learning for Whole-Body Loco-Manipulation" (2025, arXiv:2510.05070) — 先验 + 残差路线代表

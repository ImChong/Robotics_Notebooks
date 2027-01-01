# 人形行为基础模型（BFM）

**首屏导读**：

- **为谁**：想用一个 checkpoint 控住人形全身的人。
- **路径**　从头训练走 Stage 0–3，依次看全景、运动基座、跟踪与预训练。已有跟踪器可从 Stage 2 直接到 Stage 4 检验接口，再按需读 Stage 5。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支；与 [VLA 纵深](depth-vla.md)构成"身体级协调 / 任务级语义"的姊妹路线。

## 按目标选读

<a id="study-guide"></a>

- **起步**　带一段留出动作和可运行的全身跟踪器，读[行为基础模型](../wiki/concepts/behavior-foundation-model.md)，分清高层目标与低层每拍执行的动作。
- **任务选读**　确认 [Stage 2 跟踪器](#tracking-d26)能闭环运行后，先做[过期目标仿真](#lab-d26)（T3）。目标过期后仍执行即判失败。失衡后检查是否等到稳定并重新授权才恢复。
- **研究复现**　从整段参考跟踪到 [HOVER](../wiki/entities/paper-bfm-14-hover.md) 的多目标接口。固定同一模型、初态和延迟，减少可用目标点后，被遮掉目标的关节跟踪误差与跌倒率怎样变化？
- **带回主线**　给 [M12](motion-control.md#module-m12) 一份目标编号到实际执行的时间线，列出拒收原因和未恢复回合。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>全景与前置<br/><em>BFM 定义 / 分类学</em>"]
  S1["<b>Stage 1</b><br/>训练基座<br/><em>RL locomotion / 动捕与重定向</em>"]
  S2["<b>Stage 2</b><br/>跟踪主线<br/><em>DeepMimic → PHC → HOVER</em>"]
  S3["<b>Stage 3</b><br/>预训练三线<br/><em>Goal / Intrinsic / FB 表征</em>"]
  S4["<b>Stage 4</b><br/>适应与整合<br/><em>微调 / 高层 VLA + 低层 BFM</em>"]
  S5["<b>Stage 5</b><br/>进阶方向<br/><em>感知增强 / 评测 / 工业案例</em>"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5
  S2 -->|复用已有跟踪器| S4

  classDef stage fill:#142a3a,stroke:#1abc9c,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是能在仿真里训练 locomotion 策略、想进入"人形全身行为先验"方向的人
- BFM 解决 **身体级协调**：一个 checkpoint 覆盖跟踪、抗扰与多接口全身控制；它不负责语言理解与任务语义，那是 [VLA 纵深](depth-vla.md) 的主题
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么

**和主路线的关系：**
- 本路线是主路线 L5（RL 与模仿学习）之后偏"全身控制侧"的进阶方向，训练侧大量复用 [RL 纵深](depth-rl-locomotion.md) 的经验（PPO、reward 设计、sim2real）
- 动作数据侧与 [模仿学习纵深](depth-imitation-learning.md) 的 motion retargeting 阶段共享管线
- 如果最终目标是"听懂指令的人形整机"，走完 Stage 4 后与 [VLA 纵深](depth-vla.md) 汇合成"高层 VLA + 低层 BFM"双栈

---

## Stage 0 行为基础模型全景与前置

**先分清 BFM 与任务专用 RL、与 VLA 的边界，再进谱系，否则 41 篇论文会读成一锅粥。**

### 前置知识
- Python + PyTorch 熟练
- 理解 RL 基本概念（参考 [Reinforcement Learning](../wiki/methods/reinforcement-learning.md)）
- 对 VLM / VLA 有概念级了解（知道它们管语义，不管全身协调）

### 核心问题
- BFM 与任务专用 RL 的本质区别：跨任务行为先验 + 少 / 零重训适应
- BFM 与 VLA 在机器人栈里各自解决哪一层的问题、为什么常常叠加而不是二选一
- BFM taxonomy 怎么切：预训练三线 × 适应两线

### 推荐做什么
- 精读 BFM 综述 taxonomy，把 41 篇论文地图过一遍，标出自己方向的 3 篇精读
- 用分类学页给 VLM / VLN / VLA / WAM / BFM 各找一个代表工作，写一页纸对照表

### 推荐读什么
- [Behavior Foundation Model](../wiki/concepts/behavior-foundation-model.md) — taxonomy 主入口
- [BFM 41 篇技术地图](../wiki/overview/bfm-41-papers-technology-map.md)
- [VLM / VLN / VLA / VLX / 世界模型分类学](../wiki/comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md)
- [Foundation Policy](../wiki/concepts/foundation-policy.md) — 与 BFM 的母子概念关系
- [人形运控基模：训练、调用与纠偏](../wiki/overview/humanoid-control-foundation-model-training-invocation.md) — 系统梳理本体反馈闭环全身基模的训练范式、上层调用接口与在线纠偏边界

### 学完输出什么
- 能一句话说清 BFM 是什么、不是什么
- 能把任意一篇 BFM 论文放进"预训练三线 × 适应两线"的格子

---

## Stage 1 训练基座：RL locomotion 与动捕数据

**BFM 的两条腿：一条是大规模并行 RL 训练管线，另一条是动捕数据与重定向。**

### 前置知识
- [RL 纵深路线](depth-rl-locomotion.md) Stage 0–2 水平：能在仿真里训练 locomotion 策略
- Stage 0 内容

### 核心问题
- 人形全身 RL 与四足 locomotion 的训练差异（自由度、支撑域、reward 设计）
- 动捕数据（AMASS）长什么样，motion retargeting 要解决什么问题
- 参考动作数据的质量与覆盖度如何影响下游行为先验

### 推荐做什么
- 在 Isaac Lab / legged_gym 里训练一个人形行走策略，熟悉全身 RL 管线
- 用一套 AMASS 数据跑通 retargeting 到目标人形模型，检查关节限位与穿模

### 推荐读什么
- [Motion Retargeting](../wiki/concepts/motion-retargeting.md) 与 [Motion Retargeting Pipeline](../wiki/concepts/motion-retargeting-pipeline.md)
- [AMASS](../wiki/entities/amass.md) 与 [人形参考动作数据集对比](../wiki/comparisons/humanoid-reference-motion-datasets.md)
- [Humanoid-X](../wiki/entities/dataset-bfm-humanoid-x.md) 等 dataset-bfm 系列
- [Reward 设计](../wiki/concepts/reward-design.md)
- [InstantAMP](../wiki/entities/instantamp.md) — 用速度跟踪和起身任务练习两路 AMP 风格奖励，分读数据重定向、世界模型内梯度与仿真 PPO。

### 学完输出什么
- 一条能从动捕数据走到仿真参考轨迹的完整数据管线
- 对"数据侧"与"训练侧"各自瓶颈的第一手判断

---

## Stage 2 跟踪主线：从 DeepMimic 到 HOVER

**BFM 的第一条主干：动作跟踪谱系一步步走向"多模式统一控制"。**

### 前置知识
- Stage 1 的运动基座和参考，或已验证的跟踪器及与目标机型对齐的留出动作。

### 核心问题
- DeepMimic 怎么用模仿 reward 把动捕片段变成可执行策略
- ASE 的对抗式技能嵌入与 DeepMimic 逐片段跟踪的区别
- PHC → MaskedMimic 如何做到"全库跟踪 + 部分目标控制"
- HOVER 的多模式统一（跟踪 / 速度 / 关节多接口共享一个 policy）解决什么工程问题

<a id="tracking-d26"></a>

### 推荐做什么
- 用 PHC / MaskedMimic 开源实现在仿真里跑一个人形动作跟踪 demo
- 对比"单片段模仿"与"全库跟踪"策略在未见动作上的表现

### 推荐读什么
- [Humaniom-WBC](../wiki/entities/humaniom-wbc.md) — SuperMimic、PPO 同环境训练，稠密/五点指令，50Hz关节目标；独立核对 EMA ONNX 与仿真 220/228 完成率。

- [Zero-Tracker：显式运动学支持跨本体跟踪](../wiki/entities/paper-zero-tracker.md) — 共享策略权重，按本体计算雅可比；v2 真机仅验证 G1，其他未见机型结果来自仿真。
- 谱系锚点：[DeepMimic](../wiki/methods/deepmimic.md)、[ASE](../wiki/methods/ase.md)、[PHC](../wiki/entities/phc.md)、[MaskedMimic](../wiki/entities/paper-bfm-17-maskedmimic.md)、[HOVER](../wiki/entities/paper-bfm-14-hover.md)
- [ModSkill](../wiki/entities/paper-bfm-16-modskill.md) — 对照 PHC+ 的全身跟踪和部位控制模块的消融，再用三点跟踪判断局部目标的控制边界。
- [SONIC](../wiki/entities/nvidia-sonic.md)、[BeyondMimic](../wiki/methods/beyondmimic.md) 与 [Holosoma](../wiki/entities/holosoma.md)（Amazon FAR 开源人形全身 RL 训练、推理与 OmniRetarget 一体化框架，支持 IsaacSim/MJWarp/MuJoCo 与 G1/T1 部署）— 工程可用的跟踪基座
- [Whole-Body Tracking Pipeline](../wiki/concepts/whole-body-tracking-pipeline.md)
- [Query：人形动作跟踪方法选型](../wiki/queries/humanoid-motion-tracking-method-selection.md)
- [2026 人形 WBC 12 项开源路线对照](../wiki/comparisons/humanoid-wbc-open-source-12-2026.md) — 按 tracking、跨模态生成、无监督技能和任务级 VLA/移动操作分层，帮助确定 Stage 2 低层控制与后续 Stage 3–4 的接口边界。
- [Teacher-Student 多动作 BFM 学习](../wiki/methods/teacher-student-multi-skill-bfm.md) — BFM 三线之一：特权教师在仿真中学多参考动作跟踪，再蒸馏为单一可部署学生
- [XMimic & XSoma（arXiv:2611.20452）](../wiki/entities/paper-xmimic-xsoma-2611-20452.md) — 用可微世界模型和 JAX 多卡缩短 G1 参考跟踪 / 地形速度跟踪达标时间；与原 [XMimic 独立工作](../wiki/entities/paper-xmimic-jax.md) 区分论文版本与训练目标。
- [MacMimic](../wiki/entities/macmimic.md) — Apple Silicon 上的本地跟踪训练；区分 LAFAN1 同集阈值、独立动作泛化与真机闭环。
- [MoViC（arXiv:2611.19998）](../wiki/entities/paper-movic-monocular-video-whole-body-control.md) — 局部重建 DFM 形成 320-D θ 时间上下文 + 下一步显式参考，PPO Transformer 跟踪 PM01；仿真消融 SR 99%，视觉参考 10→50 Hz 异步外推
- [PFM-HR](../wiki/entities/paper-pfm-hr.md) — 无序姿态 Flow Matching 先验 + Pose Geometry Score 调制跟踪奖励，冻结挂载 ADD/BeyondMimic 不改部署栈；高动态技能（Backflip、Double Kong 等）样本效率相对 PDF-HR 提升 14–29%，LaFAN1 通用跟踪位置误差相对 ADD/PDF-HR 均降约 8–10%；代码仓占位待开放
- [ZEST](../wiki/entities/paper-zest.md)（Science Robotics 2026，RAI Institute × Boston Dynamics）— 用 ViCap（视频到动捕）当天出参考、极简观测/奖励配方跨 100 kg Atlas / 35 kg G1 / 12-DoF Spot 复用；全尺寸 Atlas 首次稳定做出膝/肘/躯干贴地多接触技能（爬行、前滚、地板舞）；确认未开源
- [HumanTracker](../wiki/entities/paper-humantracker.md) — 四族光学跟踪基准 + HumanScore，把参考表示/rollout 记账/终止准则钉死统一评测 GMT/TWIST2/SONIC/Humanoid-GPT；族均衡对齐率 90.83%，比最强单条解析诊断高约 6.8 点；评测代码已开源，153h/25K 数据集待发布
- [GigaBrain-WBC-0.5](../wiki/entities/paper-gigabrain-wbc-0-5.md) — 首个 humanoid Behavior World Model：因果 Transformer 联合预测 action/state/next-command GMM，自动 3D terrain 标注 + 在线 Mahalanobis retract；Terrain SR 81.3%、Fall recovery 99.3%；官方代码 [open-gigaai/giga-brain-wbc](https://github.com/open-gigaai/giga-brain-wbc) 已开源（Apache-2.0，含 G1 29-DoF / Maker L01 训练、ONNX 导出与 MuJoCo 评测）
- [HoloMotion-2](../wiki/entities/paper-holomotion-2.md) — 同一执行器兼容稀疏与稠密定时位姿；对比蒸馏与可微世界模型闭环更新，并区分 v2.0 可运行预览和 v2.1 报告。
- [HoloMotion-1.5](../wiki/entities/paper-holomotion-1-5.md) — 地平线 406.1M MoE 人形全身跟踪三阶段配方（共享通才 → 并行残差专家 → 全局路由），从 G1 参考起 83 活跃 GPU 小时训练（`HorizonRobotics/HoloMotion`）。
- [FMP](../wiki/entities/paper-fmp-humanoid.md) — 冻结流匹配运动先验从自身短运动窗构造局部跟踪参考，为 PPO 提供可分组风格奖励；部署仅运行策略。
- [SuperMimic](../wiki/entities/paper-supermimic.md) — 动作跟踪策略与可微世界模型联合训练，短时想象 rollout + 解析梯度降低大规模人形全身控制的训练算力
- [MimicNow](../wiki/entities/paper-mimicnow.md) — 世界模型课程筛查与自碰撞可靠区屏障，验证训练库极端尾部、独立计时与精确数据子集边界。
- [FlashMimic](../wiki/entities/paper-flashmimic.md) — 以无模型离策略经验复用和真实刚体仿真提高运动精度；比较 Uni/Strict、根漂移、计时、PD 对齐与独立 Real 权重。
- [QMimic](../wiki/entities/paper-qmimic.md) — 无模型离策略全库覆盖；区分 critic 梯度与动力学反传、训练自测与独立全轨迹。
- [DynaMimic](../wiki/entities/paper-dynamimic.md) — 以接触力监督和刚体积分替代直接状态转移，对比分离的全局与根相对误差。
- [InstantTrack](../wiki/entities/instanttrack.md) — G1 全身动作跟踪的单卡吞吐优化；用 40 段同集评估区分每秒迭代、连续达标与未见动作泛化。
- [Trust What Repeats](../wiki/entities/paper-trust-what-repeats.md) — 用同起点复抽与仿真差分检查梯度，区分逐轨迹限幅、起点加权和难例重置；比较 BONES-SEED 留出动作的尾部与达到同一回报的墙钟时间。
- [PartyMimic](../wiki/entities/partymimic.md) — Stage 2 全库跟踪：G1/RP1 用在线世界模型和 32 步可微想象，分别看 41 小时未见集、LAFAN 同集速度与训练侧命令滞后；区分项目页配方与部署默认。
- [MorphMimic](../wiki/entities/paper-morphmimic.md) — 在 SuperMimic 路线上加规范化人形接口与形态条件化，G1 / X2 Ultra / T2 共用一个世界模型与一套跟踪策略
- [ScaleBFM](../wiki/entities/paper-scaling-bfm-humanoid.md) — 人形 BFM 规模化配方：全局坐标系整体跟踪 + on-policy rollout 与参考运动多样性协同 + 3M 参数 Humanoid Transformer
- [QTOP：分位数 Critic 改善多动作 PPO 跟踪](../wiki/entities/paper-qtop.md) — Qualcomm AI Research；在 Stage 2 跟踪主线中对比 SONIC/ScaleBFM：用条件回报分布的 CDF 生成分位数优势，减少多动作学习干扰；4–24h 参考数据与约 1300 GPUh 内计算通常是主要瓶颈（G1 真机验证）。
- [InstantTrack 真机篇：物理感知重定向与分钟级跟踪](../wiki/entities/paper-instanttrack-real-robot.md) — 训练前先让参考动作满足摩擦与自碰撞约束，再在同物理约束随机化仿真中训练跟踪器，把「训练快」与「真机可执行」分开验证（`Huy-Quang-Dao/instantTrack` MIT 已开源）
- [CanonMimic：统一跨人形机体的零样本动作跟踪接口](../wiki/entities/paper-canonmimic.md) — 宾大：通过规范化跨形态接口支持未见人形机体的零样本全身动作跟踪（arXiv:2612.17317）

### 学完输出什么
- 一个跑通的人形动作跟踪 demo
- 能说清谱系每一步"多了什么能力、付出了什么代价"

---

## Stage 3 预训练三线：Goal / Intrinsic / FB 表征

**跟踪只是入口：BFM 的核心主张是预训练出可复用的行为先验。**

### 前置知识
- Stage 2 内容

### 核心问题
- 预训练三线的信号与代价：goal-conditioned（跟踪驱动）、intrinsic-reward（技能发现）、forward–backward（无 reward 表征）
- FB 表征为什么能做到"测试时给 reward 即时出策略"（零样本 RL）
- 技能发现（DIAYN 一系）与动捕驱动预训练的互补关系
- 多模式控制接口（掩码 / 潜变量）怎么设计

### 推荐做什么
- 精读 BFM-Zero / MetaMotivo，推导 FB 表征的数学骨架
- 在小环境里复现一个 DIAYN 式技能发现实验，观察技能多样性

### 推荐读什么
- 三线分类页：[FB 表征](../wiki/overview/bfm-category-01-forward-backward-representation.md)、[Goal-conditioned](../wiki/overview/bfm-category-02-goal-conditioned-learning.md)、[Intrinsic-reward](../wiki/overview/bfm-category-03-intrinsic-reward-pretraining.md)
- 代表工作：[BFM4Humanoid](../wiki/entities/paper-behavior-foundation-model-humanoid.md)、[BFM-Zero](../wiki/entities/paper-bfm-zero.md)、[MetaMotivo](../wiki/entities/paper-bfm-02-metamotivo.md)、[DIAYN](../wiki/entities/paper-bfm-30-diayn.md)
- [TeCH](../wiki/entities/paper-tech-humanoid-control.md) — 基于 TLDR 对比时间距离表征的无监督预训练：隐空间密集进度奖励 + off-policy，零样本跟踪/目标到达；G1 上跟踪精度对标 SONIC 且 GPU 时长降近两个数量级

### 学完输出什么
- 能向同事讲清三条预训练线的信号来源、适用场景与代价
- 对多模式控制接口（掩码 / 潜变量）的直觉

---

## Stage 4 适应与整合：微调、层次化与双栈
> **跨栈案例：** [SONIC × GR00T 2 Turbo 从运动跟踪到 WAM](../wiki/queries/sonic-gr00t2-wam-humanoid-dual-brain.md) — 对照通用低层 tracking、共享运动 token、合成/遥操作数据和高层 WAM，明确 System 0 与语义策略的职责分工。


**预训练出的行为先验怎么用：微调、层次化，以及当前人形系统的主流工程形态——高层 VLA + 低层 BFM。**

### 前置知识
- 验证高低层接口时，带 Stage 2 的跟踪器和带时戳的目标序列即可。需要预训练行为先验时补 Stage 3。
- 接入语言策略时，先按 [VLA 纵深](depth-vla.md) Stage 2 核对动作表示和输出频率。

### 核心问题
- 适应两线：微调（LoRA / task token）vs 层次化（高层规划 + BFM 低层执行）
- 为什么端到端"语言 → 全身关节"目前难以直接训练（数据稀缺、控制频率、安全性）
- 层次化接口怎么设计：文本 / 潜向量 / motion token / 参考轨迹，各自的表达力与带宽
- LangWBC、LeVERB、GR00T-WholeBodyControl 各自的分层切法差在哪
- 开环级联的 exposure bias 怎么闭环（ReactiveBFM）

<a id="lab-d26"></a>

### 验证一条会过期的高层目标

沿用 [Stage 2 跟踪器](#tracking-d26)和 [M07 已通过的留出片段](motion-control.md#module-m07)。高层发目标编号、参考坐标系、采样时刻、到期时刻和授权轮次。低层反馈实际执行编号、支撑状态、跟踪误差和拒收原因。先在同一时钟下跑通，再引入通信扰动。

1. 固定跟踪器、初态与参考。逐步增加延迟，分别测试单包丢失、连续丢包、过期包和授权前旧包迟到。目标到期即停止消费，记录末次有效目标和第一次拒收。过期执行次数应为零。
2. 监测支撑、姿态和限位。按事先验证的状态切到保持或稳定技能，失衡时中止任务。只有稳定条件持续满足、状态估计有效且收到重新授权后的新目标才可恢复。未恢复回合单列，不用零秒替代。
3. **T3 交付**　记录每回合跟踪误差、失衡次数、保护响应和恢复时间，附一次从命令中断到恢复或终止的时序。给 [VLA](depth-vla.md#lab-d32)、[移动操作](depth-loco-manipulation.md#lab-d16) 和 [M12](motion-control.md#module-m12) 同一份记录。

研究对照仅在仿真中做。对同一组丢包回放，比较冻结上次参考姿态和切换到稳定姿态的跌倒率。两组均撤销过期目标，使用相同的保护与终止条件。

### 推荐做什么
- 读 GR00T-WholeBodyControl / LeVERB 的接口定义，画出各自的分层数据流图
- 在仿真里把一个语言指令 pipeline 接到动作跟踪低层（哪怕先用有限状态机中转）

### 推荐读什么
- 适应两线分类页：[Adaptation](../wiki/overview/bfm-category-04-adaptation.md) 与 [Hierarchical](../wiki/overview/bfm-category-05-hierarchical-control.md)
- [LangWBC](../wiki/entities/paper-bfm-37-langwbc.md) 与 [LeVERB](../wiki/entities/paper-bfm-36-leverb.md)
- [GR00T-WholeBodyControl](../wiki/entities/gr00t-wholebodycontrol.md) 与 [Humanoid-VLA](../wiki/entities/paper-loco-manip-161-121-humanoid-vla.md)
- [ReactiveBFM](../wiki/entities/paper-reactivebfm.md)
- [让全身执行误差训练人形 VLA](../wiki/entities/paper-diffgroot.md)：用可微的动作条件世界模型替代训练期不可微仿真，将真实执行意图对应的身体误差反传给高层 VLA。
- [SuperGPC](../wiki/entities/supergpc.md) — 同一 G1 先验上的摇杆与躺倒适配器；用此案例区分 tracker、先验和单任务的训练时间。
- [URA / WAV](../wiki/entities/paper-ura-humanoid.md) — 用实机日志校准可微世界模型，经统一关节目标接口更新既有 GEAR-SONIC 与 ScaleBFM 跟踪器，再用留出动作复测。
- [WBC-Agent](../wiki/entities/paper-wbc-agent.md) — 将可配置身体目标掩码作为冻结低层接口，使智能体在程序层改进技能而不是重训 BFM。
- [ShadowMimic](../wiki/entities/paper-shadowmimic.md) — 冻结 44 维本体动力学预测器 $F_0$ 兼顾 50 Hz 在线延迟补偿与无 rollout 盲执行器辨识，离线 1-bit 组别重训在 G1 负载与降增益下保住未加载回归。
- [instantACP](../wiki/entities/instantacp.md) — 地形扫描 → 接触规划 → 条件全身跟踪；用参考与预测接触的独立评估理解分层接口。
- [S-BFM（arXiv:2611.27552）](../wiki/entities/paper-s-bfm.md) — Stage 4 稀疏时空目标接口：指定姿态、世界位置、朝向和到达时间，由低层生成过渡；高层 VLA/WAM 集成尚待验证。
- [ILA：接口级柔顺适配器](../wiki/entities/paper-ila-interface-level-adapter.md) — 在已有冻结 WBT 策略前修正上肢参考运动；与微调/内部特征适配形成接口层对照（MT、MimicLite、Sonic 三种 tracker 验证）。
- [ECHO：上下文行为基础模型（arXiv:2611.25778）](../wiki/entities/paper-echo-bfm.md) — 冻结通用 ECHO-PRE，用状态—动作历史编码物性，再用残差策略适配负载与动力学；无需推理时梯度更新。训练与 G1 CPU ONNX 部署已开放（PRE / CRA-NDR）。
- [ALERT：通用 Motion Tracker 的轻量主动避人适配](../wiki/entities/paper-alert-human-avoidance.md) — Stage 4 轻量适配案例：冻结 SONIC/TWIST2/BFM-Zero 的原生参考编码与动作主干，在动作层用 LiDAR 人体势场和条件 LoRA 学局部避让；并区分习得避障与形式化安全约束。
- [PERA：面向持续全身控制的可插拔动作专家](../wiki/entities/paper-pera-plugin-experts.md) — 冻结预训练 MoE 全身策略，以约 1.03% 参数插件专家学新任务且关闭即可无损恢复旧动作路径。
- [Thor2：对齐运动—力先验的人形全身控制](../wiki/entities/paper-thor2.md) — BAAI：同步人体姿态与双手三维力先验 + 动力学可行缩放 + 有界特征残差训练 G1 带载跟踪；真机从观测历史估计潜变量，不读手部力传感器。
- [Safety-Conditioned Motion Tracking](../wiki/entities/paper-safety-conditioned-motion-tracking.md) — Amazon FAR/Stanford/UCB/NVIDIA：先学无障碍跟踪专家，再零初始化引入 10 球近接观测与概率终止训练 G1 避障（`amazon-far/safe_motion_tracking` 已开源）。
- [FAST](../wiki/entities/cn-os-fast.md)（BeingBeyond，CoRL 2026 / arXiv:2602.11929）— Stage 4 OOD 快速适配案例：12 专家 CoM-Aware MoE 预训练基座 + Parseval 正交与 KL 双约束 3 层残差支路快速适配未见动作并保持原能力。
- [ExtendBFM：面向交互感知的人形全身控制](../wiki/entities/extendbfm.md) — 用附着于身体与物体的点集统一训练目标，以参考位姿与接触标签指挥同一冻结人形全身控制器
- [Motion2Force：运动条件交互力增强](../wiki/entities/paper-motion2force.md) — 为重定向动作匹配与姿态、足底支撑和关节力矩相容的双手力轨迹，增强全身模仿控制器的抗外载荷能力（arXiv:2612.12764）
- [UpMimic：异构人—物交互的统一物理落地](../wiki/entities/paper-upmimic.md) — 面向异构动作与多样物体形状的统一物理落地全身控制
- [BodyHarness：通用人形机器人自主系统编排](../wiki/entities/paper-bodyharness.md) — 上层 VLM 拆任务选技能 + 下层共享骨干专用全身策略，精细抓取时以动力学模型预演修正运动 token（arXiv:2612.16041）

### 学完输出什么
- 分层接口说明、逐拍执行与拒收记录，以及[高低层故障测试](#lab-d26)的闭环结果。
- 对"什么该端到端、什么该分层"有基于数据 / 频率 / 安全的判断

---

## Stage 5 进阶方向

### 前置知识
- Stage 4 内容

**方向 A：感知增强**
- 让 BFM 带上环境感知，从"闭眼跟踪"走向"看着环境协调全身"
- 关键词：[Perceptive BFM](../wiki/entities/paper-perceptive-bfm.md)、[感知越障纵深路线](depth-perceptive-locomotion.md)
- [P-BFM](../wiki/entities/paper-p-bfm.md)：用 FB latent 表达地形无关意图、用深度感知策略适配执行，并以 ERI 补充全局朝向/速度指令

**方向 B：RL 微调与自改进**
- 用 RL / 真机数据闭环继续改进预训练行为先验
- 关键词：[ENPIRE](../wiki/methods/enpire.md)、[安全真机 RL 微调](../wiki/concepts/safe-real-world-rl-fine-tuning.md)

**方向 C：移动操作扩展**
- 把行为先验从"跟踪动作"扩展到"边走边操作"
- 关键词：[Loco-Manipulation](../wiki/tasks/loco-manipulation.md)、[Loco-Manipulation 纵深路线](depth-loco-manipulation.md)

**方向 D：评测、选型与工业级案例**
- 建立自己的评测基线，跟踪工业界的整机方案
- 关键词：[Query：人形动作跟踪方法选型](../wiki/queries/humanoid-motion-tracking-method-selection.md)、[AgiBot BFM-2](../wiki/entities/agibot-bfm-2.md)
- [RoboParty / sim2real Motion Tracking Leaderboard](../wiki/entities/egalahad-sim2real.md) — Stage 5 跨代码库跟踪对照：冻结 MotionDecode + G1 MuJoCo + 50 Hz ONNX 统一评测；同时读 Body Pos、Progress、未来参考窗口，勿当真机综合排名。

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | BFM 定义与分类学 | [Behavior Foundation Model](../wiki/concepts/behavior-foundation-model.md) |
| Stage 1 | 训练与数据基座 | [Motion Retargeting Pipeline](../wiki/concepts/motion-retargeting-pipeline.md) |
| Stage 2 | 动作跟踪谱系 | [BFM 41 篇技术地图](../wiki/overview/bfm-41-papers-technology-map.md) |
| Stage 3 | 预训练三线 | [FB 表征](../wiki/overview/bfm-category-01-forward-backward-representation.md) |
| Stage 4 | 适应与双栈整合 | [GR00T-WholeBodyControl](../wiki/entities/gr00t-wholebodycontrol.md) |
| Stage 5 | 进阶方向 | [Perceptive BFM](../wiki/entities/paper-perceptive-bfm.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [动作重定向](depth-motion-retargeting.md) — 参考运动进跟踪器的前置
  - [动作生成](depth-motion-generation.md) — 参考运动的合成来源
  - [RL 运动控制](depth-rl-locomotion.md) — 跟踪/技能常作 locomotion 先验
  - [人形拳击](depth-humanoid-boxing.md) — 潜空间技能与对抗的产品向展开
  - [模型架构](depth-model-architecture.md) — 横切视角：基座骨干、技能潜空间与动作头的结构选型
  - [跨本体迁移](depth-cross-embodiment.md) — 异构人形共用行为基座与形态接口适配
  - [扩散与流匹配策略](depth-robotics-diffusion-dit-flow.md) — 扩散与流匹配动作头在全身策略与人形机载控制中的演进

## 参考来源

- [Behavior Foundation Model](../wiki/concepts/behavior-foundation-model.md) 与 [BFM 41 篇技术地图](../wiki/overview/bfm-41-papers-technology-map.md)
- "DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills" (Peng et al., 2018) — 动作跟踪谱系起点
- "A Survey of Behavior Foundation Model" (Yuan et al., 2025, arXiv:2506.20487) — BFM taxonomy 主参考
- "HOVER: Versatile Neural Whole-Body Controller for Humanoid Robots" (He et al., 2024) — 多模式统一控制代表

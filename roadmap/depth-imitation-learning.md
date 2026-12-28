# 模仿学习与技能迁移（Imitation Learning & Skill Transfer）

**首屏导读**：

- **为谁**：想从人类演示数据让机器人学会技能的人。
- **路径**　Stage 0–1 练时序和行为克隆。视觉操作接 Stage 3。人体动作接 Stage 2 的重定向与单段跟踪，想组合多种技能再选 Stage 4。两条分支都能进入 Stage 5–6。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支。

## 按目标选读

<a id="study-guide"></a>

- **起步**　会用 Python 按时间配对观测和动作后，读[行为克隆](../wiki/methods/behavior-cloning.md)。先沿原轨迹预测动作，再让策略自己走，定位误差从哪一步开始累积。
- **任务选读**　人体示范先做[单段跟踪](#lab-d14)，失衡中止也计入总回合数。有机器人相机和动作日志时，从 Stage 1 直接做[视觉操作](#vision-d14)。两支均可在 T3 仿真验收。
- **研究复现**　从单步预测走到[动作分块](../wiki/entities/paper-why-action-chunking-improves-bc.md)，固定示范、模型规模与重规划频率，只改变预测长度，留出布局上的成功率和响应延迟怎样变化？
- **带回主线**　给 [M06](motion-control.md#module-m06) 交按源轨迹分组的清单、动作误差和首次闭环失败的回放。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>时序建模基础<br/><em>LSTM / Transformer</em>"]
  S1["<b>Stage 1</b><br/>BC / DAgger<br/><em>核心概念</em>"]
  S2["<b>Stage 2</b><br/>动作重定向<br/><em>MoCap → 机器人</em>"]
  Track["单段闭环跟踪<br/>参考 → 动作误差"]
  S3["<b>Stage 3</b><br/>Diffusion Policy<br/><em>生成式动作</em>"]
  S4["<b>Stage 4</b><br/>Skill Embedding<br/><em>ASE / 对抗式</em>"]
  S5["<b>Stage 5</b><br/>Sim2Real<br/><em>真机迁移</em>"]
  S6["<b>Stage 6</b><br/>进阶方向<br/><em>Video / 多模态 / 长时程</em>"]

  S0 --> S1
  S1 --> S2 --> Track
  Track -. "组合多技能" .-> S4
  Track --> S5
  S1 --> S3
  S3 --> S5
  S4 --> S5 --> S6

  classDef stage fill:#142a3a,stroke:#9b59b6,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5,S6 stage
```

## 这条路径怎么用

- 目标读者是有深度学习基础、想理解如何让机器人从人类演示中学习技能的人
- 重点不是理论证明，而是：从数据到策略的完整 pipeline
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么
- **按任务分支**　从 [M06](motion-control.md#module-m06) 的分组示范进入。视觉操作用目标机器人示范，走 Stage 0 → 1 → 3。人体参考走 Stage 0 → 1 → 2，完成单段跟踪后可直接去 Stage 5。要训练跟踪器时补 [RL 基础](depth-rl-locomotion.md)，要组合技能时选 Stage 4。两路共用[源轨迹分组清单](depth-embodied-data.md#lab-d34)。

**和主路线的关系：**
- 模仿学习（IL）和强化学习（RL）在很多实际项目里是组合使用，不是非此即彼
- 本路径和 [RL 纵深](depth-rl-locomotion.md) 在 Stage 3 之后有很多交叉
- 如果你不知道该走哪条，先走 IL 路径，因为它更容易出可感知的结果

---

## Stage 0 深度学习与时序建模基础

**如果已经有 PyTorch 熟练度和序列模型基础，可以跳过。**

### 前置知识
- Python 熟练
- 理解 MLP、loss、梯度反向传播
- 知道什么叫监督学习

### 核心问题
- 序列数据（关节角、MoCap、动作）怎么用神经网络建模
- RNN / LSTM / Transformer 在时序建模上的核心区别是什么
- diffusion model 在生成式建模里是什么角色

### 推荐做什么
- 用 PyTorch 跑一个 LSTM 预测简单时序数据的 Demo
- 对比 MLP 和 LSTM 在时序任务上的表现差异

### 推荐读什么
- "Illustrated Guide to LSTM" (Google Blog)
- [Transformer](../wiki/concepts/transformer.md) 与 [Diffusion Model](../wiki/concepts/diffusion-model.md)
- 跑通一个 Motion Transformer 官方 Demo（如果能访问）

### 学完输出什么
- 能解释为什么时序数据需要特殊建模方法
- 能用 LSTM 对简单序列做预测

---

<a id="imitation-learning-foundations"></a>

## Stage 1 模仿学习核心概念

<a id="slip-demo"></a>

**接触示范怎么切窗。** 用 [N5 滑移实验](depth-contact-manipulation.md#lab-n5)和[遥操作干预标注](depth-teleoperation.md#finger-slip)检查时间窗。学习人工指令时，屏蔽缺少操作员真值的通道和跨越接管边界的动作块。学习自动止滑时，可单独用控制器输出作标签，只用当拍已收到的视觉和触觉作输入。报告两类目标各自保留的样本数。实验日志没有人工指令，人工标签计数应为零。每拍先读传感器再执行，`slip_mm` 是拍末仿真真值，只用于验收。

### 前置知识
- Stage 0 内容
- 理解什么是监督学习

### 核心问题
- Behavior Cloning 的核心思想是什么
- 为什么 BC 会有 compounding error（复合累积误差）
- DAgger 为什么能缓解 compounding error
- 模仿学习和强化学习的根本区别是什么
- 逆强化学习（IRL）和 BC 差在哪：学奖励还是学动作

### 推荐做什么
- 用 BC 训练一个简单机械臂跟随演示轨迹
- 有 SO-101 时，先做[主从臂示范录制与评测练习](motion-control.md#beginner-project-supplement)，用固定抓放任务检验 ACT 基线的闭环表现。
- 对比 BC 和 DAgger 在长时程任务上的效果差异

### 推荐读什么
- [ManiCycle：从既有策略的失败证据补采教师示范](../wiki/entities/paper-manicycle.md) — 对照定向 DAgger 式微调、动作头编辑和同起点闭环验收。
- [从最小闭环入门机器人](../wiki/entities/article-zane-hub-robotics-entry-closed-loop.md) — 初学者用同一个任务串起仿真、遥操、示范和真机评测。

- [CodeScaff](../wiki/entities/paper-codescaff.md) — 用成功程序初始化教师探索，再用 DAgger 补学生访问状态中的纠错。

- [Robot Policies：从模仿学习到 Token VLA](../wiki/overview/robot-policies-il-to-token-vla.md) — 用 BC、GMM、ACT、DAgger 连接示范数据、动作多模态与执行反馈（课件全文待核读）。
- "A Reduction of Imitation Learning and Stochastic Gradient Descent to Online Learning" (Ross & Bagnell, 2010)
- [Imitation Learning](../wiki/methods/imitation-learning.md)
- [Behavior Cloning](../wiki/methods/behavior-cloning.md) 与 [DAgger](../wiki/methods/dagger.md)
- [JOP-VLN](../wiki/entities/paper-joint-on-off-vln.md) — 从导航偏航后的专家重标，区分采集时的接管动作和训练时使用的动作标签。
- [闭环协变量偏移](../wiki/concepts/closed-loop-covariate-shift.md) — 同环境下对照专家轨迹离线误差与策略闭环失败，判断要补哪类恢复数据。
- [Inverse Reinforcement Learning](../wiki/methods/inverse-reinforcement-learning.md) — 演示 → 奖励 → 策略；GAIL 只匹配占用
- [RL vs IL 对比](../wiki/comparisons/rl-vs-il.md)
- [成功的错觉：为什么有效示范会破坏视觉运动策略](../wiki/entities/paper-illusion-of-success.md) — 拆解终局成功示范中的连续停顿与大幅视角切换如何破坏闭环视觉运动策略

### 学完输出什么
- 能解释 compounding error 是什么、为什么出现
- 能在简单任务里用 BC 训练一个可用的策略

---

## Stage 2 Motion Retargeting（动作迁移）

**这是人形机器人技能学习的核心技术：从人类动作到机器人动作。**

### 前置知识
- Stage 1 内容
- 理解 kinematics 和 inverse kinematics 基础

### 核心问题
- 为什么不能直接把人类关节角度映射到机器人（骨骼结构不同）
- 怎么用 IK 或 learning-based 方法做 retargeting
- 人体动作数据的不同来源（MoCap、VRI、视频）各有什么优缺
- retargeting 后的数据还需要哪些后处理（时间对齐、重采样、姿态约束）

### 推荐做什么
- 用一套 MoCap 数据，通过 IK 或 retargeting 方法迁移到人形机器人模型上
- 观察迁移后动作的可行性（关节限位、自碰撞、地面穿透）

### 推荐读什么
- [Motion Retargeting](../wiki/concepts/motion-retargeting.md) 与 [Motion Retargeting Pipeline](../wiki/concepts/motion-retargeting-pipeline.md)
- [GMR vs NMR vs ReACTOR 重定向方案对比](../wiki/comparisons/gmr-vs-nmr-vs-reactor.md)
- [人形参考动作数据集对比](../wiki/comparisons/humanoid-reference-motion-datasets.md)
- [DexLink](../wiki/entities/paper-dexlink-chained-hand-object-poses.md) — 从稀疏手物模板重定向并串接参考，残差学习负责闭环修正。
- "ASE: Adversarial Skill Embeddings" (Peng et al., 2022) — 有 retargeting pipeline 描述

<a id="lab-d14"></a>

### 一段步行先做成闭环

从[动作重定向](depth-motion-retargeting.md#lab-d18)取一段带时戳、根姿态、关节映射和足接触标签的参考。按[全身跟踪管线](../wiki/concepts/whole-body-tracking-pipeline.md)对齐起始朝向、基座和采样率。检查第一帧是否可达，再在仿真里逐步送入跟踪器。只回放运动学姿态无法检查失衡。

- **T3 起步**　可先固定已有跟踪器。将实际执行轨迹和参考对齐，逐帧算关节角误差、足端距离与支撑期脚滑。标出首次越界或失衡及其前一拍观测。给相同起点加观测噪声再跑，逐组报告完成数、总数和提前终止原因。
- **训练与对照**　要自己训练，按 [M07](motion-control.md#module-m07) 先在单片段学跟踪，再用未参加训练的片段测泛化。研究时固定训练步数、初态和留出动作，比较过滤脚滑片段和保留全部示范对跟踪误差与跌倒率的影响。
- **视觉操作分支**　已有机器人图像和动作对时数据时，从 Stage 1 直接到 Stage 3。取行为克隆作对照，按 [M10](motion-control.md#module-m10) 验证动作分块与闭环执行。

### 学完输出什么
- 一段重定向后的参考、同一片段的物理跟踪回放和误差表。注明使用现成权重还是独立训练。
- 对骨骼结构差异导致的问题有第一手直觉

---

## Stage 3 Diffusion Policy 与生成式动作

**Diffusion Policy 是用扩散模型拟合示范动作分布的一种行为克隆策略；动作重定向不是其通用前置。**

### 前置知识
- Stage 1 内容；若示范来自人体而非目标机器人，再补 Stage 2
- 理解 diffusion model 的基本原理（不需要能写，但需要懂去噪过程）

### 核心问题
- Diffusion Policy 与单峰 MSE 回归式 BC 的动作分布假设有什么区别
- 为什么 diffusion model 在高维动作空间表现更好
- 怎么把视觉输入结合进 diffusion policy
- diffusion 采样时间过长怎么解决

<a id="vision-d14"></a>

### 推荐做什么
- 用一个开源 Diffusion Policy 实现（如 RoboDiff、Diffusion Policy 官方）跑一个简单任务
- 对比 diffusion policy 和 LSTM BC 在同样任务上的效果

### 推荐读什么
- [GFC：按轨迹几何结构构造生成策略的扰动](../wiki/entities/paper-gfc.md) — 显式比较动作块耦合，并区分前向噪声与学习的终点源。
- [SFEdit](../wiki/entities/paper-sfedit-flow-policy-optimization.md) — 对照流策略生成与强化学习动作编辑，在冻结策略外适配。
- [QAM（ICLR 2026）](../wiki/entities/paper-qam.md) — 用精简伴随回归把 critic 动作梯度传回多步流策略，支持动作块离线与离线到在线 RL 后训练（上游基础见 [Adjoint Matching](../wiki/entities/paper-adjoint-matching.md)）。
- "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion" (Chi et al., 2023)
- [Diffusion Policy](../wiki/methods/diffusion-policy.md)
- [Xbotics Handbook 第10讲](../wiki/entities/xbotics-handbook-lecture-10.md) — ACT 源码、LIBERO 与 SO-101 混合数据实战；对照 CVAE、扩散和连续流，分开理解预测时域与执行时域。
- [Action Chunking](../wiki/methods/action-chunking.md) 与 [BC with Transformer](../wiki/methods/bc-with-transformer.md) — ACT 一系的核心机制
- [Why Action Chunking Improves BC](../wiki/entities/paper-why-action-chunking-improves-bc.md)（CoRL 2026）— 消融拆穿"时序一致性/更短 horizon"两个常见假说，chunk 收益主因是延迟观测条件化 + 隐式集成；同一策略用 Randomized Delay Ensemble 部署即可匹配标准 chunk 执行，真机三任务验证
- [Seeker](../wiki/entities/paper-seeker.md) — 冻结 DINOv3 + 动作监督 ROI，不靠 gaze/affordance/阶段提示逼近特权 Oracle（62.6 vs 64.2），同一 ROI 可跨 RGB/点云模态复用；MimicGen 62.6%，xArm 真机域内 76.7%/OOD 60.0%；MIT 已开源
- [Revisiting Open-Loop Execution](../wiki/entities/paper-revisiting-open-loop-action-chunking.md)（MIT/Berkeley）— 与上一条对照：长 open-loop execution horizon 的主因是短上下文模仿非马尔可夫专家，足够上下文后闭环 reactive 反而最优；提出 double encoder 稳定长上下文 Diffusion Policy
- [Live Imitation：在人工接管中实时学习双臂操作](../wiki/entities/paper-live-imitation.md) — 将人工接管、扩散策略训练与真机推理并行运行，任务尚未结束即热更新策略权重

### 学完输出什么
- 一个用 Diffusion Policy 训练的动作策略
- 能解释 diffusion process 在机器人动作生成里的优势

---

## Stage 4 技能嵌入与对抗式学习

**单个技能会了，怎么让机器人同时掌握多个技能、并在新场景里组合？**

### 前置知识
- Stage 1 内容与 [RL 基础](depth-rl-locomotion.md)。人体动捕分支先交 [Stage 2 单段跟踪](#lab-d14)，Stage 3 的扩散策略按需选读。

### 核心问题
- 什么是 skill embedding，为什么需要把技能压缩到隐空间
- 对抗式模仿学习（ASE / AMP）和普通 BC 的区别是什么；GAIL 来自 [IRL](../wiki/methods/inverse-reinforcement-learning.md) 的占用匹配，不一定恢复任务奖励
- 怎么在一个隐空间里做技能插值和组合
- 技能潜变量能压缩哪些行为结构，为什么仍需检验分布偏移与闭环误差

### 推荐做什么
- 读懂 ASE 的方法 pipeline
- 在能找到的开源代码上跑一个 two-skill interpolation 实验

### 推荐读什么
- [PDM](../wiki/entities/paper-pdm-legged-robots.md) — 对照并行策略辅助的对抗分布匹配与单一判别器式运动先验。
- [ASE](../wiki/methods/ase.md) 与 [AMP Reward](../wiki/methods/amp-reward.md)
- [Inverse Reinforcement Learning](../wiki/methods/inverse-reinforcement-learning.md) — MaxEnt / GAIL / AIRL，对抗模仿的理论前身
- [Learning from Play (LMP)](../wiki/methods/learning-from-play-lmp.md)
- [人形 AMP / Motion Prior 综述地图](../wiki/overview/humanoid-amp-motion-prior-survey.md) — AMP 家族全景
- [按状态变化划分离线强化学习技能](../wiki/entities/paper-effect-driven-skill-abstractions.md)：动作片段按可区分的状态效果量化为离散技能，再由底层控制器执行。
- [CMP](../wiki/entities/paper-cmp.md) — 用高优势 rollout + demo 锚定的相关度，把 AMP/SMP 的任务无关先验软重权成上下文条件适配器；五任务回报与样本效率双升，参考失衡场景下 AMP 掉点 11.5% 而 CMP 仅 2.8%；截至 2026-08-18 无官方代码
- "Learning Latent Plans from Play" (Lynch et al., 2020)
- [GAS：从运动学演示合成机器人关节命令](../wiki/entities/paper-gas-generative-action-synthesis.md) — 从遥操作学习关节命令与实测位置之差，离线补标手套运动学示范以训练灵巧策略

### 学完输出什么
- 能解释 skill embedding 的意义
- 对对抗式学习方法在机器人技能学习里的作用有直观理解

---

## Stage 5 仿真到真实迁移

**模仿学习训练的策略，迁移到真实机器人上会遇到哪些问题？**

先确认数据域：仿真训练的策略需要验证 Sim2Real；直接用目标真机示范训练的策略，重点是部署接口与留出场景泛化，不必先经历一次仿真迁移。

### 前置知识
- 从 Stage 3 的操作策略、Stage 2 已通过单段验收的跟踪器或 Stage 4 的多技能策略中任选一种。
- 理解 sim2real gap 的基本概念

### 核心问题
- IL 训练数据和真实机器人动作空间的差异怎么处理
- 观测空间不匹配（相机角度、传感器噪声）怎么处理
- 在线微调（online fine-tuning）对 IL 策略有没有用
- 怎么判断一个 IL 策略是"真的学会了"还是"在记忆演示"

### 推荐做什么
- 在仿真中分别注入动作与观测噪声，比较同一起点的完成率。使用人体参考时部署对象是已验证的跟踪策略，保留参考轨迹用于计算误差。
- 仿真训练分支设计一个简单的 domain randomization 实验；真机示范分支则核对观测/动作接口、时延，并在留出物体或摆位上评测

### 推荐读什么
- [Sim2Real](../wiki/concepts/sim2real.md)
- [Domain Randomization](../wiki/concepts/domain-randomization.md)
- [SPD](../wiki/entities/paper-spd.md)（CoRL 2026，斯坦福/MIT/Scale AI）— 仿真 VR 遥操作采 75 h on-embodiment 演示预训练扩散 Transformer，56-DoF 双臂灵巧手每任务仅 1–2 h 真机微调，五项任务均胜过从零 BC
- [Dex-DAgger：主动柔顺手套纠正灵巧手策略](../wiki/entities/paper-dex-dagger.md) — 在策略运行时经主动手套修正个别手指并借接触反馈贴回原策略
- [CoEvoDAgger：自改进智能体 DAgger 框架](../wiki/entities/paper-coevodagger.md) — 用可还原探索树试验多组局部修复，将失败回合闭环转化为迭代纠错示范

### 学完输出什么
- 一份注明数据域的部署记录：仿真训练分支记录迁移差距，真机示范分支记录接口对齐与留出场景泛化
- 能为仿真训练分支设计针对性的 DR 实验，并区分它与真机部署评测

---

## Stage 6 进阶方向

### 前置知识
- Stage 5 内容

**方向 A：Video-based IL**
- 用 RGB 视频而非 MoCap 做动作迁移
- 关键词：Pose estimation、Video imitation、[Mimic-Video](../wiki/methods/mimic-video.md)、[WiLoR](../wiki/methods/wilor.md)

- [RoboTryOn：人类第一视角视频 → 目标机器人合成视频与 IDM 动作标签](../wiki/entities/paper-robotryon.md) — 将关键帧换形、骨架流视频合成和逆动力学动作标注串成可训练示范；适合比较纯重定向与视觉/动作双域对齐，注意仍需要每个本体的机器人训练数据。

**方向 B：Multi-modal IL**
- 结合视觉、触觉、力传感器做多模态技能学习
- 关键词：multimodal、haptic、[视触融合](../wiki/concepts/visuo-tactile-fusion.md)

**方向 C：Long-horizon 任务 / VLA**
- 把多个技能串成一个长序列；用语言指令驱动技能组合
- 关键词：task planning、skill chaining、[VLA](../wiki/methods/vla.md)、[π0](../wiki/methods/pi0-policy.md)、[χ₀/kai0](../wiki/entities/paper-kai0.md)（Model Arithmetic + Stage Advantage + Train-Deploy Alignment，π₀.₅ 微调双臂协同叠衣/挂衣相对 π₀.₅ 成功率约 +250%，24 h 连续自主运行，已开源）

**方向 D：Humanoid 全身动作跟踪**
- [NablaPO](../wiki/entities/paper-nablapo.md) 从同一重定向动作库构造跟踪奖励，用可微仿真更新策略；对照世界模型和 PPO 的训练条件。
- 走路、跑步、跳跃、平衡等全身技能跟踪
- 关键词：[Whole-Body Tracking Pipeline](../wiki/concepts/whole-body-tracking-pipeline.md)、[BeyondMimic](../wiki/methods/beyondmimic.md)、[Sonic](../wiki/entities/nvidia-sonic.md)
- 进阶策略编辑：[RedirectMimic：全身模仿策略的局部动作替换](../wiki/entities/paper-redirectmimic.md) — 在原始参考仍作为输入的情况下，通过编辑目标奖励与窗口重采样让 G1 策略替换指定上肢片段；仅仿真验证。
- 选型参考：[Query：人形动作跟踪方法选型](../wiki/queries/humanoid-motion-tracking-method-selection.md)

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 时序建模基础 | [Transformer](../wiki/concepts/transformer.md) |
| Stage 1 | BC / DAgger | [Behavior Cloning](../wiki/methods/behavior-cloning.md) |
| Stage 2 | Motion Retargeting | [Motion Retargeting Pipeline](../wiki/concepts/motion-retargeting-pipeline.md) |
| Stage 3 | Diffusion Policy | [Diffusion Policy](../wiki/methods/diffusion-policy.md) |
| Stage 4 | Skill Embedding | [ASE](../wiki/methods/ase.md) |
| Stage 5 | Sim2Real | [Sim2Real](../wiki/concepts/sim2real.md) |
| Stage 6 | 进阶方向 | [Mimic-Video](../wiki/methods/mimic-video.md) · [BeyondMimic](../wiki/methods/beyondmimic.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [遥操作](depth-teleoperation.md) — 示范数据的主要采集入口
  - [VLA](depth-vla.md) — 在 IL 骨干上接视觉–语言条件
  - [动作重定向](depth-motion-retargeting.md) — 人演示变成机器人参考
  - [具身数据](depth-embodied-data.md) — 示范清洗、聚合与配比
  - [接触操作](depth-contact-manipulation.md) — IL 在精细接触任务上的主战场
  - [模型架构](depth-model-architecture.md) — 横切视角：动作头从单步回归到 chunk 与扩散的选型
  - [扩散与流匹配策略](depth-robotics-diffusion-dit-flow.md) — Action Chunking + DiT / Flow Matching 动作头深入
  - [双/多机器人协作](depth-multi-robot-collaboration.md) — 双臂与多机协调模仿及交接

## 参考来源

- [Imitation Learning](../wiki/methods/imitation-learning.md)
- [Behavior Cloning](../wiki/methods/behavior-cloning.md)
- [DAgger](../wiki/methods/dagger.md)
- [Motion Retargeting](../wiki/concepts/motion-retargeting.md)
- "Diffusion Policy" (Chi et al., 2023)
- "ASE: Adversarial Skill Embeddings" (Peng et al., 2022)

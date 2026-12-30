---
type: method
tags: [il, behavior-cloning, diffusion-policy, sim2real]
status: complete
updated: 2026-12-29
related:
  - ../entities/paper-agentic-teacher-2611-17394.md
  - ../entities/paper-location-words-vla.md
  - ../concepts/embodied-data-collection-four-layers-taxonomy.md
  - ../concepts/robot-data-supervision-signal-types.md
  - ../overview/embodied-data-collection-to-flywheel-album.md
  - ../concepts/robot-in-context-learning.md
  - ../concepts/behavioral-cloning-mysteries.md
  - ../entities/skild-s1.md
  - ../entities/paper-self-supervised-control.md
  - ../overview/vla-predict-grasp-9-papers-technology-map.md
  - ../entities/embodied-interview-qa.md
  - ../comparisons/robot-learning-five-paradigms-taxonomy.md
  - ../comparisons/robot-control-eight-paradigms-taxonomy.md
  - ../overview/robot-control-paradigm-rl-intelligent-control.md
  - ../concepts/humanoid-policy-network-architecture.md
  - ./bc-z.md
  - ./learning-from-play-lmp.md
  - ./dial-instruction-augmentation.md
  - ./reinforcement-learning.md
  - ./inverse-reinforcement-learning.md
  - ../concepts/sim2real.md
  - ./humanoid-transformer-touch-dreaming.md
  - ../entities/mimickit.md
  - ../entities/humannet.md
  - ../entities/paper-interprior.md
  - ../entities/paper-egophi.md
  - ../entities/paper-imitation-learning-contact-rich-tasks-survey.md
  - ../entities/paper-veragmil.md
  - ../entities/paper-imitator-game.md
  - ../entities/paper-host-one-shot-human-video.md
  - ../entities/generalist-gen15-one-shot.md
  - ../entities/paper-zero-wam.md
  - ../entities/paper-tsil-temporal-self-imitation-learning.md
  - ./mimic-video.md
  - ./egoscale.md
  - ../entities/paper-egoverse.md
  - ../entities/paper-last-hd-latent-physical-reasoning.md
  - ./amp-reward.md
  - ./smp.md
  - ./disney-olaf-character-robot.md
  - ../entities/paper-topreward.md
  - ../entities/paper-taco-tactile-sensor-benchmark.md
  - ../entities/xyz-deux.md
  - ../entities/twindex.md
  - ../entities/paper-chronos.md
  - ../overview/sergey-levine-diffusion-expressive-policies.md
  - ../entities/paper-seeker.md
  - ../entities/paper-speedtuning.md
  - ../entities/letools.md
  - ../entities/let-base-dataset.md
  - ../entities/paper-sai-sequential-asymmetric-imitation.md
  - ../entities/paper-trace-causal-memory.md
  - ../entities/paper-zeno-1-collaborative-intelligence.md
original:
  - ../../sources/papers/dagger_reading_arxiv_1011_0686.md
  - ../../sources/papers/gail_reading_arxiv_1606_03476.md
sources:
  - ../../sources/papers/osa_algorithmic_perspective_imitation_learning_arxiv_1811_06711.md
  - ../../sources/personal/rl_runner_types.md
  - ../../sources/blogs/wechat_shenlan_robot_learning_five_paradigms.md
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
  - ../../sources/papers/imitation_learning.md
  - ../../sources/papers/inverse_reinforcement_learning_primary_refs.md
  - ../../sources/papers/humanoid_touch_dream.md
  - ../../sources/papers/topreward_arxiv_2602_19313.md
  - ../../sources/papers/humannet.md
  - ../../sources/papers/interprior_arxiv_2602_06035.md
  - ../../sources/papers/mimic_video_arxiv_2512_15692.md
  - ../../sources/papers/egoscale_arxiv_2602_16710.md
  - ../../sources/sites/nvidia-research-egoscale.md
  - ../../sources/papers/egoverse_arxiv_2604_07607.md
  - ../../sources/papers/last_hd_arxiv_2606_23685.md
  - ../../sources/repos/robot_lab.md
  - ../../sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md
  - ../../sources/papers/contact_rich_imitation_learning_survey_doi_10_1177_02783649261417694.md
  - ../../sources/sites/xyzcorp-deux.md
  - ../../sources/courses/sergey_levine_diffusion_rl_robotics_simons_youtube.md
  - ../../sources/papers/speedtuning_arxiv_2608_09138.md
  - ../../sources/blogs/seohong_behavioral_cloning_mystery.md
  - ../../sources/blogs/skild_s1_in_context_learning.md
  - ../../sources/papers/imitator_game_arxiv_2608_22301.md
summary: "Imitation Learning 通过专家演示学习策略，以 DAgger 和行为克隆 (Behavior Cloning, BC) 为核心支柱，是奖励难定义任务中最直接的数据驱动路线。"
---

# Imitation Learning (IL, 模仿学习)

**模仿学习 (Imitation Learning)**：通过专家演示数据（**行为克隆**、**DAgger** 等），让机器人学会从状态到动作的映射，核心是“抄”。

## 一句话定义

让机器人看人类/专家怎么做，它就模仿着做。常用的核心算法包括 **DAgger (Dataset Aggregation)**、**行为克隆 (Behavior Cloning, BC)** 等。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IL | Imitation Learning | 从专家演示学习策略，奖励难定义时的主路线 |
| BC | Behavior Cloning | 将状态映射到动作的监督模仿，易分布偏移 |
| DAgger | Dataset Aggregation | 迭代收集策略诱导状态下的专家标注以纠偏 |
| MoCap | Motion Capture | 动捕等高质量演示数据来源 |
| AMP | Adversarial Motion Prior | 可与 IL 组合，用对抗判别约束运动分布 |
| Sim2Real | Simulation to Real | IL 策略经 DR/特权蒸馏等迁移到真机 |

## 为什么重要

- 纯 RL sample efficiency 低，训练慢。
- 很多任务难以定义 reward。
- 专家演示（行为克隆）提供了高质量数据，可以快速初始化策略。

## 从演示到部署的流程总览

```mermaid
flowchart TD
  E[专家演示<br/>MoCap / 遥控 / 仿真合成数据]
  R[重定向与数据清洗<br/>Retarget / 对齐 / 标注]
  A[模仿学习算法<br/>BC / DAgger / 扩散等]
  Sim[仿真评估与失败驱动采样]
  S2[Sim2Real<br/>DR / 特权蒸馏 / 延迟对齐等]
  Dep[真机部署与迭代]

  E --> R --> A --> Sim --> S2 --> Dep
```

## 主要分类

### 1. 行为克隆 (Behavior Cloning, BC)

最简单的模仿学习 (IL)：把专家数据当监督学习做。参见 [Behavior Cloning with Transformer](./bc-with-transformer.md)。

### 2. DAgger (Dataset Aggregation)

迭代式数据聚合：先用当前策略跑出轨迹，再让专家对**策略自己访问到的状态**补标注，把新数据并入训练集重训。换的不是模型而是数据收集闭环，因此能有效缓解行为克隆的分布偏移问题。详见 [DAgger](./dagger.md)。

### 3. DMP (Dynamic Movement Primitives)

轨迹级模仿学习的经典工具，见 [Dynamic Movement Primitives (DMP)](./dmp.md)。它通过二阶微分方程描述运动，具有良好的自适应性。

### 4. GAIL（Generative Adversarial Imitation Learning）

用 GAN 思想：

- 判别器：区分专家数据 vs 策略数据
- 生成器（策略）：试图骗过判别器

让策略在 reward signal 上接近专家，不需要显式 reward。

这是 [逆强化学习](./inverse-reinforcement-learning.md) 的对抗实例化：**占用匹配**，不是可迁移奖励学习。最优时判别器约输出 0.5，不能当新动力学上的 $r$。若目标是先学奖励再优化，看 MaxEnt / AIRL；若只要运动风格项，看 [AMP](./amp-reward.md)。

### 5. 基于重建的方法

先从演示中提取隐表示或技能 latent，再用于控制。

代表：[ASE](./ase.md)、[CALM](../entities/paper-bfm-19-calm.md)、Motion Encoder

## 和强化学习的关系

| | 模仿学习 | 强化学习 |
|--|---------|---------|
| 数据来源 | 专家演示 | 环境交互 |
| 样本效率 | 高 | 低 |
| 可超越专家 | 难 | 可以 |
| Reward 设计 | 不需要 | 需要 |
| 适用范围 | 有专家数据的任务 | 任意可定义 reward |

常见组合策略：
- **IL 初始化 + RL 微调**：先用 IL 训一个不错的初始策略，再用 RL 探索超越专家
- **IL + RL 混合**：如 GAIL 本身就是 IL 和 RL 的混合；完整「演示 → 奖励 → 策略」见 [IRL](./inverse-reinforcement-learning.md)
- **自模仿（SIL）**：用智能体自身轨迹作监督；[TSIL](../entities/paper-tsil-temporal-self-imitation-learning.md) 进一步按**时间效率**而非纯回报筛选快速成功轨迹，用于长时域操作 PPO

## 在人形机器人中的应用

典型 pipeline：

```
专家演示（MoCap/遥控/CLAW合成）→ 动作重定向（Retarget）→ 模仿学习训练（robot_lab/legged_gym）→ Sim2Real部署
```

网络结构（层数、宽度、是否判别器 / Transformer / chunk）在论文 Method 中通常有明确表格；可按 [人形与腿式策略的网络架构](../concepts/humanoid-policy-network-architecture.md) 对照阅读。

代表工作按侧重分三类：**物理动作模仿** / **人类数据侧** / **策略与训练系统**。

### 物理动作模仿与技能跟踪

- [deepmimic](deepmimic.md)：基于轨迹跟踪的显式模仿
- [BeyondMimic](./beyondmimic.md)：强调精确物理建模与失败驱动采样的模仿学习基座
- [HumanX](./amp-reward.md)：引入接触图 (Contact Graph) 与多教师蒸馏，解决风格模仿与外力估计
- [Any2Track](./any2track.md)：结合历史编码器与世界模型，实现对动态扰动的自适应动作模仿
- [AMS (Adaptive Motion Synthesis)](./ams.md)：通过物理可行性过滤与混合奖励机制，生成并学习平衡动作
- [Switch](./switch-framework.md)：引入增强技能图与缓冲节点，实现敏捷技能间的 100% 稳健切换
- [HAIC](../entities/paper-haic.md)：引入世界模型的教师-学生两阶段训练，用于物体交互任务
- [ase](ase.md)：对抗技能嵌入
- [CALM](../entities/paper-bfm-19-calm.md)：latent 方向控制

### 人类数据侧：大规模演示语料与标注

- [CLAW](./claw.md)：宇树 G1 的模块化语言-动作数据生成管线
- [HumanNet](../entities/humannet.md)：互联网级 **人中心** 视频语料（论文宣称约百万小时，为第一+第三人称合计，非百万小时 Ego；Open-HumanWAM 表 1 所用 HumanNet 子集策展后约 4.07 万小时）与交互导向标注管线，可作为「人类侧大规模演示」与 VLA 持续预训练的数据基础设施参照（与真机日志互补，不等价替代物理闭环）
- [EgoScale](./egoscale.md)：在 **两万小时量级** egocentric 人视频上做 **显式腕–手动作** 预训练，并系统测量 **数据规模–离线验证–真机灵巧** 的缩放关系；用 **对齐人–机 mid-training** 把表示锚到机器人（arXiv:2602.16710）
- [EgoVerse](../entities/paper-egoverse.md)：联盟式 **1,362 h** egocentric 人示教 + 跨实验室三具身 **BC/CFM 共训**——共训可涨分，但有效缩放依赖 **域对齐人数据锚定**，有限预算下 **场景多样性** 优先（arXiv:2604.07607）
- [EgoWAM](../entities/paper-egowam-egocentric-human-wam-co-training.md)：在 **固定 HPT 与数据混合** 下仅换 **世界预测目标**，实证 **朴素 BC 人–机协同训练** 可因 **具身差距 / misalignment** **损害** 性能，而 **WAM 动力学分支** 使策略能随 **野外 egocentric 人数据** 扩展（Georgia Tech RL²，[项目页](https://gatech-rl2.github.io/egowam.github.io/)）
- [EgoWild2Dex](../entities/paper-egowild2dex.md)：**538.9 h 野外 ego EgoWild** + **GeoFormer** 视角对齐 + **三阶段人–机训练**；每任务 **<1 h** robot 数据达 **96.7%** 长时程 **双手灵巧** 成功率（HKU×Kinetix，arXiv:2609.23755）
- [LaST-HD](../entities/paper-last-hd-latent-physical-reasoning.md)：用 **动作条件世界模型** 在 **共享潜式物理推理空间** 对齐人手与机器人轨迹，配套 **OOL Glove** 与 **mixed-to-human**（混合共训 + 人手 DAgger 纠偏），在真机操作任务上报告 **人类数据缩放与快速适应**（arXiv:2606.23685）
- [EgoPHI](../entities/paper-egophi.md)：从 **单目 ego RGB + 物体几何** 预测双手–关节物体 mesh 上 **稠密 3D 接触与力**；SOFA 仿真力监督 + ARCTIC/H2O 评测 + 透光真机 sim-to-real——可作为人类示范的 **物理层标注器** 上游 IL（ECCV 2026，arXiv:2608.13014；**部分开源**）

### 策略结构与训练系统

- [接触丰富任务中的模仿学习综述](../entities/paper-imitation-learning-contact-rich-tasks-survey.md) — 从示教模态、采集方式、学习范式到工业/家庭/医疗应用，梳理接触任务 IL 的研究版图。
- [HTD](./humanoid-transformer-touch-dreaming.md)：在人形接触丰富型移动操作中，把未来手部力与触觉 latent 预测作为行为克隆辅助目标，解决“有触觉输入但策略未必会用触觉”的问题
- [JEPA Policy](../entities/paper-jepa-policy.md)：成对监督 **动作块 + 未来视觉表征** 的扩散-free MIP；共享 Transformer 两次前向；仿真九任务 **83.0%** 均值、相对 100-step Diffusion Policy **33×** 决策加速（arXiv:2609.09630；**已开源**）
- [InstantMimic](../entities/paper-instantmimic.md)：GPU-native 整环训练系统，标准动作跟踪 **秒级** 收敛、AMASS **37.4 h→约 30 min**（arXiv:2609.09821；**待发布**）

### 真机示教语义增广（生成式场景扩增）

- [RoboAug](../entities/paper-roboaug.md)：单任务 **ACT** 上 **一帧 bbox** + one-shot 区域匹配与 **SAM2** 传播，**SDv3 全背景合成** 与 **区域对比损失** 提升背景/光照/干扰物 OOD 成功率（35k 真机 trial；arXiv:2602.14032；代码 **Coming Soon**）

### 非自稳定运动的失重机制 (Weightlessness Mechanism, WM)

针对非自稳定（non-self-stabilizing, NSS）运动（如坐下、躺下、靠墙），研究表明，过度严格的轨迹跟踪会阻碍机器人与环境建立稳定的接触。**Learn Weightlessness** (Xin et al., 2026) 提出通过模仿人类在 NSS 运动中的“失重”状态——选择性地放松特定关节，从而允许被动的身体-环境接触，最终实现运动的稳定。

该方法设计了：
1. **失重状态自动标注策略**：从单演示数据中自动标注“失重”标签。
2. **失重机制 (Weightlessness Mechanism, WM)**：通过网络输出动态决定哪些关节需要放松以及放松的程度（即输出 PD 增益的调节系数），从而在执行目标运动时实现有效的环境交互。

WM 无需针对特定任务进行微调，且能在不同环境配置（如不同高度的椅子、不同倾角的床）中展现出强泛化能力。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 训练调用者
  participant T as imitate_episodes.py
  participant D as EpisodicDataset
  participant P as ACTPolicy
  participant M as DETRVAE
  U->>T: 指定任务、种子和训练配置
  T->>D: load_data 加载 HDF5 集并拆分训练与验证
  D->>T: 返回相机帧、关节状态、动作片段及 is_pad
  T->>P: forward_pass 调用带示教目标的策略
  P->>M: 从图像、关节状态与示范动作预测动作序列
  M->>P: 返回动作、掩码预测和潜变量统计
  P->>T: 返回掩码 L1 和 KL 损失
  T->>T: 优化参数并保存检查点
```

以 ACT 的监督模仿训练为例。动作目标来自同一条演示中当前时刻起的有效片段，padding 位置通过掩码排除。

> 核对依据（2026-12-07，静态阅读）：[`tonyzhaozh/act@742c753c`](https://github.com/tonyzhaozh/act/tree/742c753c0d4a5d87076c8f69e5628c79a8cc5488) 的 [`imitate_episodes.py`](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/imitate_episodes.py)、[`utils.py`](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/utils.py)、[`policy.py`](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/policy.py)、[`detr/models/detr_vae.py`](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/detr/models/detr_vae.py)。

## 工程实践

> 依据：Osa et al., *An Algorithmic Perspective on Imitation Learning*（[原文通读归档](../../sources/papers/osa_algorithmic_perspective_imitation_learning_arxiv_1811_06711.md)）；标注「推断」处为结合本页内容的工程解读，非原文结论。

- **先选 BC 还是 IRL**：看哪种是期望行为「最简洁的描述」。操作类任务奖励难提特征，通常直接学动作 / 轨迹分布（BC）；需要泛化到新地形 / 新条件的规划类任务，学奖励更利于泛化（原文 §2.1、§5.1）。
- **先 IL 初始化、再 RL 精修**：专家演示用于约束昂贵的探索，常见做法是模仿热启动后再用 RL 微调（原文 §2.1），与本页「和强化学习的关系」一节一致。
- **必须处理分布偏移**：演示覆盖不了学习者自己会进入的状态，误差会逐步累积；纯 BC 数据里要包含「出错后如何恢复」的样本，或用 DAgger 式流程——BC 初始化后，用混合策略 βπ_E + (1-β)π_L 采样，由专家标注学习者访问到的状态，聚合后重训（原文 §3.4.1、§3.4.3）。
- **交互标注的代价**：DAgger 类方法需要专家在线标注与状态重置，物理机器人上往往昂贵；可按置信度只在低置信状态请求专家纠正（原文 §3.4.3.1-3.4.3.2）。推断：这是遥操作纠偏数据采集（见 [遥操作数据采集](../concepts/embodied-data-collection-four-layers-taxonomy.md)）的方法依据之一。
- **DAgger 的保证与β取法**：行为克隆在自身状态分布下误差可随任务长度 T 二次增长（T²ε），DAgger 把聚合数据重训后降为线性（Ross et al. §2.1、§3）；文中最简版本 β_i=I(i=1)（只在第 1 轮用专家驱动采样）通常表现最好，Mario 实验里 β_i=0.5^{i−1} 略高于它，β_i=0.9^{i−1} 收敛明显更慢（[DAgger 通读归档](../../sources/papers/dagger_reading_arxiv_1011_0686.md) §3、§5.2）。
- **无专家在线查询时用对抗式模仿**：只有离线专家轨迹、训练中不能再问专家时，GAIL 以判别器输出作代价、用 TRPO 更新策略，在 MuJoCo 任务上专家数据效率高于 BC/FEM/GTAL，但环境交互量与从奖励训练专家相当；Reacher 上 BC 反而更省数据（[GAIL 通读归档](../../sources/papers/gail_reading_arxiv_1606_03476.md) §6–§7）。推断：仿真里交互便宜时可考虑对抗式模仿，真机交互昂贵时更现实的是 BC 初始化（原文 §7 亦提出此设想，未验证）加少量 DAgger 式纠偏。
- **演示数据质量**：单一专家的示教通常比多专家混合更易学；示教中的多余 / 不良动作需要分段筛选，自动剔除仍是开放问题（原文 §5.2.1）。
- **本体不一致要先适配**：专家与机器人形态不同（如人到人形）时，动作需重定向后再学（原文 §1.3），对应本页流程中的「重定向与数据清洗」。
- **评估要自建**：原文指出没有被广泛接受的模仿学习基准与指标（§5.2.4）；推断：落地时需用真机成功率与失败驱动采样自行建立评估闭环。

[Agentic Data Curation](../entities/paper-agentic-data-curation.md) 提供了教师接近满分、学生仍失败的案例：先按 rollout 的失败节点检查可观测性、动作一致性和恢复样本，再决定是修演示还是改训练配置。

## 局限与风险

- **Retarget 误差**：MoCap 动作不一定适配机器人身体结构；[TwinDEX](../entities/twindex.md) 一类共设计接口则用同构外骨骼 **绕开** 软件 retarget，代价是锁死特定手。
- **分布偏移**：训练分布和真实部署差异
- **技能组合**：如何把多个独立技能串成复杂长序列

## 关联页面

- [Agentic-Teacher](../entities/paper-agentic-teacher-2611-17394.md)：失败状态生成局部纠错监督，动作扰动、去静帧与流匹配筛选提升可学习性。

- [位置词与无抓取运动数据](../entities/paper-location-words-vla.md) — 交换目标位置，检查路径记忆捷径与运动数据覆盖的交互。

- [WISP](../entities/paper-wisp-weight-space-programming.md) — 对照直接写小网络权重与逐拍查询 VLM：触觉闭环保留在本地。

- [MonoCatch：单目视觉下的灵巧手接抛物](../entities/paper-monocatch.md)：拦截位置对了也可能因反弹掉落，因此应把接触、接稳与投出分开验收。


- [PHASE：用历史视觉缓存区分任务阶段](../entities/paper-phase.md)

- [DemoShift-Bench](../entities/paper-demoshift-bench.md)：将日常示范的视频视角、速度、干扰和语言冲突分别纳入策略评测。

- [FINEST](../entities/paper-finest.md)：在同示范预算下对照直接插入与带失败纠偏的探索示范。

- [RePace](../entities/paper-repace-demonstration-speedup.md)：离线重定时保留关键交互段，应将任务成功和步数变化一起报告。

### 先读：定位与对照

- [具身数据采集四层术语地图](../concepts/embodied-data-collection-four-layers-taxonomy.md) — 演示数据从视角/设备/教法到 episode 与动作标签的判读主线
- [机器人数据监督信号分流](../concepts/robot-data-supervision-signal-types.md) — 示范/rollout/接管/Ego 各回答何种 IL 提问
- [深度学习基础](../concepts/deep-learning-foundations.md)
- [Reinforcement Learning](./reinforcement-learning.md)
- [RL vs Imitation Learning](../comparisons/rl-vs-il.md)（两大策略学习路线的系统性对比）
- [robomimic](../entities/robomimic.md) — BC / BC-RNN / HBC 与离线 RL 的统一框架；CoRL 研究揭示示范质量、历史信息与观测选择对 IL 结果的影响
- [机器人学习五大范式](../comparisons/robot-learning-five-paradigms-taxonomy.md) — IL 作为示范信号主线，与 RL / LfV / VLA / 持续学习对照
- [Sergey Levine：表达力更强的连续动作策略](../overview/sergey-levine-diffusion-expressive-policies.md) — 扩散/flow → chunk → IL / offline RL 的讲者读法
- [具身智能高频面试题库](../entities/embodied-interview-qa.md) — 卷三 IL/VLA 面试速查（BC / DAgger / ACT / Diffusion Policy）

### 核心算法与学习目标

- [Behavior Cloning](./behavior-cloning.md) — 最基础的离线监督式 IL 基线
- [DAgger](./dagger.md) — 用专家回标策略访问到的状态，缓解 covariate shift
- [Inverse Reinforcement Learning](./inverse-reinforcement-learning.md) — 从演示推断奖励再交给 RL；GAIL 只匹配占用，AIRL 才追求可迁移 $r$
- [BC Mysteries](../concepts/behavioral-cloning-mysteries.md) — 真机风格演示上 BC 的过拟合 / 开环 / 容量 / 特征反直觉
- [VLA](./vla.md) — 把语言、视觉与动作统一进多模态模仿学习 / foundation policy 路线
- [Foundation Policy（基础策略模型）](../concepts/foundation-policy.md)
- [SMP](./smp.md) (基于得分匹配的运动先验)
- [ADD](./add.md) (对抗性微分判别器，消除运动伪影)
- [LCP](./lcp.md) (Lipschitz 约束策略，提升控制鲁棒性)
- [AWR](./awr.md) (优势加权回归，简单高效的离策学习)
- [TOPReward](../entities/paper-topreward.md) — 零样本 VLM 进度差作权重的加权 BC（项目页称 TOP-AWR，v2 论文称 TOP-RWBC）
- [Chronos](../entities/paper-chronos.md) — 全历史 SSM + IMLE + 二阶桥的非马尔可夫模仿（arXiv:2606.30318）
- [Seeker](../entities/paper-seeker.md) — 无空间标签的动作监督视觉瓶颈；少数据 MimicGen / xArm（arXiv:2608.13422；已开源）
- [BooST](../entities/paper-boost-skill-transfer.md) — 语义+运动 VQ-VAE 技能码，LIBERO 少样本（arXiv:2608.10600；训练仓未开）
- [TSIL（论文实体）](../entities/paper-tsil-temporal-self-imitation-learning.md) — RL 训练期按配置挖掘快速成功并效率加权回放（arXiv:2606.19752）

### 人形动作模仿与运动先验

- [DeepMimic](./deepmimic.md) (经典的显式轨迹跟踪模仿学习)
- [BeyondMimic](./beyondmimic.md) — 强调精确物理建模的人形动作模仿框架
- [ASE](./ase.md) (对抗性技能嵌入)
- [Any2Track](./any2track.md) — 结合历史编码器与世界模型的自适应动作模仿
- [AMP Reward (HumanX)](./amp-reward.md) — 引入接触图与判别器奖励的风格模仿
- [AMS](./ams.md) — 物理可行性过滤与混合奖励机制
- [HAIC](../entities/paper-haic.md) — 基于世界模型的教师-学生训练范式
- [Learn Weightlessness](../../sources/papers/learn_weightlessness.md) — 针对非自稳定运动的失重模仿机制
- [InterPrior（论文实体）](../entities/paper-interprior.md) — HOI 模仿专家 → 变分蒸馏 → RL 微调的可泛化运动先验（arXiv:2602.06035）
- [SkillMimic（论文实体）](../entities/paper-notebook-skillmimic-learning-basketball-interaction-skill.md) — 统一 HOI 模仿 + Contact Graph 学可复用篮球技能（arXiv:2408.15270）
- [Learning to Ball（论文实体）](../entities/paper-notebook-learning-to-ball.md) — 非结构化对抗模仿学子技能 + soft router 拼长程篮球连招（arXiv:2509.22442）
- [Motion Retargeting](../concepts/motion-retargeting.md) — MoCap 数据需经过 Motion Retargeting 才能作为 IL 的参考轨迹
- [Whole-Body Control](../concepts/whole-body-control.md)
- [Locomotion](../tasks/locomotion.md)

### 人类演示数据 / one-shot 与 ICL

- [EgoScale](./egoscale.md) — 海量 egocentric 人视频预训练 VLA + 对齐 mid-training 的灵巧操作迁移案例
- [EgoVerse](../entities/paper-egoverse.md) — 联盟式 egocentric 人示教与跨实验室共训缩放判据
- [EgoWAM](../entities/paper-egowam-egocentric-human-wam-co-training.md) — WAM 动力学监督 vs BC：野外人数据缩放与 misalignment 鲁棒性
- [HumanNet](../entities/humannet.md) — 大规模人中心视频语料与跨本体迁移的数据侧参照
- [EgoPHI（论文实体）](../entities/paper-egophi.md) — ego 视觉 mesh 级接触+力估计；仿真力监督与真机 sim-to-real（arXiv:2608.13014；ETH SIPLAB）
- [机器人 In-Context Learning（概念 taxonomy）](../concepts/robot-in-context-learning.md) — one-shot / few-shot 示范归纳与真 ICL 判别
- [S1（Skild）](../entities/skild-s1.md) — 把模仿从「后训练克隆」改成「上下文示范」的闭源样本
- [HOST](../entities/paper-host-one-shot-human-video.md) — 单条人视频、约 29 s、不改权重；八任务 62%；代码+权重已开（arXiv:2607.20033）
- [GEN-1.5](../entities/generalist-gen15-one-shot.md) — 闭源 physical prompting；one-shot ~59% / 10 步 ~83%
- [Zero-WAM](../entities/paper-zero-wam.md) — 人视频作 in-context 任务规格；代码待发布（arXiv:2608.26103）
- [CLAW (宇树 G1 全身动作数据生成管线)](./claw.md) — 通过 MuJoCo 仿真和组合原子动作快速生成带语言标签的专家数据
- [TwinDEX](../entities/twindex.md) — 三指外骨骼 robot-free 示范 → 同构手策略（闭源；宣称零真机数据）
- [DEUX（XYZ）](../entities/xyz-deux.md) — 真店手套采数 → Brain X IL/RL 的闭源服务机器人样本
- [SPD](../entities/paper-spd.md) — 仿真 VR 灵巧手预训练 + 真机短微调 BC（CoRL 2026）
- [VERAGMIL](../entities/paper-veragmil.md) — VR + Isaac Sim 颗粒喂食仿真；BC/BCQ + VR 示范（IROS 2025；arXiv:2608.18258）

### 工程栈、数据集与部署

- [robot_lab](../entities/robot-lab.md) — 提供高效 IL/RL 任务开发环境的扩展框架
- [LeRobot](../entities/lerobot.md) — Hugging Face 开发的具身智能全栈框架
- [MimicKit](../entities/mimickit.md) (Xue Bin Peng 团队开发的模块化运动控制框架)
- [ProtoMotions](../entities/protomotions.md) (NVIDIA 开发的高性能仿真与控制框架，支持超大规模并行训练)
- [LeTools](../entities/letools.md) — 乐聚 Kuavo 官方 rosbag→LeRobot v3→ACT/VLA 训练部署栈
- [LET-Base-Dataset](../entities/let-base-dataset.md) — Kuavo 真机操作小时库（CC-BY-NC-SA）
- [RL Runner（训练循环编排）](../concepts/rl-runner.md) — Imitation Runner：BC / DAgger / GAIL 的采集–模仿循环，与蒸馏 Runner 分源
- [Sim2Real](../concepts/sim2real.md)
- [Humanoid Transformer with Touch Dreaming](./humanoid-transformer-touch-dreaming.md) — 用未来触觉 latent 预测增强人形接触丰富型操作的行为克隆策略

### 评测、鲁棒性与协作前沿

- [Imitator Game](../entities/paper-imitator-game.md) — L0–L3 意图级模仿基准；L3 功能替代崩溃；MIT 仓 + IG-10K 已开源（arXiv:2608.22301）
- [TacO（触觉传感器操作基准）](../entities/paper-taco-tactile-sensor-benchmark.md) — 统一 ACT 管线跨模态触觉真机 IL 评测（arXiv:2605.21976）
- [SpeedTuning](../entities/paper-speedtuning.md) — 冻结模仿基座，只学执行速度倍率（ICRA 2025；仿真仓已开源）
- [ParcelStow](../entities/paper-parcelstow.md) — G1 L6 上问模仿是否继承专家跨速度鲁棒性；\(r=2\) 时 ACT 53% / 专家 84%（arXiv:2609.01453）
- [SAI](../entities/paper-sai-sequential-asymmetric-imitation.md) — 双机物理耦合：单遥操作三阶段课程，提升相位同步与伙伴让步（arXiv:2606.16490）
- [TRACE](../entities/paper-trace-causal-memory.md) — 延迟证据操作：固定槽因果记忆 + 路径签名路由；插件增强 ACT/DP（[corl-trace](https://github.com/Jeong-zju/corl-trace) 已开源）
- [Zeno-1](../entities/paper-zeno-1-collaborative-intelligence.md) — 3B 去中心化协作 VLA 式基础模型；CPI 闭环伙伴交互（Zeno AI 报告）

## 参考来源
- [KungFuAthleteBot](../entities/paper-kungfuathlete-humanoid-martial-arts-tracking.md) — 高动态武术参考与 tracking+recovery（[source](../../sources/papers/kung_fu_athlete_bot.md)）
- [KungfuBot 2 / VMS](../entities/paper-notebook-kungfubot-2.md) — 混合局部/全局跟踪 + 段级奖励的单策略多技能模仿（[来源笔记](../../sources/papers/kungfubot2_vms_icra2026.md)）
- Ross et al., *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* — DAgger 原论文（[原文通读归档](../../sources/papers/dagger_reading_arxiv_1011_0686.md)）
- Ho & Ermon, *Generative Adversarial Imitation Learning* — GAIL 原论文（[原文通读归档](../../sources/papers/gail_reading_arxiv_1606_03476.md)）
- Osa et al., *An Algorithmic Perspective on Imitation Learning*（[综述归档，通读未完成](../../sources/papers/osa_algorithmic_perspective_imitation_learning_arxiv_1811_06711.md)）
- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* — 生成式 IL 代表工作
- [sources/papers/imitation_learning.md](../../sources/papers/imitation_learning.md) — DAgger / ACT / Diffusion 来源摘要
- [sources/papers/humanoid_touch_dream.md](../../sources/papers/humanoid_touch_dream.md) — HTD / Touch Dreaming 来源摘要
- [sources/papers/humannet.md](../../sources/papers/humannet.md) — HumanNet 百万小时人中心视频与 VLA 受控预训练叙事
- [sources/papers/interprior_arxiv_2602_06035.md](../../sources/papers/interprior_arxiv_2602_06035.md) — InterPrior：物理 HOI 变分蒸馏 + RL 微调 来源摘要
- [SPD 论文归档](../../sources/papers/spd_corl_2026.md) — 仿真 VR 灵巧手预训练 + 真机 BC 微调
- [sources/papers/mimic_video_arxiv_2512_15692.md](../../sources/papers/mimic_video_arxiv_2512_15692.md) — mimic-video：Video-Action Model 与 VLA 对照（arXiv:2512.15692）摘录
- [sources/papers/egoscale_arxiv_2602_16710.md](../../sources/papers/egoscale_arxiv_2602_16710.md) — EgoScale：人视频规模预训练 VLA + 对齐 mid-training（arXiv:2602.16710）摘录
- [sources/papers/egoverse_arxiv_2604_07607.md](../../sources/papers/egoverse_arxiv_2604_07607.md) — EgoVerse：联盟 egocentric 人示教与跨实验室共训研究（arXiv:2604.07607）
- [sources/papers/egowam.md](../../sources/papers/egowam.md) — EgoWAM：WAM 人–机协同训练与世界目标消融（项目页）摘录
- [sources/papers/last_hd_arxiv_2606_23685.md](../../sources/papers/last_hd_arxiv_2606_23685.md) — LaST-HD：潜式物理推理 + OOL Glove 人手→机器人 VLA（arXiv:2606.23685）摘录
- [sources/papers/jepa-policy_arxiv_2609_09630.md](../../sources/papers/jepa-policy_arxiv_2609_09630.md) — JEPA Policy：配对未来表征的扩散-free IL（arXiv:2609.09630）
- [sources/papers/instantmimic_arxiv_2609_09821.md](../../sources/papers/instantmimic_arxiv_2609_09821.md) — InstantMimic：GPU-native 物理技能训练系统（arXiv:2609.09821）
- [sources/sites/nvidia-research-egoscale.md](../../sources/sites/nvidia-research-egoscale.md) — NVIDIA Research EgoScale 官方项目页索引
- [sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md](../../sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md) — TacO：统一 ACT 跨模态触觉真机 IL 基准
- [sources/papers/learn_weightlessness.md](../../sources/papers/learn_weightlessness.md) — Learn Weightlessness (WM) 来源摘要
- [sources/papers/holomotion_arxiv_2605_15336.md](../../sources/papers/holomotion_arxiv_2605_15336.md) — HoloMotion-1：野外视频重建 + MoCap 混合语料，稀疏 MoE Transformer + 序列级 PPO 的零样本全身跟踪
- [sources/blogs/claw_unitree_g1_language_annotated_motion_data.md](../../sources/blogs/claw_unitree_g1_language_annotated_motion_data.md) — CLAW 数据生成管线资料
- [sources/repos/robot_lab.md](../../sources/repos/robot_lab.md) — robot_lab RL 训练框架资料
- [Xbotics-Embodied-Guide](../../sources/repos/xbotics-embodied-guide.md) — 任务驱动的工程实践路径与 LeRobot 应用
- [Imitation Learning 论文导航](../../references/papers/imitation-learning.md) — 论文集合
- [机器人论文阅读笔记：DeepMimic](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/DeepMimic_Example-Guided_Deep_RL_of_Physics-Based_Character_Skills/DeepMimic_Example-Guided_Deep_RL_of_Physics-Based_Character_Skills.html)
- [机器人论文阅读笔记：ASE](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/ASE_Adversarial_Skill_Embeddings_for_Large-Scale_Motion_Control/ASE_Adversarial_Skill_Embeddings_for_Large-Scale_Motion_Control.html)
- [机器人论文阅读笔记：CALM](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/CALM_Conditional_Adversarial_Latent_Models_for_Directable_Virtual_Characters/CALM_Conditional_Adversarial_Latent_Models_for_Directable_Virtual_Characters.html)
- [机器人论文阅读笔记：Diffusion Policy](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/Diffusion_Policy/Diffusion_Policy.html)
- [sergey_levine_diffusion_rl_robotics_simons_youtube.md](../../sources/courses/sergey_levine_diffusion_rl_robotics_simons_youtube.md) — Levine @ Simons：生成式动作头与长 action chunk 对 IL 的抬升（官方 abstract）
- [wechat_embodied_heart_robot_icl_gen15_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_heart_robot_icl_gen15_survey_2026-08-25.md) — 机器人 ICL taxonomy 综述（具身智能之心，2026-08-25）
- [wechat_mbot_embodied_icl_survey_2026-09.md](../../sources/blogs/wechat_mbot_embodied_icl_survey_2026-09.md) — 具身 ICL 演化综述 VIMA→S1（Mbot 具身智能实验室，2026-09）
- [seohong_behavioral_cloning_mystery.md](../../sources/blogs/seohong_behavioral_cloning_mystery.md) — 真机风格 BC 四条反直觉（仿真复现）
- [skild_s1_in_context_learning.md](../../sources/blogs/skild_s1_in_context_learning.md) — 视频 ICL 预训练，未见长程操作（闭源）

## 推荐继续阅读

- 延伸阅读：[FailPoint-X: A Policy-Matched, Failure-Anchored Benchmark for Offline VLA Post-Training from Human Takeovers](../entities/paper-failpoint-x.md)。用同一个策略生成失败并初始化后训练，固定留出的失败状态起点比较人类接管学习。

- [Imitation Learning 论文导航](../../references/papers/imitation-learning.md)
- [Diffusion Policy (Blog)](https://diffusion-policy.cs.columbia.edu/)（当前 IL 方向最活跃的生成式路线）
- Ross et al., *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*（DAgger 原论文）
- Peng et al., *AMP: Adversarial Motion Priors for Style-Preserving Physics-Based Humanoid Motion Synthesis*（IL + RL 融合路线）

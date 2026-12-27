---
type: concept
tags: [world-action-models, wam, vla, world-models, embodied-ai, survey]
status: complete
updated: 2026-12-27
summary: "World Action Models（WAM）把环境前向预测与可执行动作生成耦合在同一具身策略里，以联合分布 p(o',a|o,l) 为对象，区别于纯反应式 VLA 与单独的世界模型；含 DreamWAM、FACT、Flex-π、LAWA、Dyna-2 与 Riemann-1.0（全因果动作优先）等实例。"
related:
  - ../entities/paper-motion-world-models.md
  - ../entities/paper-wam-vs-vla-controlled.md
  - ../entities/paper-zeta0.md
  - ../entities/paper-ar-wam.md
  - ../entities/paper-mawam-coordinated-manipulation.md
  - ../entities/paper-self-evolving-wam-futuring.md
  - ../entities/paper-forcewam.md
  - ../entities/rhoda-ai.md
  - ../entities/paper-dreamtrue-action-faithful-world-model.md
  - ./inverse-dynamics-model.md
  - ../entities/paper-vgi-white-paper.md
  - ../entities/paper-lawa.md
  - ../entities/paper-riemann-1.md
  - ../entities/dyna-2.md
  - ../../roadmap/depth-wam.md
  - ../queries/embodied-fm-taxonomy-loop.md
  - ../entities/paper-unified-robot-learning-survey.md
  - ../overview/robot-world-models-action-consequence-technology-map.md
  - ../overview/physical-ai.md
  - ../entities/rekacs2-10k-dataset.md
  - ../entities/lumo-2.md
  - ../entities/philia.md
  - ../entities/paper-dswam-dual-system-wam.md
  - ../entities/paper-lima-async-dual-system-wam.md
  - ../entities/paper-dynawm-vla-online-correction.md
  - ../entities/paper-dreamsteer-vla-deployment-steering.md
  - ../entities/paper-dreamwam.md
  - ../entities/paper-fact.md
  - ../entities/paper-flex-pi.md
  - ../entities/paper-phi-wm-acteffect.md
  - ../entities/paper-motubrain.md
  - ../entities/paper-rift-wam.md
  - ../entities/paper-wam-realtime-async.md
  - ../entities/paper-vt-wam-visuotactile-contact-rich.md
  - ../entities/paper-n0-twam.md
  - ../entities/neoteai.md
  - ../entities/paper-meco-wam-4d-geometry-cotraining.md
  - ../entities/paper-4d-wam.md
  - ../entities/paper-sg-wam-semantic-guidance.md
  - ../entities/paper-law.md
  - ../entities/paper-dit4dit-video-action-model.md
  - ../entities/paper-motionwam-humanoid-loco-manipulation-wam.md
  - ../entities/paper-omega-0.md
  - ../entities/paper-loopwam.md
  - ../entities/paper-abot-m05-mobile-manipulation-wam.md
  - ../entities/paper-worldvln-aerial-vln-wam.md
  - ../entities/paper-navwam-goal-conditioned-visual-navigation-wam.md
  - ../entities/paper-egowam-egocentric-human-wam-co-training.md
  - ../entities/paper-autodidactwam.md
  - ../entities/paper-gift-intermediate-feature-training.md
  - ../entities/paper-thaw-vla.md
  - ../entities/paper-dualwam.md
  - ../entities/flux-3-action.md
  - ../overview/open-source-reproducibility-9-papers-technology-map.md
  - ../entities/paper-ld4wam.md
  - ../entities/paper-dreammimic.md
  - ../entities/paper-glancewam.md
  - ../entities/paper-me-dex-1-0.md
  - ../entities/paper-lawam.md
  - ../entities/paper-openwam.md
  - ../entities/paper-wam-design-empirical-study.md
  - ../entities/paper-r2-wam-visual-representations.md
  - ../entities/paper-ge-act-2.md
  - ../overview/glancewam-vla-crew-10-papers-technology-map.md
  - ../entities/paper-egoverse.md
  - ../entities/paper-embodiedvae.md
  - ../entities/paper-wam-ttt-human-video-test-time-steering.md
  - ../entities/paper-zero-wam.md
  - ../entities/paper-host-one-shot-human-video.md
  - ../entities/paper-wall-ss.md
  - ../overview/wam-vla-cross-embodiment-9-papers-technology-map.md
  - ../entities/paper-x-foresight.md
  - ../entities/paper-x-mind.md
  - ../entities/paper-world-action-planner.md
  - ../entities/paper-rise-adaptive-imagination-wam.md
  - ../entities/paper-xpace.md
  - ../entities/paper-skelewam-efficient-manipulation.md
  - ../entities/paper-uniwam-unified-world-action-model.md
  - ../entities/paper-worldscape-policy-2.md
  - ../entities/unifolm-world-model-action.md
  - ../entities/paper-gwm-first-principles.md
  - ../overview/gwm-closed-loop-5-papers-technology-map.md
  - ../tasks/vision-language-navigation.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../overview/wam-motion-control-five-paths.md
  - ./humanoid-policy-network-architecture.md
  - ../methods/vla.md
  - ../methods/generative-world-models.md
  - ./functional-taxonomy-world-models.md
  - ../entities/paper-sa-2607-06401-a-definition-and-roadmap-for-world-models.md
  - ../methods/model-based-rl.md
  - ../methods/being-h07.md
  - ../entities/paper-being-m07-humanoid-latent-wam.md
  - ../methods/pelican-unified-1.md
  - ../methods/defi-decoupled-dynamics-vla.md
  - ../entities/tau0-world-model.md
  - ../entities/dexmal-dw05.md
  - ../entities/paper-kairos-native-world-model-stack.md
  - ../entities/paper-internvla-a15-unified-vla.md
  - ../entities/paper-data-pyramid-embodied-manipulation.md
  - ../tasks/loco-manipulation.md
  - ./ai-auto-research.md
  - ../entities/paper-rcl-wam-robot-learning-control-survey.md
  - ../entities/awesome-world-models.md
  - ../entities/paper-cf-wam-dynamic-next-state-prediction.md
  - ../entities/paper-long-wam-scaling-context.md
  - ../entities/paper-internw0-delta.md
  - ../entities/paper-uranus.md
  - ../entities/paper-wing-world-action-spectral-guidance.md
  - ../entities/paper-thinker-wm-unified-world-model.md
  - ../entities/paper-onewm-unified-causal-training.md
  - ../entities/paper-prismwam.md
  - ../entities/runway-praxis-1.md
original:
  - ../../sources/papers/wam_survey_reading_arxiv_2605_12090.md
sources:
  - ../../sources/papers/mawam_arxiv_2611_25105.md
  - ../../sources/papers/internw0_delta_arxiv_2609_31394.md
  - ../../sources/papers/world_action_models_survey_2605.md
  - ../../sources/papers/world_model_definition_roadmap_arxiv_2607_06401.md
  - ../../sources/blogs/worldlabs_functional_taxonomy_world_models.md
  - ../../sources/papers/data_pyramid_embodied_manipulation_arxiv_2607_24744.md
  - ../../sources/papers/dit4dit_arxiv_2603_10448.md
  - ../../sources/papers/motionwam_arxiv_2606_09215.md
  - ../../sources/papers/abot_m05_arxiv_2607_00678.md
  - ../../sources/papers/navwam_arxiv_2606_13494.md
  - ../../sources/papers/egowam.md
  - ../../sources/papers/ld4wam_arxiv_2608_22403.md
  - ../../sources/papers/dreammimic_arxiv_2608_22278.md
  - ../../sources/papers/wam_ttt_arxiv_2607_06988.md
  - ../../sources/papers/being_m07.md
  - ../../sources/papers/pelican_unified_uei_arxiv_2605_15153.md
  - ../../sources/papers/defi_arxiv_2604_16391.md
  - ../../sources/papers/x_foresight_arxiv_2605_24892.md
  - ../../sources/papers/x_mind_arxiv_2606_28758.md
  - ../../sources/papers/world_action_planner_arxiv_2607_27599.md
  - ../../sources/papers/rise_adaptive_imagination_arxiv_2608_20430.md
  - ../../sources/papers/worldscape_policy_2_arxiv_2607_18840.md
  - ../../sources/blogs/wechat_embodied_station_gwm_closed_loop_2026-09-10.md
  - ../../sources/papers/gwm_first_principles_shengshu_2026.md
  - ../../sources/papers/dreamwam_arxiv_2608_04996.md
  - ../../sources/papers/fact_arxiv_2608_10232.md
  - ../../sources/papers/flex_pi_arxiv_2608_10860.md
  - ../../sources/papers/motubrain_arxiv_2604_27792.md
  - ../../sources/papers/rift_wam_arxiv_2608_11521.md
  - ../../sources/papers/4d_wam_arxiv_2608_08023.md
  - ../../sources/papers/sg_wam_semantic_guidance_arxiv_2608_08839.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_2026-08-17.md
  - ../../sources/papers/wam_realtime_async_arxiv_2608_01880.md
  - ../../sources/blogs/dyna_2_million_hour_wam.md
  - ../../sources/papers/riemann_1_0.md
  - ../../sources/repos/awesome-wam-openmoss.md
  - ../../sources/sites/awesome-wam-openmoss.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/sites/awesome-world-action-models-rcl.md
  - ../../sources/papers/rcl_wam_robot_learning_survey.md
  - ../../sources/blogs/wechat_embodied_heart_rcl_wam_survey_2026-09-25.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/dexmal_opendw.md
  - ../../sources/repos/unifolm-world-model-action.md
  - ../../sources/sites/rekacs2-10k.md
  - ../../sources/sites/unifolm-world-model-action-github-io.md
  - ../../sources/papers/openwam_arxiv_2609_07398.md
  - ../../sources/papers/wam_design_empirical_arxiv_2609_24048.md
  - ../../sources/papers/uniwam_arxiv_2610_02054.md
  - ../../sources/repos/uniwam.md
  - ../../sources/papers/onewm_arxiv_2610_21095.md
  - ../../sources/papers/prismwam_arxiv_2610_26564.md
  - ../../sources/papers/r2_wam_visual_representations_arxiv_2610_13024.md
  - ../../sources/sites/r2-wam-visual-representations-project.md
---

# World Action Models（WAM，世界–动作模型）

**World Action Models（WAM）**：具身基础模型中，把 **环境在干预下的前向演化（未来观测/状态）** 与 **可执行控制动作** 放在 **同一策略框架** 里联合建模的一类方法；其对象可概括为 **未来与动作的联合分布** \(p(o', a \mid o, l)\)，而不是只对动作边缘化建模。

## 一句话定义

让模型在生成动作时 **必须依托对未来世界的显式前向预测**，且该预测与动作在结构与训练目标上 **耦合**，而不是事后外挂仿真或辅助分支。

领域背景见 [Physical AI 总览](../overview/physical-ai.md)：该页从物理闭环解释感知、世界建模、动作与部署约束之间的关系。

近期跨本体实例：[GreenWAM](../entities/paper-greenwam.md) 将 20 类机器人映射到 79 个共享关节槽位，并联合训练世界预测与策略生成。

多模态世界预测实例：[Thinker-WM](../entities/paper-thinker-wm-unified-world-model.md) 将 RGB、度量深度与机器人动作纳入统一动态表征。

**OneWM**（[arXiv:2610.21095](../entities/paper-onewm-unified-causal-training.md)）进一步在因果视频—动作模型中混合干净、部分干净和带噪动作条件，检验前向世界预测与动作生成的互相增益。

**PrismWAM**（[arXiv:2610.26564](../entities/paper-prismwam.md)）把外观语义目标与动作相关物理状态分开：预测目标 RGB 提供语义约束，未来深度 rollout 作为生成动作块的中间条件；官方 README 提供代码、训练配方及 RoboTwin 2.0、RoboDojo、LIBERO 权重。

**MAWAM**（[论文详情](../entities/paper-mawam-coordinated-manipulation.md)，arXiv:2611.25105）将 Joint WAM 从单个机器人扩展到固定多机器人团队，通过跨代理注意力在同一生成样本中联合预测每台机器人的动作与私有相机未来，并用身份/角色分离保留控制器归属；适合与单机器人联合 WAM 的表征和部署边界对照。

**[Phoenix-MWA](../entities/paper-phoenix-mwa.md)** 将双教师蒸馏后的场景结构潜变量与 Wan VAE 外观拼接，再由视频与动作专家联合去噪。阅读时分清表征训练数据池和 WAM 的机器人子集，以及主论文和独立的接触/交互后训练工作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 联合预测世界动态与动作的多模态模型 |
| VLA | Vision-Language-Action | 传统分模块的级联对照基线 |
| WM | World Model | 侧重环境预测、动作后解码的架构 |
| IDM | Inverse Dynamics Model | 由未来潜变量反推动作的常见头 |
| RL | Reinforcement Learning | 可用 WAM 想象 rollout 微调策略 |

## 为什么重要

- **VLA** 在多任务语义与语言条件上很强，但常见形态仍是 **当前观测 → 动作** 的反应式映射，对 **长程物理后果** 与 **反事实 rollout** 的显式表达有限。
- **世界模型** 擅长 \(p(o' \mid o, a)\)，却 **不单独构成** 可部署策略：还需要 planner、策略头或二阶段系统。
- **WAM** 试图把两条线收束到一个范式里：既是 **预测器** 又是 **控制器**，便于讨论 **耦合方式、数据混合、评测协议** 与 **安全部署** 上的共同问题。
- 在 [Fei-Fei 功能分类](./functional-taxonomy-world-models.md) 里，WAM 落在 **Planner**，并通常横跨 Simulator。[上海人工智能实验室 2607.06401](../entities/paper-sa-2607-06401-a-definition-and-roadmap-for-world-models.md) 据此强调：WAM **不是** 与 observation / latent / 3D 并列的第四实现列，只是「预测状态 ↔ 生成动作」的跨架构功能范式。

## 核心原理

> 依据综述 [arXiv:2605.12090](https://arxiv.org/abs/2605.12090) §2、§4（归档：[通读笔记](../../sources/papers/wam_survey_reading_arxiv_2605_12090.md)）。

- **目标分布：** VLA 学 p(a|o,l)，世界模型学 p(o'|o,a)，WAM 学联合 p(o',a|o,l)；关键判据是前向预测与动作生成在训练与推理链路中耦合。
- **Cascaded WAM：** 先预测未来（像素视频、隐特征或光流）再解码动作，两模块可分开训练。像素载体可解释、可借力大视频模型，但长程生成易语义漂移；隐空间载体免像素解码、更快。
- **Joint WAM：** 单一模型同时输出未来状态与动作，统一目标训练。自回归路线把两者序列化为 token（易受早期幻觉传播、串行延迟拖累）；扩散 / 流匹配路线用单流或多流 DiT 并行去噪，更适合高频闭环。
- **数据逻辑：** 成对 (o,a,o') 数据提供动作接地，大量无动作视频提供视觉动力学先验，联合训练可同时消化两类数据。

## 核心结构：与相邻概念的分界

### 动态操作中的角色感知预测

[FoveaWAM](../entities/paper-foveawam.md)对目标预测精细 SE(3)，对周围预测稀疏三维流，静态部分读取当前 RGB-D。OnTimeBench Native 在推理期间推进场景，避免用暂停世界的分数高估低速策略。

### 联合去噪内部的稀疏加速

[Sparse-WAM](../entities/paper-sparse-wam.md)按动作对未来帧的注意力保留逐帧核心区域和共享空间锚点，Pilot 复用选择与打包，保留所有观测/动作 token。**无需额外训练**指加速机制，无须删掉整个未来分支，也不代表基座训练免费。RTX 4090 上 LIBERO 为 1.98×（dense eager 参照）；Cosmos 3 Edge 同后端对照为 **1.56×**。成功率、筛选开销和后端必须同步比较，chunk 推理延迟不可当作电机控制周期。

| 范式 | 典型对象 | 角色 |
|------|-----------|------|
| **VLA** | \(p(a \mid o, l)\) | 语义接地强；多数实现不显式滚未来世界 |
| **World model** | \(p(o' \mid o, a)\) | 预测下一观测/潜状态；策略可外接 |
| **WAM** | \(p(o', a \mid o, l)\)（或等价分解） | **未来预测参与动作条件化**，且为 **端到端策略的一部分** |

仓库内已有 **潜空间世界–动作** 先验的实例讨论，可与本概念对照阅读：[Being-H0.7](../methods/being-h07.md)。

## 架构族谱（综述 taxonomy）

### OpenMOSS 主线：Cascaded vs Joint

[OpenMOSS 2605.12090](../../sources/papers/world_action_models_survey_2605.md) 将实现路线粗分为 **Cascaded** 与 **Joint** 两族；二者差别在于 **世界预测与动作解码的模块边界** 与 **训练时的监督如何共享**。

### RCL 主线：2×2（架构 × 预测–动作接口）

[RCL 机器人向 WAM 综述（arXiv:2609.16074）](../entities/paper-rcl-wam-robot-learning-control-survey.md) 与 [Awesome World-Action Models（RCL）](../entities/paper-rcl-wam-robot-learning-control-survey.md) 把两轴 **解耦**：

| 轴 | 选项 | 直觉 |
|----|------|------|
| **架构** | One Model / Dual-system | 世界与动作是否共享同一骨干 vs 分专家 |
| **接口** | Joint prediction / IDM | 联合出 \((\mathbf{O}, \mathbf{A})\) vs 先 \(p(\mathbf{O}\mid h,\ell)\) 再 \(p(\mathbf{A}\mid h,\mathbf{O})\) |

形成 **Q1–Q4** 四象限（站点可交互筛选）。**Joint training alone 不决定 One Model**；部分 IDM 推理时不显式滚完整未来。选型时可用 RCL 象限对照下文 Cascaded/Joint 实例。

**受控设计实证（三星等，arXiv:2609.24048）**：[WAM 设计要素受控实证](../entities/paper-wam-design-empirical-study.md) 在 **固定 Fast-WAM / LDA-1B 骨干** 下分别扫 **6 种视频–动作因果、8 种潜空间表征、4 种训练目标**，给出三条可操作的分布依赖规律：**(1)** 生成未来主要通过 **时间组织** 而非精确像素内容影响动作，且 **因果视频生成** 比严格 token 时序隔离更关键；**(2)** **inter-frame latent 偏 ID、framewise 偏 OOD**，预编码跨帧关系在 shift 下更脆；**(3)** **ID 上 BC-only 仍强**，**OOD 上 BC+VG 分阶段**（先 80% 稳表征再引入 dynamics）最优。读具体系统论文前可先对照该页三轴 checklist。

**视觉表征的受控比较**：[R²-WAM（arXiv:2610.13024）](../entities/paper-r2-wam-visual-representations.md) 在固定训练设置下比较 13 种视觉表征、5 种集成机制与多源组合；结果支持先选强通用表征和有效的联合预测机制，再根据新增任务信息决定是否组合更多来源。它补充了 [WAM 设计要素受控实证](../entities/paper-wam-design-empirical-study.md) 对视频–动作因果、潜空间与训练目标的分析。

**control utility 准则**（RCL 强调）：动作接地、时空一致、闭环改进、实时预算 — 避免只用视觉保真评价 WAM。

### RCL 综述：数据金字塔与两阶段训练（arXiv:2609.16074）

[RCL 机器人向 WAM 综述](../entities/paper-rcl-wam-robot-learning-control-survey.md) 与 [具身智能之心中文导读（2026-09-25）](../../sources/blogs/wechat_embodied_heart_rcl_wam_survey_2026-09-25.md) 把典型工程路径收成 **三类数据 × 预训练 → 后训练**：

| 数据层 | 监督侧重 | 典型用途 |
|--------|----------|----------|
| 互联网 / 第三视角视频 | 画面时序自监督 | 物体运动、接触后果（无机器人标签） |
| 第一视角人类演示 | 手物交互；可选姿态估计 | 意图与相对运动先验（EgoScale 类） |
| 具身轨迹 | 观测–动作–结果配对 | 动作接地、闭环微调与 RL |

**预训练** 先学时空变化与（潜在）动作表征，并用前向/逆动力学或联合生成把「预期变化」与「控制信号」绑在一起。**后训练** 再适配目标机器人（策略微调）、用世界模型增广轨迹/外观，或在神经仿真里 RL——收益需 **真机反馈** 校验，避免策略 exploit 过于乐观的世界 rollouts。

相对 **纯 VLA 扩展**，文内对照 **[π0.5](../methods/pi07-policy.md)**（语义 + 子任务链 + 连续动作专家）与 **EgoScale**（人类视频动作提取 → 人机对齐）：二者分别放大 **任务语义** 与 **人类动作规模**，但仍受 **动作/子任务标注成本** 与 **VLM 预训练目标偏语义** 制约——这正是 WAM 用 **视频预测任务** 先积累运动经验、再用具身数据对齐的动机。

```mermaid
flowchart LR
  V["action-free 视频"] --> PT["预训练：时空 + 动作表征"]
  H["人类 ego 视频"] --> PT
  PT --> FT["后训练：微调 / 增广 / 神经仿真 RL"]
  E["具身轨迹"] --> FT
  FT --> R["真机闭环校验"]
```

### Ego-video spectral guidance

[WING（arXiv:2610.03607）](../entities/paper-wing-world-action-spectral-guidance.md) 展示了一条由人类第一人称视频迁移到机器人 WAM 的路线：先通过运动路由与 teacher–student 蒸馏降低潜动作对观察者相机运动的敏感性，再用 DCT 低频系数作为动作生成条件。其关键判断是跨具身可迁移结构未必等于逐帧相同的完整动作序列；人机节奏不一致时，可把慢变化潜结构当辅助引导，同时仍由机器人示范监督可执行动作。论文报告了仿真与四项双臂真机任务，但代码目前待发布。

### Cascaded WAM

`future plan → action`：先由世界路径产生 **未来表征**（像素/视频、流、深度、潜向量、token 等），再由动作模块 **以该未来为条件** 解码控制。

- **工程直觉**：模块清晰，便于分别迭代世界模型与策略头。
- **主要张力**：两阶段 **信息瓶颈与对齐**——未来计划是否保留 **动作可恢复** 的足够信息。

**文献实例（Cascaded + 显式解耦预训练）**：[DeFI](../methods/defi-decoupled-dynamics-vla.md) 将 **GFDM（视频生成式前向动力学）** 与 **GIDM（自监督逆动力学潜动作）** 在 **不同数据源与目标** 上独立预训练，再在下游用扩散适配器耦合；论文强调弱化逆向模块（如 VPP）会成为整条链路的瓶颈（arXiv:2604.16391）。

**文献实例（Cascaded + 驾驶测试时自适应想象）**：[RISE（酷哇）](../entities/paper-rise-adaptive-imagination-wam.md) 在 Encoder–Predictor–Planner 上插 **Roll/Stop Scheduler**：用 Future Planning Gain 对代价逐步决定是否再滚 latent，而不是全局固定 \(H\)；NAVSIM v1 PDMS **91.5** / v2 EPDMS **90.8**，平均 2.40 步。配套 CounterDrive 反事实集。**不是** OpenDriveLab 同名操作 RISE（arXiv:2602.11075）。

**文献实例（Cascaded + 行为轨迹闭环数据增广）**：[BehaviorWorldGen](../entities/paper-behaviorworldgen.md) 把 **BehaviorFlow**（meta-action 交通流）放在 **轨迹层**，world simulator 只负责 **渲染观测**；合成 **interaction-aware** 轨迹–像素对 refine VLA / E2E 规划器。DiffusionDrive 在 NAVSIM **低 PDMS 分桶** 增益远大于 aggregate（`[0,0.15)` **0→34.8**），说明闭环价值在 **周车行为可信** 而非 ego 像素 alone。

### Joint WAM

`future + action`：在 **共享骨干** 下联合预测未来与动作（自回归统一词表、扩散/流匹配单引擎或多引擎等）。

- **工程直觉**：耦合更紧，可能更利于 **一致性** 目标。
- **主要张力**：**推理延迟**、训练目标设计、以及在多模态物理量（力触觉、形变）上的扩展。

**文献实例（稀疏几何未来监督 · 高效操作）**：[SkeleWAM](../entities/paper-skelewam-efficient-manipulation.md) 将当前 RGB-D / 本体状态编码为机器人关键点 + 物体中心/交互点构成的稀疏 3D 骨架，训练时联合 flow-matching 动作与未来骨架，推理时去掉未来分支并由 MAC 选取动作候选 medoid；LIBERO-Plus **85.9%**，ARX R5 五项真机任务平均 **89%**，但布局扰动为 **66.6%**（arXiv:2610.02120，北京大学）。

**文献实例（Joint + 驾驶多假设对）**：[MM-Future](../entities/paper-mm-future.md)（arXiv:2609.20377）在 **modality-aware flow** 里并行 **M 组 scene–action 假设** 双向共演化，用 **MM-Tokens** 降多视角 rollout 成本，并以 **future-conditioned scorer** 在配对未来上选轨；NAVSIM **94.0 PDMS / 91.5 EPDMS**，零样本 HUGSIM **32.3 HD-Score**；截至入库日 **代码待发布**。

```mermaid
flowchart TB
  subgraph cascaded["Cascaded WAM"]
    o1["(o, l)"] --> WM1["future plan"]
    WM1 --> A1["action decode"]
  end
  subgraph joint["Joint WAM"]
    o2["(o, l)"] --> J["shared model"]
    J --> F2["future"]
    J --> A2["action"]
  end
```

## 实例库（按「未来预测拿来干什么」分组）

- [AR-WAM（视觉框 + 原子动作 token）](../entities/paper-ar-wam.md) — 将 Agent 的目标空间接地与原子技能作为低层条件，冻结 DINOv3/共享 Transformer 联合预测 action chunk 与视觉、语义潜前瞻；RoboTwin 2.0 clean/random 87.2%/84.2%，真机 71.7%，外部 Agent 负责长程记忆及失败重定位。与语言条件 VLA 对照时，须看同数据消融（文本 74.2% vs 视觉框 87.2%）。


以下 36 条实例横跨 Cascaded / Joint 两族，但绝大多数是 Joint，按架构分组读起来重复度很高。这里改按上文 RCL 强调的 **control utility** 视角编排：**未来预测最终被拿去做什么**。分组是本页的阅读编排，不是综述原文的 taxonomy；每条的架构归属以其自身标注为准。

### 未来表征做什么：像素之外的结构化未来

同一句「预测未来」，监督对象差别很大——这一组的共同问题是：把未来换成什么，动作才更好学。

**文献实例（运动对齐潜动力学 · 人视频）**：[LD4WAM](../entities/paper-ld4wam.md) 在冻结 DINOv3 空间用 **语义重建 + Delta EE** 学跨本体 \(z\)，再以 Wan2.2 MoT 的 learnable queries 从生成未来蒸馏该码并条件动作专家；RoboTwin **93.4%**、夹爪+灵巧手真机均 **70.5%**；**确认未开源**（arXiv:2608.22403）。与 EgoWAM「换世界目标」不同，这里要求表征能回归真实末端增量。

**文献实例（语义 foresight / 轨迹场 alignment）**：[SG-WAM（语义引导）](../entities/paper-sg-wam-semantic-guidance.md) 用 VLM 出 text-grounded 与 spatial-aware 前瞻注入视频专家（LIBERO 98.7%，项目页 404）；[4D-WAM](../entities/paper-4d-wam.md) 用轨迹场 motion/destination alignment 后训练 FastWAM / Lingbot-VA（LIBERO-Plus +8.8 pp，仓已开源）。二者都把「好看的未来」改成「对动作有用的未来」。**SG-WAM 与 Self-Guided SG-WAM（arXiv:2608.01397）不是同一篇。**

**文献实例（beyond-RGB 结构化未来 · FastWAM 系）**：[DreamWAM](../entities/paper-dreamwam.md) 在 **VideoDiT–ActionDiT** 上把未来从「仅 RGB」扩成 **appearance / motion / geometry / semantics**：RGB+RAFT flow **联合 latent 去噪**，DA3 depth 与 DINOv2 经 **gated residual** 注入；**推理关闭 beyond-RGB 分支**，部署仍 RGB-only。相对 matched Fast-WAM-Joint：LIBERO **98.00→98.90**、LIBERO-Plus **69.16→75.47**、真机视觉扰动 **55.6→74.4**；代码与 HF 权重已开源（arXiv:2608.04996，HUST / 地瓜 / 武大 / 地平线）。

**文献实例（分层触觉候选预报 · 接触丰富操作）**：[HiTac-WAM](../entities/paper-hitac-wam.md) 对每个候选 action chunk 预报 **contact→deformation→slip** 层次触觉未来，**排序选优 + 执行期预报验证重规划**；三任务真机 **31.1%→72.2%**（arXiv:2608.19574，中科院自动化所 / ImprintX；**未开源**）。与 [VT-WAM](../entities/paper-vt-wam-visuotactile-contact-rich.md) 联合出动作路线对照。

**文献实例（多流算力柔性 · RGB/DINO/pointmap）**：[Flex-π](../entities/paper-flex-pi.md) 以冻结 Wan VAE **共享编码 RGB 与 3D pointmap**（重建 PSNR 31.1 dB），并联合 DINOv3 语义流；MoT + 流 dropout / cross-modality forcing 使 **单 checkpoint** 覆盖 **56** 种流组合（分别报告编译 action-only ~60 ms 与 TensorRT joint ~193 ms，配置不同，非同一端到端对照）。真机双臂 YAM 相对最强基线最高约 **2–7×**；v3 修正 prompt 后 LIBERO-Plus 两模式均为 88.6%，与未重跑文献值须分开；代码、权重与数据已公开（arXiv:2608.10860，UW / AI2）。

### 推理期还滚不滚未来：延迟与部署成本

训练时联合，部署时未必要真去噪一段视频。这一组给的是「保留监督、砍掉推理开销」的几种做法。

**文献实例（regret-aware 原生 CEDC · 4B 部署导向）**：[Kairos](../entities/paper-kairos-native-world-model-stack.md) 以 **Video DiT + Action DiT（MoT）** 联合 flow matching，**Stage I–II 仅训 VideoDiT、Stage III 联合 ActionDiT**；推理支持 **action-only**（不滚未来视频）与 **Kairos-joint**（联合去噪，LIBERO-Plus **89.0→90.8**）。v3 用 **control-sufficient state / \(\operatorname{Reg}_H\)** 框定目标；原生 **CEDC** 与 **仅训 ActionDiT** 消融（**−23.2** LIBERO-Plus）强调世界生成监督是控制相关表征的必要来源；代码/权重见 [kairos-agi/kairos](https://github.com/kairos-agi/kairos) 与 HF **Kairos3.1**（arXiv:2606.16533，Kairos Team / Ace Robotics）。

**文献实例（免视频 rollout 的未来 cache · FastWAM 系）**：[Rift](../entities/paper-rift-wam.md) 用闭环干预证明动作专家读的是 **位置绑定的未来 K/V**，一份 final-clean cache 几乎等于迭代去噪轨迹（Joint ADE **1.9 cm**）。再用 **anticipation token 一次 prefill** 写出该 cache，测试期不滚视频、不跑 VAE。LIBERO **98.8% / 247.9 ms**（约 **1.1×** current-only）；RoboTwin **92.9/92.6**。截至 2026-08-14 **未开源**（arXiv:2608.11521，ANU）。

[潜在动作模型](./latent-action.md)区分以潜动作作为预训练代理标签、作为预测世界的条件，以及把它解码为机器人真动作。三种用途不是同一部署接口。

**文献实例（潜动作作测试时未来意图 · Fast vs Joint 对照）**：[LAWA](../entities/paper-lawa.md) 把未来想象从像素搬进 **时序 latent action**：训练三联视频/潜动作/动作专家，推理丢掉未来视频分支。matched Fast-WAM 少样本明显更弱；LAWA 在 RoboCasa few-shot **65.6%** / full **80.8%**，相对 Joint 延迟 **−42.9%**（338 vs 593 ms），但 **没有 ego 预训练时仍落后 Joint**。项目页 Code coming soon（arXiv:2608.24882）。与 Rift「一次写未来 K/V」、Being-H0.7「训练-only 后验」对照：LAWA 在测试时仍显式去噪一条紧凑意图序列。

**文献实例（latent foresight 查询冻结生成器 · 部署纯 VLA）**：[InternVLA-A1.5](../entities/paper-internvla-a15-unified-vla.md) 在 **Qwen3.5-2B MoT** 上持续 **VQA/子任务** 共训，用 **50 个 foresight token** 读出紧凑潜码条件化 **冻结 WAN2.2-5B**，以 video flow loss **蒸馏动力学先验** 至 unified expert，再以 **flow matching** 输出连续 action chunk；**推理丢弃视频分支**（~0.1s/步），在 LIBERO-Plus / DOMINO 零样本与真机 **组合指令 OOD** 上报告最强组合泛化（arXiv:2607.04988，上海 AI Lab Physical Intelligence Team）。

**文献实例（VLWA · 双动作对齐 · 人视频主缩放轴）**：[JoyAI-RA 0.5](../entities/paper-joyai-ra-05.md) 以 **VLM ∥ LAC-WM late-fuse → Flow Action Expert** 构成 VLWA：多视角 **LAM** 推断 latent action 条件化世界模型（隐式对齐），可靠人/机轨迹映射进 **130-D** 规范槽与相机系 chunk-relative EE（显式对齐）；部署时 LAC-WM **只抽第一帧特征、不滚像素**。在 AgiBot G1 真机上 seen **92.0** / unseen **75.5**，且人视频缩放未见饱和（京东 Joy Future Academy，arXiv:2608.05674；**未开源**）。

### 测试时拿未来做评估与自适应

未来预测不只喂动作，也可以当评分器或在线适配信号。

**文献实例（操纵测试时仿真 · Agibot）**：[τ₀-World Model（τ0-WM）](../entities/tau0-world-model.md) 在 **Wan-2.2 级视频扩散骨干** 上 **联合** 预测未来多视角 latent 与 **action chunk**，并用 **动作条件 rollout + 任务进度轨迹** 在执行前做 **propose–evaluate–revise**；异构 **~2.73 万小时** 数据通过 **模态掩码** 分监督（人视频不伪标机器人动作）。

**文献实例（部署期人视频 TTT steering · LDA 底座）**：[WAM-TTT](../entities/paper-wam-ttt-human-video-test-time-steering.md) 在 **冻结 LDA-1B WAM** 的 **video expert** 外挂 **Spatial-TTT fast-weight 分支**：**meta-training** 用 **2286 对** 相位同步人–机示教 + **KV 记忆重建** 对齐人 Key/Value 与机器人 Query；**部署** 仅用 **无标注 egocentric 人视频** 做 **自监督视频预测 TTT** 写入记忆即可 **steer** 新任务，无需机器人动作或全模型微调。在 **G1 + Galbot 双臂** **9 项真机** **New 家庭 OOD** 上平均 **46.2%** progress，显著优于同人视频的 **WAM-ICL（7.1%）** 与同骨干 **LDA（32.5%）**（PKU / Galbot 等，arXiv:2607.06988）。

### 训练配方与缩放：人视频、课程与预对齐

数据从哪来、按什么顺序喂、失败轨迹怎么用，是这一组的主轴；几条产业结论彼此并不一致，注意对照阅读。

**文献实例（Cascaded 人形 latent WAM）**：[Being-M0.7](../entities/paper-being-m07-humanoid-latent-wam.md) 的新版（arXiv:2610.11283，2026-10-08）使用人视频–motion 混合预训练、机器人中训练和冻结 prior 的门控动作后训练。部署关闭显式 motion 预测，缓存未来视觉 hidden states；当前图像与本体状态另送专家。SIMPLE 合计 128/180；三项真机合计 13/15，与 GR00T-N1.6 并列。5 Hz 是预测帧间距，专家查询约 1.67 Hz，命令执行为 50 Hz；旧报告 7/15 不沿用为当前结论。

**产业实例（脑 + 学习式全身控制器 · MoT WAM · 闭源）**：[Δ₀](../entities/delta-0-humanoid-foundation-model.md)（Delta Intelligence，2026-09 博客）把 **潜空间 world–action MoT**（vision-language / DINO 未来视觉 / 全身 motion 四模式训练）与 **69-DoF delta-action whole-body controller** 作为 **同尺度 co-design**；**>1 万 h** 配对 egocentric 人数据预训练 brain，**real-to-sim-to-real** 重建场景做 checkpoint 对比，真机 **value + HIL** RL 报告洗碗机 OOD **4/20→13/20**；**无公开代码/论文**——与 M0.7 对照时读 **「controller 为一等公民 + 跨 embodiment 180 维动作空间」** 差异，勿把 leaderboard 基线代码当成 Δ₀ 发布物。

**文献实例（野外 egocentric 人数据协同训练 · 可替换世界目标）**：[EgoWAM](../entities/paper-egowam-egocentric-human-wam-co-training.md) 在 **HPT** 上 **固定骨干、flow-matching 动作头与三源数据混合**（机器人遥操作 + 域内人 + [EgoVerse](../entities/paper-egoverse.md) 野外人），**仅替换世界预测目标**（Pixel / DINO / 3D motion flow），系统检验 **WAM 动力学监督** 能否把 **具身差距** 下常失效的 **BC 人–机共训** 转为可扩展增益：**DINO** 在 OOD 物体/场景上最高约 **4×** 泛化，**3D flow** 域内 **+20–30%**；未对齐人数据时 **BC 可跌至 robot-only 以下** 而 **3D Flow** 仍鲁棒（Georgia Tech RL²，[项目页](https://gatech-rl2.github.io/egowam.github.io/)）。

**文献实例（失败感知因果训练 · act-then-imagine）**：[FACT](../entities/paper-fact.md) 用共享因果扩散 Transformer **先去噪动作、再以干净动作条件化** 未来视频与任务进度；失败 rollout **掩码动作模仿、保留后果与下调进度**，降低 success-biased future hallucination，并可选 value best-of-N。RoboTwin 含失败共训 **87.5%**；真机 seen **89%**（+scoring **92%**）；代码与 HF 权重已开源（arXiv:2608.10232，UCSD）。

**产业实例（百万小时人视频跨具身缩放 · 闭源）**：[Dyna-2](../entities/dyna-2.md)（Dyna Robotics，2026-08）在 **≥1M h** egocentric 人视频上预训练 MoT–DiT WAM（预训练 **零** 机器人数据），报告人 held-out 与 **人→机零样本** 离线幂律，并消融主张 **video co-training** 是跨具身缩放必要条件；推理可保持 reactive（动作塔不吃预测未来视频）。后训练少量机端数据上双臂 / 灵巧手 / 半人形；**未开源**——作缩放律与目标设计参照，不作可复现基线。

**产业实例（动作优先全因果 AR · 闭源）**：[Riemann-1.0](../entities/paper-riemann-1.md)（黎曼动力 / 昆仑万维，2026-07）把交互写成 \(p(a_t\mid z_{<t},s_{<t},a_{<t})\,p(z_t\mid z_{<t},s_{<t},a_{\le t})\)：先出 action chunk 再条件化未来视觉 latent，同一 DiT 兼任策略与世界仿真。三阶段课程（LAM 伪动作 λ=0.1 → 3D 手/UMI/机 λ=0.5 → 机器人-only λ=0.9）吃 **232K+ h** 异构数据；RoboCasa365 **62.6%**（相对 [ABot-M0.5](../entities/paper-abot-m05-mobile-manipulation-wam.md) +8.4）、天机 Marvin 真机均 **85.0% SR**；**确认未开源**。与 Dyna-2 对照：人视频在这里是 **对齐原料**，不是「预训练零机器人」缩放律。

**产业实例（分模块从零预训练 · KASO · 万小时缩放 · 闭源）**：[GE-Act 2.0](../entities/paper-ge-act-2.md)（Genie Envisioner Act 2.0，arXiv:2609.05588，AgiBot）以 **CoAE（24 tokens/帧）+ 单步 SVP MeanFlow + IDM** 在操作数据上 **从零预训练**（SVP **39k h** / IDM **32k h**），再用 **KASO** 筛动作相容的视觉未来做联合训练；共训 **300→30,000 h** 零样本 OOD 均值 **G1-OP 44.1% / G2-90D 31.1%**（后者占共训 <2% 仍 **+17.7 pt**）；RTX 5090 **104 ms / 52 步 @ 30 Hz**；**代码待发布**。

**产业实例（WAM + simulator 合一 · 异构经验 + recovery 自改进 · 闭源）**：[XPACE](../entities/paper-xpace.md)（XPENG Robotics，arXiv:2609.17372）用 **共享 causal Video Transformer** 同时担任 **world action model**（联合预测 16-step action chunk 与未来视频）与 **world simulator**（skeleton + camera pose 条件视觉）；**~5000h** 数据分 L1 无动作视频 / L2 人动作 / L3 bridge / L4 IRON teleop，失败–恢复集 **只训 simulator**。Stage I 无动作视频适配 → Stage II flow-matching 粗到细 human→robot → Stage III 分叉：**SGF** 适配 simulator 合成 deviation–recovery，policy 以 **8% 合成 recovery** 微调。IRON 真机三任务平均成功率 **68.3%**（DreamZero 40.0% / GR00T 6.7%），recovery 后 **86.7%**；叠碗等 **robot demo 缺失** 任务仍可从 human/bridge 迁移；**确认未开源**（项目页仅链 xpeng-robotics 组织）。

**文献实例（三阶段动作–动力学–语言预对齐 · Astribot S1 22 任务）**：[Lumo-2](../entities/lumo-2.md) 以 **Qwen3.5-4B** 联合建模 **潜空间世界动力学 φ** 与 **VQ 动作 chunk**，经 **Stage1 动力学↔动作、Stage2 视觉–语言语义、Stage3 VLWA 共训** 缓解「重建好但不好控」；推理用 **BAR 块解码 2.71×** 加速与历史动作记忆；在 **22 项** 真机挑战任务上全面超 **π₀.₅/Fast-WAM**，并展示 VisionPro / egocentric 人视频 **无专用迁移** 的共训增益（arXiv:2607.11270）。系统部署语境见同团队 [Philia](../entities/philia.md) agent 运行时。

### 任务域实例：导航 / 移动操作 / 人形 loco-manip

同一范式换到不同本体与任务域后，压力点从「画得像」转到「长程协调与 sim2real」。

**文献实例（潜自回归闭环 · 空中 VLN）**：[WorldVLN](../entities/paper-worldvln-aerial-vln-wam.md) 在 **无人机 VLN** 上将 **预训练视频潜自回归骨干** 用于 **短视界世界转移预测**，经解码器输出 **waypoint 段**，执行后把新观测写回上下文；Stage 2 使用作者所称首个面向 **自回归 WAM** 的 **Action-aware GRPO**（arXiv:2605.15964）。与 Pelican 的扩散联合去噪不同，WorldVLN 强调 **因果 observe–act–update** 与 **导航后果优化**，而非整段双向 clip 生成。

**文献实例（双 DiT 联合训练 · VAM）**：[DiT4DiT](../entities/paper-dit4dit-video-action-model.md) 以 **Cosmos-Predict2.5 Video DiT** 与 **Action DiT** **端到端 dual flow-matching** 联合优化，用 **固定 flow 步隐状态** 条件动作；§3 验证视频生成相对 Grounding/FLARE 的 **~10× 样本效率**；LIBERO **98.6%**、G1 真机桌面与全身 loco-manip（arXiv:2603.10448，Mondo Robotics / HKUST，[开源](https://github.com/Mondo-Robotics/DiT4DiT)）。

**文献实例（双 DiT 实时闭环 · 人形 loco-manip）**：[MotionWAM](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md) 以 **Cosmos-Predict2.5 系 Video DiT** 在 **固定 flow 步单次前向** 的隐状态条件 **Motion DiT**，在 **SONIC 统一全身 motion token** 上联合预测行走、躯干、身高、足端交互与双手操作；三阶段 **egocentric 视频 → 跨具身动作 → 全身遥操作** 微调，在 **宇树 G1** 九项真机任务上相对同演示微调的 VLA 基线 **整体成功率 +32% 绝对值**，并报告 **任务驱动足部行为**（arXiv:2606.09215，Mondo Robotics / HKUST）。

**文献实例（混合路由与动作模式）**：[WE-Dream](../entities/paper-we-dream.md) 用人类视频潜动作预训练；训练保留视觉和动作去噪，部署只对动作去噪，仍从真实视觉更新缓存。

**文献实例（场景与身体联合前瞻）**：[ζ0](../entities/paper-zeta0.md) 将未来视觉特征与实测关节轨迹共同编码，以教师和执行策略的动作响应监督因果预测。与联合生成像素不同，部署时只需每个动作块一次隐变量前瞻。

**文献实例（滚动 joint denoise · replan 延迟）**：[Rolling-WAM](../entities/paper-rolling-wam.md) 在 **MoT video DiT + action Transformer** 上维护 **staggered-noise 滑动窗口**：每 replan **清 imminent action chunk**、远处 chunk **partial refine**，steady-state replan **215 ms**（RoboTwin 对照 **4.5×** Joint-WAM）；LIBERO **98.1%**、RoboTwin 2.0 **93.3%**、**G1 真机 85.0%**（arXiv:2609.30247，USC / TRI 等；**代码待发布**）。

**文献实例（UniMotion-4K motion prior · 人形 WAM）**：[WholeBodyWAM·UniMotion-4K](../entities/paper-wholebodywam-unimotion-4k.md) 从 **4.1K+ h** 异构全身 motion 预训练 **Motion Expert**，再经 **Video–Motion–Action MoT** 接地 **天工 3.0** 真机 loco-manipulation；与同名 [WBC 接地版 WholeBodyWAM](../entities/paper-wholebodywam.md)（arXiv:2609.16644）为 **不同论文**（arXiv:2609.18197）。

**文献实例（72-D 身–手 partial label · PICO mid-training · 人形 WAM）**：[WB-WAM](../entities/paper-wb-wam.md)（arXiv:2609.34199，清华 IIIS / MARS Lab 等）在 **生成式 video 预训练** 中注入 **body/root/Wuji 72-D 物理动作**，从 **1880.2 h** 九源 **部分通道标注** 联合训练 video–action expert，再经 **任务对齐 PICO 22 h** 与 **SONIC 真机 3.37 h** 适配；[HumanoidArena](../entities/paper-humanoidarena.md) **81.9%**、真机五任务 **84.0%**（相对 OpenWAM **80.0%**）；对齐 mid-training 可用 **30 ep/任务** 机端数据超 **100 ep** 直接适配（**73.8% vs 65.0%**）；**代码待发布**（2026-09-30）。

**文献实例（潜空间 foresight · 人形并发家务 loco-manip）**：[ω-0](../entities/paper-omega-0.md) 用 **紧凑未来观测 embedding**（非像素视频重建）耦合 **扩散全身动作 latent**，经 **SONIC** 在 G1 上执行擦桌/拖地/洗衣等 **manipulate-while-moving**；配套 **ω-HOME**（40h+）；11 任务 Omni **SR 81.8% / Progress 90.3%**，显著高于 ψ-0 / DiT4DiT / Fast-WAM 等同协议基线（arXiv:2608.06375，NTU / PKU / BAAI / HKUST-GZ；代码、数据与预训练检查点入口已公开）。

**文献实例（移动操作三层对齐 · latent action + Dream Forcing）**：[ABot-M0.5](../entities/paper-abot-m05-mobile-manipulation-wam.md) 以 **Wan2.2** 视频骨干建立 **Video → 帧级 latent action → 可执行动作** 级联，用 **双层 D-MoT** 解耦 **移动/操作** 子空间，并以 **Dream Forcing** 在 **自生成视频 latent** 上训练逆动力学以对齐自回归 rollout；在 **RoboCasa365**（+Condensed Memory **46.6%**）、**RoboTwin 2.0**（**94.1%**）、**LIBERO-Plus 零样本 WAM 对照**（**83.4%**）与真机长程任务上报告领先表现（arXiv:2607.00678，AMAP CV Lab / 阿里巴巴）。

**文献实例（目标条件视觉导航 · Cosmos latent canvas）**：[NavWAM](../entities/paper-navwam-goal-conditioned-visual-navigation-wam.md) 在 **Cosmos Predict 2（2B）** 上构建 **九帧共享 latent 序列**（条件：state / goal image / 当前 egocentric；预测：action chunk / future state / 两帧未来观测 / goal-progress value），以 **policy / world-model / value 三模式** 联合训练；推理 **policy 模式单次扩散** 直接输出 action chunk，**无需 CEM**，在 **go stanford image-goal** 与 **Diablo 真机 24 episode** 上优于 **NWM+CEM** 与 **OmniVLA**（arXiv:2606.13494，东京大学 / NII / ATR）。

**文献实例（腿足移动操作因子分解 · FastWAM 系）**：[DECOWAM](../entities/paper-decowam.md) 在冻结适配 **FastWAM** 后仅训 **25.95M** 参数，用 **base/arm GRL 分离**、**future bottleneck** 与 **base-velocity ego-motion 条件** 联合预测未来 RGB 与 **48×14** 全身 chunk；配套 **ARMDOG** 四足+臂真机数据，79 次闭环 **全身协调** 领先（arXiv:2608.20114，清华 / 上海 AI Lab / 哈工大 / 云深处；**未开源**）。

### 平台、产品线与开源栈

可直接上手或可持续追踪迭代的实现；开源状态差异很大，选型前先看这一列。

**文献实例（显式推理枢纽）**：[Pelican-Unified 1.0](../methods/pelican-unified-1.md) 用 VLM 产生可监督 CoT 并把末态投影为稠密 **\(z\)**，再以 **同一扩散去噪** 联合解码未来视频与动作，使语言 / 视频 / 动作损失回传至共享表示——可视作在 Joint WAM 思路上显式插入 **语言推理状态** 的工程化版本（细节与数字以 arXiv:2605.15153 为准）。

**开源实例（Wan MoT 三专家 · Dexmal）**：[Dexmal DW05（OpenDW）](../entities/dexmal-dw05.md) 在 **Wan 骨干 + MoT** 上分出 **video / action / value** 专家，联合 **未来视频、32D 动作与状态–价值**；发布 **DW05-Base** 与 **RoboTwin 2.0 SFT** 权重及 **RobotWin-style JSONL** 训练/推理栈（2026-07 GitHub + Hugging Face）。

**开源实例（宇树官方 · Z1/G1 真机）**：[UnifoLM-WMA-0](../entities/unifolm-world-model-action.md) 以 **视频生成世界模型 + 动作头** 实现 **决策模式**（server–client 真机部署）与 **交互仿真模式**（动作条件未来视频）；**Training / Inference / Checkpoints / Deployment** 全开源，权重 `Base`（Open-X）与 `Dual`（五个 Unitree HF 集），配套 LeRobot v2.1 数据管线与 `unitree_deploy/`（2025-09 GitHub + HF）。

**路线图实例（生数 GWM · L3 闭环）**：[GWM First-Principles](../entities/paper-gwm-first-principles.md) 定义理解–想象–行动分级与 D1–D5 数据金字塔；[Motubrain](../entities/paper-motubrain.md) / [Motus2](../entities/paper-motus2.md) 为 L3 产品/论文实例，[WAM 实时异步](../entities/paper-wam-realtime-async.md) 补部署层 RTC 实证（手稿无 arXiv；Motus2 截至入库日未开源）。

**平台实例（全模态单栈 · NVIDIA）**：[Cosmos 3](../entities/cosmos-3.md) 在 **MoT** 内用 **Generator** 同时暴露 **policy、forward dynamics、inverse dynamics**，用 **Reasoner** 做具身 CoT 与 2D 轨迹规划，并支持 **Reasoning + Generation**（先文本轨迹再视频再生）；与 Cascaded「先完整视频计划再解码动作」相比，更强调 **同一 checkpoint 多任务 I/O 配置** 与 **开源 serving 栈**（arXiv:2606.02800）。代际与和 [Newton](../entities/newton-physics.md) 的分工见 [NVIDIA Cosmos](../entities/nvidia-cosmos.md)。

**文献实例（语义/像素分层记忆 · 多模态可控接口）**：[WorldScape Policy 2.0](../entities/paper-worldscape-policy-2.md) 把「历史」拆成两条互不混用的通路——**VLM 分支** 维护 **长短期事件记忆**（global-history / local-active / event-boundary 三视图 + 紧凑全历史 bank，按 \(1-\cos\) 语义变化自动选边界，无需在线标注），检索后经**逐 token 门控**融合进 4 个隐式规划 token；**causal DiT 分支** 只留近 **4 个 chunk** 干净 VAE latent 作视觉 prefill，目标图/演示视频则作 **rollout 全程持久前缀**。训练用 **semantic forcing**（T5 事件字幕做 stop-grad 语义靶，\(\lambda_s=0.001\)）把 `fine` 模式的显式语义搬进 `auto` 模式隐通路。配套 **ManipEvent-5M**（4.89M 事件段 / 744K episode / 512M 帧）做事件级预训练。RoboTwin 2.0 标准榜 **94.3%**（已饱和，对同档仅 +0.2~+0.7），但 **v3 C2R 63.3%**（clean-only 训练，clean/randomized 均值；Fast-WAM 39.9%，本文 randomized 单项 41.58%）与真机视觉提示任务（叠积木目标图/演示视频 **60%/70%** vs \(\pi_{0.5}\) 10%/20%）差距显著；消融显示记忆三件套的增益主要落在 randomized（**+11.84**）多于 clean（+6.18）。代码与预训/后训检查点已公开（2026-11-13 核对；arXiv:2607.18840，Manifold AI / 清华 / 上交）。

**文献实例（生数产品线 · L2 实时交互）**：[Vidu S2](../entities/paper-vidu-s2.md)（arXiv:2609.11638）分 **S2-Avatar**（720p、Self-Replay Forcing）与 **S2-Editing**（流式四参考图编辑）；[Demo](https://vidu.com/vidu-stream) + API + [GitHub 文档仓](https://github.com/shengshu-ai/Vidu-S) 可用，**权重/本地推理未开源**——属 [GWM L2](../entities/paper-gwm-first-principles.md) 交互世界，非 WAM 动作输出。

**文献实例（生数产品线 · GWM 自进化）**：[Motus2](../entities/paper-motus2.md) 在 Motus 共享 video–action 上暴露 **policy / simulator / evaluator** 三接口，以 **~130K h ego 人数据金字塔**、机端 mid-training 与 **DiffusionNFT MBRL + Best-of-N** 闭环灵巧双手真机（五任务宏平均 **84%**，MBRL+Planning **75%**）；轻量 tactile expert 与 global AR 记忆在同页验证。截至 2026-09-01 **未开源**。

**文献实例（生数产品线）**：[Motubrain](../entities/paper-motubrain.md) 在 Motus 的 UniDiffuser video–action 上做三流 MoT 与真机工程，RoboTwin 2.0 报 **95.8 / 96.1**；异步 chunk 怎么切见同团队 [WAM 实时异步部署](../entities/paper-wam-realtime-async.md)（仓均为占位）。

**产品线实例（蚂蚁灵波 · Video-Action）**：[LingBot-VA](../entities/paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md)（arXiv:2601.21998）用 **MoT 共享潜空间** 交错建模视频与动作，配 **闭环 rollout**（真实观测回灌）与 **异步推理**；VA 2.0 项目页再加 semantic visual-action tokenizer、因果 DiT 与视频流 MoE（仅公开技术报告）。同公司从感知到 VLA 的全栈见 [Robbyant（蚂蚁灵波）](../entities/robbyant.md)。

### 相邻与横切：不完全算 Joint WAM 的对照

边界样本与策展地图，用来校准前面几组的归类。

**相邻（世界模型优先 + 共训动作专家 · 自变量）**：[WALL-SS](../entities/paper-wall-ss.md) 主对象是 \(p(o'\mid o,a)\) 的 **next-scale AR 世界模型**，再在已提交因果状态上共训 flow-matching 动作专家；真机 Task Progress **69.1**。它更接近 Cascaded「先世界后动作」，但共享同一因果状态，而不是先滚完整视频再 IDM。**训练推理代码待发布**。

**2026-07 动作后果横切面（策展）**：[动作后果技术地图](../overview/robot-world-models-action-consequence-technology-map.md) 将近期 WAM 按 **执行 / 修正 / 筛选** 三类接口归纳——[DSWAM](../entities/paper-dswam-dual-system-wam.md)（双系统直出动作块）、[DynaWM](../entities/paper-dynawm-vla-online-correction.md)（冻结 VLA + 在线流匹配修正）、[TacPAC](../entities/paper-tacpac.md)（WAM 预期触觉 KV cache + 执行期后缀修正，22%→64%）、[DreamSteer](../entities/paper-dreamsteer-vla-deployment-steering.md)（潜变量 WM 部署筛选）；接触与几何支路见 [VT-WAM](../entities/paper-vt-wam-visuotactile-contact-rich.md)、[𝒩₀-TWAM](../entities/paper-n0-twam.md)（触觉原生 Joint WAM，NeoData 规模化）、[MECo-WAM](../entities/paper-meco-wam-4d-geometry-cotraining.md)、[RynnWorld-4D](../entities/paper-rynnworld-4d-rgb-depth-flow.md)、[4D-WAM](../entities/paper-4d-wam.md)。

## 数据与评测（概念层归纳）

- **数据**：高对齐机器人轨迹、便携人类示教、仿真特权信号、互联网/自我中心视频——关键是 **混合比例与监督对齐**，而非单一来源堆量。类目级的五层数据生态与「WAM 如何消费 action-free / action-labeled 两层数据」的横切分析见 [具身数据金字塔综述](../entities/paper-data-pyramid-embodied-manipulation.md)。
- **评测**：需同时看 **世界侧**（保真、物理常识、动作可推断性）与 **策略侧**（任务成功率、长程、sim2real、形态相关基准）；避免只用视觉逼真度或只用任务成功率 **单侧代理** 评价 WAM。

## 工程实践

- **选型：** 对延迟敏感的真机闭环，隐式 Cascaded（只预测隐特征）或在推理期去掉未来预测头的 Joint 方案更现实；需要可视化、可审计的未来想象时才付像素生成的代价（综述 §4.1.2、§7）。
- **数据配比：** 以遥操作 / UMI 式成对数据做动作接地，用仿真补规模，用人类与第一视角视频补动力学先验；最优混合比例目前缺乏原则（综述 §5、§7）。
- **评测：** 世界建模（视觉保真、物理常识、动作可推断性）与策略成功率目前分开报告；做对比时应同时给出两侧，并留意 PSNR / FVD 高不代表物理正确（综述 §6、§7）。
- **部署（推断）：** 把世界预测放在执行前做约束或不确定性检查，可作为安全层；综述仅将其列为开放方向，尚无成熟实践。

## 局限

以下为综述 §7 归纳的开放问题：
- **架构对照缺失：** 尚无匹配规模 / 数据 / 协议下的系统对比；预测头在推理期是否必要仍不清楚。
- **模态盲区：** 预测几乎全在 RGB，触觉、接触力等接触丰富操作的关键信息不可见。
- **长程：** 预测漂移与动作误差随 rollout 累积，分层世界-动作建模尚未解决。
- **延迟：** 文中称 DreamZero 约 7Hz，仍显著低于非生成式 VLA 的 50Hz 量级。
- **评测与安全：** 缺少度量想象未来与实际动作因果一致性的联合指标；错误的想象可能引发难以中断的长动作序列。

## 常见误区

- **误区 1：带 world-model loss 的 VLA 就等于 WAM。** 若未来分支仅作辅助表示、推理路径不依赖前向预测，则更宜归类为 **VLA + 辅助目标**，而非 WAM。
- **误区 2：两阶段 pipeline（先仿真再 RL）就是 Cascaded WAM。** 若世界模块是 **外部** 可微仿真/引擎而非学习策略的一部分，边界上更接近 **经典 model-based RL / planning**，与综述定义的 WAM 不完全同构。
- **误区 3：把视频生成当世界模型就自动解决控制。** 视频级预测与 **可执行、可闭环** 的控制仍隔着 **动作可识别性、因果一致性与延迟** 等工程约束。
- **边界样本：World Action Planner。** [WAP](../entities/paper-world-action-planner.md)（arXiv:2607.27599）用 **动作条件 WM 想象 + VLM 外环优化/搜索**，并把 DP/VLA/WAM 当可选工具——更接近 **级联模型基规划**，不宜直接算作 Joint WAM 策略本体。

## 与其他页面的关系

- [小鹏 WorldGPT](../entities/project-xpeng-worldgpt.md) — 跨六类本体共享教师及端侧蒸馏设计；区分公开的多种输出、受控迁移证据与学生闭环部署。
- [WAM 纵深路线](../../roadmap/depth-wam.md) — Stage 0–5 学习路径（边界族谱 → Cascaded / Joint → 部署职责三分）
- [VLA](../methods/vla.md) — 语言条件视觉策略的主线；WAM 可视为在目标分布与训练接口上的延伸讨论。
- [Generative World Models](../methods/generative-world-models.md) — 像素/潜空间动态预测工具箱；WAM 强调 **与控制头的耦合位置**。
- [世界模型功能分类](./functional-taxonomy-world-models.md) — Renderer / Simulator / Planner；WAM 是 Planner 侧、常横跨 Simulator
- [世界模型定义与路线图](../entities/paper-sa-2607-06401-a-definition-and-roadmap-for-world-models.md) — 把 WAM 写成跨架构功能范式，不新开第四列
- [Model-Based RL](../methods/model-based-rl.md) — 经典 **模型 + 规划/策略** 分解；对照理解 Cascaded WAM 的历史渊源。
- [World Action Planner](../entities/paper-world-action-planner.md) — pose-image WM + VLM 规划；相对 E2E WAM/VLA 的模型基对照。
- [SANA-Robot](../entities/paper-sana-robot-2611-28943.md) — 有状态 WAM：短窗 KV 与全局递推混合，Memory RTC 负责异步执行相位。
- [Loco-Manipulation](../tasks/loco-manipulation.md) — 高 DoF 任务上 **长程协调** 与 **sim2real** 压力最集中，是 WAM 论文重点引用的评测语境之一。
- [视觉–语言导航（VLN）](../tasks/vision-language-navigation.md) — 语言条件空间决策；[WorldVLN](../entities/paper-worldvln-aerial-vln-wam.md) 提供 **UAV / 自回归 WAM** 实例。
- [AI Auto-Research（学术研究自动化）](./ai-auto-research.md) — 另一篇 **领域综述 + Awesome 列表** 维护范式（学术全生命周期 vs 具身 WAM）。

## 参考来源

- [Sparse-WAM 论文摘录](../../sources/papers/sparse_wam_arxiv_2609_38984.md) — 动作相关稀疏想象与同后端计时
- [ForceWAM 论文摘录](../../sources/papers/forcewam_arxiv_2610_18852.md) — 力矩未来预测 + play 数据 IDM

- [sources/papers/world_action_models_survey_2605.md](../../sources/papers/world_action_models_survey_2605.md)
- [sources/papers/world_model_definition_roadmap_arxiv_2607_06401.md](../../sources/papers/world_model_definition_roadmap_arxiv_2607_06401.md) — WAM 不是第四架构列
- [sources/blogs/worldlabs_functional_taxonomy_world_models.md](../../sources/blogs/worldlabs_functional_taxonomy_world_models.md) — Planner 功能格
- [sources/papers/world_action_planner_arxiv_2607_27599.md](../../sources/papers/world_action_planner_arxiv_2607_27599.md)
- [sources/papers/rise_adaptive_imagination_arxiv_2608_20430.md](../../sources/papers/rise_adaptive_imagination_arxiv_2608_20430.md) — 驾驶 WAM 自适应 Roll/Stop（酷哇 RISE；非 OpenDriveLab）
- [sources/papers/dit4dit_arxiv_2603_10448.md](../../sources/papers/dit4dit_arxiv_2603_10448.md)
- [sources/papers/motionwam_arxiv_2606_09215.md](../../sources/papers/motionwam_arxiv_2606_09215.md)
- [sources/papers/abot_m05_arxiv_2607_00678.md](../../sources/papers/abot_m05_arxiv_2607_00678.md)
- [sources/papers/navwam_arxiv_2606_13494.md](../../sources/papers/navwam_arxiv_2606_13494.md)
- [sources/papers/egowam.md](../../sources/papers/egowam.md)
- [sources/papers/ld4wam_arxiv_2608_22403.md](../../sources/papers/ld4wam_arxiv_2608_22403.md) — 跨本体运动对齐潜动力学 WAM
- [sources/papers/dreammimic_arxiv_2608_22278.md](../../sources/papers/dreammimic_arxiv_2608_22278.md) — RSSM 辅助视觉全身蒸馏（对照：WM≠WAM）
- [sources/papers/glancewam_arxiv_2608_23927.md](../../sources/papers/glancewam_arxiv_2608_23927.md) — 异步稀疏前瞻 WAM（48 ms）
- [sources/papers/openwam_arxiv_2609_07398.md](../../sources/papers/openwam_arxiv_2609_07398.md) — 模块化 WAM 预训练栈与 OpenWAM-α
- [sources/papers/ge_act_2_arxiv_2609_05588.md](../../sources/papers/ge_act_2_arxiv_2609_05588.md) — GE-Act 2.0 分模块 WAM 预训练与 KASO
- [sources/papers/being_m07.md](../../sources/papers/being_m07.md)
- [sources/papers/worldvln_arxiv_2605_15964.md](../../sources/papers/worldvln_arxiv_2605_15964.md)
- [sources/papers/pelican_unified_uei_arxiv_2605_15153.md](../../sources/papers/pelican_unified_uei_arxiv_2605_15153.md)
- [sources/blogs/dyna_2_million_hour_wam.md](../../sources/blogs/dyna_2_million_hour_wam.md) — Dyna-2 百万小时跨具身缩放（闭源产业）
- [sources/papers/riemann_1_0.md](../../sources/papers/riemann_1_0.md) — Riemann-1.0 全因果动作优先 WAM（闭源）
- [sources/repos/awesome-wam-openmoss.md](../../sources/repos/awesome-wam-openmoss.md)
- [sources/sites/awesome-wam-openmoss.md](../../sources/sites/awesome-wam-openmoss.md)
- [sources/repos/awesome-world-action-models-rcl.md](../../sources/repos/awesome-world-action-models-rcl.md)
- [sources/sites/awesome-world-action-models-rcl.md](../../sources/sites/awesome-world-action-models-rcl.md)
- [sources/papers/rcl_wam_robot_learning_survey.md](../../sources/papers/rcl_wam_robot_learning_survey.md) — RCL 机器人向 WAM 综述（arXiv:2609.16074）
- [具身智能之心 · WAM 训练策略导读（2026-09-25）](../../sources/blogs/wechat_embodied_heart_rcl_wam_survey_2026-09-25.md)
- [sources/repos/awesome-world-models.md](../../sources/repos/awesome-world-models.md) — Awesome World Models 全谱策展（含 WAM/VLA 分册）
- [sources/sites/rekacs2-10k.md](../../sources/sites/rekacs2-10k.md)


### 动作条件视频世界模型

- [DreamTrue：动作保真的机器人世界模型](../entities/paper-dreamtrue-action-faithful-world-model.md) — 用图像空间动作几何校准、反事实后训练和具身视频奖励改善动作—视频一致性。

## 关联页面

- [Motion World Models](../entities/paper-motion-world-models.md) — 共享骨干联合预测 RGB、像素运动和相对深度，直接利用内部特征生成动作块，不在控制时解码未来视频。

- [Φ-WAM](../entities/paper-phi-wam.md)：潜在转移条件化未来特征，保留当前观测并用预测一致性监督残差门控。

- [SpecWAM](../entities/paper-specwam.md)：动作块整段起草后，在一次教师调用中同时算纠偏与重绘；应分开计算法和推理引擎的延迟收益。

- [HOG-WAM](../entities/paper-hog-wam.md) — 以未来帧方向梯度直方图作为训练期结构监督，部署时保留动作路径。
- [Entangle](../entities/paper-entangle-2611-28732.md) — 用人类示范视频作为上下文，对照跨任务与跨上下文的世界–动作联合泛化。
- [WorldReforge](../entities/paper-worldreforge.md) — 用仿真失败轨迹校准动作条件未来预测，区分视频观感、可见点运动与动作响应。

- [UniWALM](../entities/paper-uniwalm.md) — 统一世界、动作与语言的骨干，语言作为记忆回馈

- [Action Influence Maximization](../entities/paper-aim-action-influence-maximization.md) — 动作可控性的数据侧根因与主动采集
- [EVO-WAM](../entities/paper-evo-wam.md) — 视频-动作验证驱动的世界动作模型自我改进
  - [Odyssey-3](../entities/odyssey-3.md) — 交互式视频世界模型；机器人动作执行依赖独立策略/动作解码器

分组与上文 **实例库** 一一对应，便于从某一组的问题直接跳到对应详情页。

### 先读：定位、综述与策展

先把 WAM 放回坐标系，再读下面任何一条实例。

- [世界模型功能分类（Renderer / Simulator / Planner）](./functional-taxonomy-world-models.md)
- [世界模型定义与路线图（上海人工智能实验室）](../entities/paper-sa-2607-06401-a-definition-and-roadmap-for-world-models.md)
- [VLA](../methods/vla.md)
- [Generative World Models](../methods/generative-world-models.md)
- [逆动力学模型（IDM）](./inverse-dynamics-model.md) — 「IDM 接口」一侧的动作解码机制
- [Model-Based RL](../methods/model-based-rl.md)
- [统一机器人学习综述](../entities/paper-unified-robot-learning-survey.md) — WAM 是其世界模型轴下的联合建模行
- [Visual General Intelligence 白皮书](../entities/paper-vgi-white-paper.md) — 具身闭环 + 生成世界模型作视觉计划；与 WAM「联合建模」同构的议程层坐标
- [Awesome World Models（精选集）](../entities/awesome-world-models.md) — WM/WAM/MBRL/应用域全谱索引
- [Awesome World-Action Models（RCL / MBZUAI）](../entities/paper-rcl-wam-robot-learning-control-survey.md) — 564 条 WAM 生态策展；2×2 四象限 + Reading reports
- [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) — PAPERS.md 全量逐篇 detail 节点
- [WAM 纵深路线](../../roadmap/depth-wam.md)
- [具身大模型分类学选型闭环（知识链枢纽）](../overview/hub-embodied-foundation-model.md) — WAM 对应五层闭环的世界模型推演层
- [Query：具身大模型分类学选型闭环知识链](../queries/embodied-fm-taxonomy-loop.md) — WAM 是五层选型闭环 **⑤ 世界模型推演层** 的 **联合建模** 范式（`p(o',a|o,l)` 前向预测与动作生成耦合），与生成式世界模型的「级联预演」范式并列
- [WAM / VLA / 跨本体 9 篇技术地图](../overview/wam-vla-cross-embodiment-9-papers-technology-map.md)
- [动作后果技术地图（2026-07 策展）](../overview/robot-world-models-action-consequence-technology-map.md)
- [开源可复现性 9 篇技术地图](../overview/open-source-reproducibility-9-papers-technology-map.md)

### 未来表征与多模态监督

对应实例库第一组：未来换成什么，动作才更好学。

- [4D-WAM（轨迹场 alignment）](../entities/paper-4d-wam.md) — motion + destination；LIBERO-Plus +8.8
- [SG-WAM（语义引导）](../entities/paper-sg-wam-semantic-guidance.md) — VLM foresight 注入；勿与 Self-Guided 同缩写篇合并
- [LD4WAM（运动对齐潜动力学 · 人视频 WAM）](../entities/paper-ld4wam.md) — DINOv3 语义码 + Delta EE；RoboTwin 93.4%、真机 70.5%；未开源（arXiv:2608.22403）
- [VT-WAM（视觉-触觉接触丰富 WAM）](../entities/paper-vt-wam-visuotactile-contact-rich.md)
- [ForceWAM（视频 + 力矩未来 + IDM）](../entities/paper-forcewam.md) — 示教训练 ForceWM 预测腕部视频与六轴力矩，任务 + 无任务 play 数据训练 IDM 把未来转成动作；四个真机接触任务 85–95%（arXiv:2610.18852；仓库仅 README，实现待发布）
- [𝒩₀-TWAM（NeoteAI 触觉原生 WAM）](../entities/paper-n0-twam.md)
- [EmbodiedVAE](../entities/paper-embodiedvae.md) — 操作世界模型的解耦 video VAE tokenizer（arXiv:2608.02990）
- [GIFT](../entities/paper-gift-intermediate-feature-training.md) — 把几何/可供性/目标区域监督接到 VLA 与 WAM-Fast/IDM（arXiv:2609.04193；待发布）
- [THAW-VLA](../entities/paper-thaw-vla.md) — 训练时对齐缓存 WAM 特征、部署时完全剥离 teacher；0.8B VLA LIBERO 97.9% / 32 ms（arXiv:2609.24682；GitHub+HF 已开源）
- [DualWAM](../entities/paper-dualwam.md) — 双系统 WAM 异步全局规划 + 腕部局部 refinement；16.6× critical-path speedup（arXiv:2609.24868；待发布）
- [FLUX 3 Action](../entities/flux-3-action.md) — BFL 7B WAM standalone 训练/推理 + Hub 公开权重；SO-101 LoRA 接 LeRobot（已开源）

### 推理开销与部署形态

对应实例库第二组：训练时联合、部署时怎么省。

- [Rift（免视频 rollout 的未来 cache）](../entities/paper-rift-wam.md) — anticipation token 一次写 K/V；LIBERO 98.8% / 1.1× 延迟（未开源）
- [LAWA（潜动作作未来意图）](../entities/paper-lawa.md) — 测试时去噪 latent 意图而非像素；RoboCasa 65.6/80.8%；代码待发布（arXiv:2608.24882）
- [LaWAM](../entities/paper-lawam.md) — DINOv3 潜 subgoal 条件 VLA；LIBERO 98.6%（187 ms）；LeRobot 原生；已开源（arXiv:2606.15768，CoRL 2026）
- [GlanceWAM](../entities/paper-glancewam.md) — 异步单帧前瞻，动作头 48 ms；RoboCasa 72.2% / LIBERO 99.0%；已开源（arXiv:2608.23927）
- [THAW-VLA](../entities/paper-thaw-vla.md) — 不跑 WAM 推理：离线特征蒸馏，部署图与 undistilled VLA 相同；32 ms / 1.86 GB（arXiv:2609.24682；GitHub+HF 已开源）
- [DualWAM](../entities/paper-dualwam.md) — 共享去噪轨迹上 S2 全局 / S1 腕部异步 refinement（arXiv:2609.24868）
- [FLUX 3 Action](../entities/flux-3-action.md) — 工程化 WAM 全量微调与 DROID/SO-101 部署栈（BFL；已开源）
- [WAM 实时异步部署](../entities/paper-wam-realtime-async.md) — Motubrain 平台六策略实证
- [ActEffect / Phi-WM 1.0](../entities/paper-phi-wm-acteffect.md) — 训练时受控 WM 反馈，部署一次前向（LIBERO 98.8%；确认未开源）
- [SLIM-0.5B](../entities/paper-slim-05b.md) — 动作接地预测 latent + 紧凑 MoT flow 策略（非像素 rollout）
- [INTACT](../entities/paper-intact.md) — 意图→动作无搜索 JEPA（相对 CEM 搜索的延迟对照）
- [JoyAI-RA 0.5（双动作对齐 VLWA）](../entities/paper-joyai-ra-05.md) — LAC-WM + 130-D 显式对齐；人视频缩放未见饱和（未开源）
- [WAM-TTT（人视频 · 测试时训练 steering）](../entities/paper-wam-ttt-human-video-test-time-steering.md)

### 训练配方、缩放与预训练栈

对应实例库第四组：数据从哪来、按什么顺序喂。

- [Dyna-2](../entities/dyna-2.md) — 百万小时人视频 Joint WAM 跨具身缩放（闭源）
- [Riemann-1.0](../entities/paper-riemann-1.md) — 全因果动作优先 AR WAM；RoboCasa365 62.6%、真机 85% SR（闭源）
- [GE-Act 2.0（CoAE+SVP+IDM · KASO · 30k h 缩放）](../entities/paper-ge-act-2.md) — AgiBot 零样本 OOD G1-OP 44.1% / G2-90D 31.1%；104 ms 部署；代码待发布（arXiv:2609.05588）
- [OpenWAM](../entities/paper-openwam.md) — 模块化 Infra + Study 提炼预训练三原则；OpenWAM-α LIBERO 99.3% / RoboTwin2.0-Full 93.60%；全栈已开源（arXiv:2609.07398）
- [Being-H0.7](../methods/being-h07.md)
- [Being-M0.7（人形潜空间 WAM）](../entities/paper-being-m07-humanoid-latent-wam.md)
- [EgoWAM（野外 egocentric 人数据 · WAM 协同训练）](../entities/paper-egowam-egocentric-human-wam-co-training.md)
- [Zero-WAM](../entities/paper-zero-wam.md) — 人类视频 in-context 任务规格；RoboTwin 未见 46.95%；真机放置/长程/插入 53.3/33.3/16.7%；代码待发布
- [HOST](../entities/paper-host-one-shot-human-video.md) — 自接地：先预测机器人未来观测再出动作；单视频 one-shot；代码+权重已开（arXiv:2607.20033）
- [AutodidactWAM（生成视频到机器人动作的跨模态自蒸馏）](../entities/paper-autodidactwam.md) — 从 WAM 自生成视频恢复手部伪动作，再以 DPO+SFT+DTW 微调 G1 动作侧；初始 embodiment adaptation 仍使用遥操作数据，真机结论限于小样本单任务 pilot。
- [HiFi-UMI](../entities/paper-hifi-umi.md) — UMI-only 后训练覆盖 VLA/WAM（LingBot-VA）骨干；2000 h 公开数据
- [RekaCS2-10k](../entities/rekacs2-10k-dataset.md) — 职业 CS2 ego 视频 + 逐帧键鼠/轨迹，动作条件世界模型预训练语料

### 任务域实例：导航 / 移动 / 人形 / 驾驶

对应实例库第五组：换本体与任务域后压力点在哪。

- [WorldVLN（空中 VLN · WAM）](../entities/paper-worldvln-aerial-vln-wam.md)
- [NavWAM（image-goal 视觉导航 · WAM）](../entities/paper-navwam-goal-conditioned-visual-navigation-wam.md)
- [视觉–语言导航（VLN）](../tasks/vision-language-navigation.md)
- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [MotionWAM（人形 loco-manip · 实时 WAM）](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md)
- [ω-0（潜空间 foresight · 并发家务 loco-manip）](../entities/paper-omega-0.md)
- [ABot-M0.5（移动操作 · latent action + Dream Forcing）](../entities/paper-abot-m05-mobile-manipulation-wam.md)
- [DiT4DiT（双 DiT 联合 VAM）](../entities/paper-dit4dit-video-action-model.md)
- [RISE（酷哇 · 驾驶 WAM 自适应想象）](../entities/paper-rise-adaptive-imagination-wam.md) — 测试时 Roll/Stop；勿与 OpenDriveLab 同名 RISE 混淆
- [X-Foresight](../entities/paper-x-foresight.md) — 驾驶域 Joint：chunk-wise 世界因果 + 动作同训（小鹏；未开源）
- [X-Mind](../entities/paper-x-mind.md) — 驾驶域 Visual CoT：PWM 内化为压缩 sketch（小鹏；未开源）

### 平台、产品线与开源实现

对应实例库第六组：能上手或可持续追踪的栈。

- [Pelican-Unified 1.0（UEI）](../methods/pelican-unified-1.md)
- [Dexmal DW05（OpenDW）](../entities/dexmal-dw05.md)
- [τ₀-World Model（τ0-WM）](../entities/tau0-world-model.md)
- [Motubrain](../entities/paper-motubrain.md) — 生数 Joint WAM（RoboTwin 95.8/96.1；仓占位）
- [DSWAM（双系统 WAM 执行）](../entities/paper-dswam-dual-system-wam.md)
- [Robbyant（蚂蚁灵波）](../entities/robbyant.md) — LingBot-VA / World / VLA 同公司全栈（VA 1.0 权重开源，VA 2.0 仅技术报告）

### 边界与对照：不完全算 WAM

对应实例库第七组与「常见误区」，用来校准归类。

- [WALL-SS](../entities/paper-wall-ss.md) — next-scale AR WM + 共训动作专家（自变量；训练代码待发布）
- [DreamMimic（RSSM 辅助视觉全身蒸馏）](../entities/paper-dreammimic.md) — 世界模型作蒸馏稳定器而非 Joint WAM；代码 Coming soon（arXiv:2608.22278）
- [DynaWM（VLA 在线修正）](../entities/paper-dynawm-vla-online-correction.md)
- [DreamSteer（部署时 VLA steering）](../entities/paper-dreamsteer-vla-deployment-steering.md)
- [World Action Planner（VLM + pose-image WM 规划）](../entities/paper-world-action-planner.md)
- [λ₀ / HumanVerse-500](../entities/paper-lambda0-egocentric-human-pretraining.md) — 非 WAM 对照：用第一视角全身人类数据预训练全身人形 VLA（arXiv:2610.00438）
- [OnlyAct（arXiv:2611.14420）](../entities/paper-onlyact.md) — 无标签视频提取动作表征，为动作条件世界模型提供解耦输入，不等于真机控制成功率

## 推荐继续阅读

- Wang et al., *World Action Models: The Next Frontier in Embodied AI* — [arXiv:2605.12090](https://arxiv.org/abs/2605.12090)
- OpenMOSS **Awesome-WAM** 论文库与导航 — [GitHub 仓库](https://github.com/OpenMOSS/Awesome-WAM) · [静态站点](https://openmoss.github.io/Awesome-WAM)
- RCL / MBZUAI **Awesome World-Action Models** — [项目页](https://rcl-robotics.github.io/Awesome-World-Action-Models/) · [GitHub](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [Awesome World Models（sun254667）](https://github.com/sun254667/awesome-world-models) — 更广的 WM 全谱策展对照


## 驾驶 WAM 的动作路径：EponaX

[EponaX](../entities/paper-eponax.md) 用未来视觉、深度与语义训练共享表征；车端只生成轨迹，用它对照部署时依赖现场生成未来视频的方案。

## 近期 3D 灵巧操作实例：PointWAM

- [PointWAM](../entities/paper-pointwam.md)（arXiv:2610.02840）在共同三维时空坐标中预测场景点与手关键点轨迹，再把手部未来重定向为动作；使用 1.15M EgoDex/VITRA 人类视频预训练，DexJoCo 十任务多任务均值 69.0%。项目页代码标注 “Code soon”。

## 新近统一预训练实例：UniWAM

- [UniWAM](../entities/paper-uniwam-unified-world-action-model.md)（arXiv:2610.02054）将物理语言推理、未来视觉生成与动作流匹配放进一个 MoT，以 VQA、人类第一视角数据和机器人示教分别监督专家；历史动作初始化 flow matching。官方代码与 ModelScope 权重已发布，但当前 README 尚不含真机推理流程。

## 新近统一视频–语言–动作实例：SUAVE

- [SUAVE](../entities/paper-suave-unified-video-action.md) — 共享离散词表与 masked diffusion，将视频、语言和动作建模统一到同一架构（arXiv:2610.04009）。

## 几何监督的 WAM 实例：ACG-WAM

- [ACG-WAM](../entities/paper-acg-wam-geometric-latent-prediction.md)（arXiv:2610.06965）在 Motus 中以 VGGT 未来几何目标监督当前共享视觉表征，训练时结合示教动作和多时域预测，部署时移除辅助分支；RoboTwin 2.0 50-task mean SR 93.07%，官方代码与 40k checkpoint 已公开。

## 动态未来状态表示实例：CF-WAM

- [CF-WAM：动态下一状态预测世界–动作模型](../entities/paper-cf-wam-dynamic-next-state-prediction.md)（arXiv:2609.34414）把视觉、语义、几何和交互未来视作同一动作条件状态转移的不同投影；每个训练样本只采样一种投影，并与未配对 EgoDex 人类经验及 GR-1 机器人轨迹联合训练。


## 长上下文因果 WAM：Long-WAM

- [Long-WAM](../entities/paper-long-wam-scaling-context.md)（arXiv:2610.10528）以因果视频专家预测未来 latent，再由动作专家生成动作块；RoboCasa GR-1 报告历史从 0 秒扩至 19.2 秒时 SR 由 63.3% 升至 78.7%。代码位于 NVlabs/LongLive 的 Long-WAM/ 子目录；官方仓库说明完整 benchmark 尚未验证。
- [星海图 G0.7](../entities/paper-galaxea-g07.md) 同一 checkpoint 支持 Fast 和 IDM，把真实观测滑窗拉长至最多五分钟；同 BF16 eager 下分别 156 与 457 ms，60 ms 是 Fast 的 FP8 部署值。
- [LongLive 2.0 视频生成基础设施](../entities/paper-longlive-2-nvfp4-long-video-generation.md)（arXiv:2605.18739）以 NVFP4、Balanced SP 支持 5B 长视频生成；Long-WAM 从其 checkpoint 继续适配机器人视觉数据，但两者是同仓不同项目，45.7 FPS 不是机器人动作策略速度。


## 动作条件视觉模拟器：Uranus

- [Uranus](../entities/paper-uranus.md)（arXiv:2609.24815）由外部策略提供 qpos，模型生成同步多视角视觉后果；它与 WAM 一样使用动作条件预测，但不生成动作，因此作为「世界模型/模拟器」边界案例，而非完整 WAM 策略。


## 长时程进度闭环：LAW

- [LAW](../entities/paper-law.md)（arXiv:2610.23334）以语义子任务进度连接 VLM 规划与 WAM 候选动作：状态专家异步判断阶段完成，价值专家按当前目标排序、融合候选。官方模型与训练数据已公开；全量训练/评测要求 4 节点 × 8 GPU。


## 程序化技能规划：AW-0

- [AW-0：Agentic World Action Models](../entities/paper-aw-0-agentic-world-action-models.md) — MoT 联合生成技能代码、未来视频与机器人动作，让代码计划影响世界预测与控制。


- [Self-Evolving WAM](../entities/paper-self-evolving-wam-futuring.md)：联合生成动作与未来，结合 Stored-K 和有限配置的训练反馈。

## Runway Praxis-1：视频预训练转机器人控制

- [Runway Praxis-1](../entities/runway-praxis-1.md) 通过视频生成预训练、具身视频中训练与联合视频—动作中训练，将 26.9B MoE 视频骨干和 314M 动作专家结合；在窗口联合去噪时用视频骨干中间特征生成机器人动作块。官方已发布权重、MuJoCo 闭环与微调/服务代码；报告称 RoboLab-120 成功率为 555/1200（46.2%），属于其指定协议的报告值。该项目与同名的第一视角全身操作 Praxis 是独立工作。

### 近期工作（2026-12-16）

- [用辅助几何去噪训练世界动作模型](../entities/paper-auxgeowam.md)
- [用物体运动表征预训练机器人操作](../entities/paper-scalemore.md)
- [用当前交互目标引导少样本操作](../entities/paper-spotlight-wam.md)
- [把三维点跟踪器改造成操作策略](../entities/paper-track-action-model-tam.md)

## 推理时先想象再行动：Optimist

- [Optimist](../entities/optimist-world-action-value.md) 在推理时生成未来视频表征，再预测相对夹爪动作；作者在五套留出真机配置上评估。统一末端接口能复用策略，但不会消除采集同步与机器人适配。

- [WAM Beats VLA](../entities/paper-wam-vs-vla-controlled.md)：匹配专家设计和数据下消融视频监督，比较推理是否显式生成未来、视觉扰动与延迟。

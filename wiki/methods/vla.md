---
type: method
tags: [vla, vision-language-action, foundation-policy, manipulation, rt2, pi0, pi07, vam]
status: complete
updated: 2026-12-31
summary: "VLA（Vision-Language-Action）把语言、视觉和动作统一进一个多模态策略模型，是 manipulation、loco-manipulation 与端到端驾驶等任务上最具代表性的 foundation policy 实例化路径，使机器人能够直接从自然语言与图像条件生成控制动作；真机部署受推理延迟约束，常以 action chunk 异步执行衔接低层控制器。"
related:
  - ../entities/paper-location-words-vla.md
  - ../entities/paper-sutar.md
  - ../entities/paper-web-vla.md
  - ../entities/paper-what-transfers-to-action.md
  - ../entities/paper-vla-delta.md
  - ../overview/vla-history-rt1-to-molmoact-technology-map.md
  - ../entities/paper-viola-human-data-control.md
  - ../overview/ai-architecture-map.md
  - ../entities/embodied-interview-qa.md
  - ../comparisons/robot-learning-five-paradigms-taxonomy.md
  - ../comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md
  - ../queries/embodied-fm-taxonomy-loop.md
  - ../overview/vla-wm-reading-roadmap-14-papers-technology-map.md
  - ../overview/vla-evolution-lineage.md
  - ../overview/embodied-ai-guide-wechat-album-curator.md
  - ../entities/paper-unified-robot-learning-survey.md
  - ../entities/paper-vla-survey-embodied.md
  - ../overview/embodied-infra-2026-panorama.md
  - ../queries/slam-second-spring-embodied.md
  - ../overview/vla-open-source-repro-landscape-2025.md
  - ../entities/paper-rt-1.md
  - ../entities/paper-rt-2.md
  - ../entities/paper-openvla.md
  - ../entities/paper-pi0.md
  - ../entities/paper-dexholdem.md
  - ../entities/paper-tempo.md
  - ../entities/paper-tempo-dynamic-manipulation.md
  - ../entities/paper-autointervene.md
  - ../overview/vln-open-source-repro-paradigms.md
  - ../concepts/humanoid-policy-network-architecture.md
  - ../concepts/foundation-policy.md
  - ../entities/paper-saycan.md
  - ./robotics-transformer-rt-series.md
  - ./dial-instruction-augmentation.md
  - ../entities/paper-octo.md
  - ./behavior-cloning.md
  - ./action-chunking.md
  - ./diffusion-policy.md
  - ./lingbot-map.md
  - ./being-h07.md
  - ./pi07-policy.md
  - ../entities/paper-dpc.md
  - ../concepts/world-action-models.md
  - ../entities/paper-gift-intermediate-feature-training.md
  - ../entities/paper-thaw-vla.md
  - ../entities/eka-robotics-vfa.md
  - ../entities/psibot-r25.md
  - ../concepts/strong-pair-data.md
  - ../entities/paper-minerva-libero.md
  - ../entities/paper-fwbc-vla.md
  - ../entities/paper-xr2-bimanual-household.md
  - ../overview/open-source-reproducibility-9-papers-technology-map.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../entities/roboscience-vloa.md
  - ../entities/paper-daji-anticipatory-joint-intent.md
  - ../entities/paper-motionwam-humanoid-loco-manipulation-wam.md
  - ./pelican-unified-1.md
  - ./mimic-video.md
  - ./defi-decoupled-dynamics-vla.md
  - ./egoscale.md
  - ../entities/paper-egosteer.md
  - ../entities/paper-ros2smolvla.md
  - ../entities/paper-indi.md
  - ../entities/paper-imitator-game.md
  - ../entities/paper-host-one-shot-human-video.md
  - ../entities/paper-zero-wam.md
  - ../entities/paper-glancewam.md
  - ../entities/paper-openwam.md
  - ../entities/paper-ecot.md
  - ../entities/paper-fast-ecot.md
  - ../entities/paper-m3-modality-masking.md
  - ../overview/glancewam-vla-crew-10-papers-technology-map.md
  - ../overview/wam-vla-cross-embodiment-9-papers-technology-map.md
  - ../entities/paper-streampi.md
  - ../entities/paper-ucag-p.md
  - ../entities/paper-ma-vla.md
  - ../entities/paper-gvla-gripper-aware-vla.md
  - ../entities/paper-ld4wam.md
  - ../entities/paper-lawa.md
  - ../entities/paper-arli.md
  - ../entities/paper-smoothrl.md
  - ../queries/embodied-six-routes-holes.md
  - ../entities/paper-reflexvla.md
  - ../entities/paper-flashvla.md
  - ../entities/paper-trex-tactile-reactive-dexterous-manipulation.md
  - ../entities/paper-embodied-manipulation-foundation-models-survey.md
  - ../tasks/manipulation.md
  - ../tasks/loco-manipulation.md
  - ../entities/lerobot.md
  - ../entities/lw-benchhub-tour.md
  - ../entities/letools.md
  - ../entities/nvidia-so101-sim2real-lab-workflow.md
  - ../entities/robot-io-rio.md
  - ../entities/xiaomi-robotics-0.md
  - ../entities/xiaomi-robotics-1.md
  - ../entities/rldx-1.md
  - ../entities/humannet.md
  - ../entities/paper-capvector-capability-vectors-vla.md
  - ../entities/nvidia-sonic.md
  - ../entities/paper-legs-embodied-gaussian-splatting-vla.md
  - ../entities/paper-rove-humanoid-vla-intervention.md
  - ../entities/paper-greenvla-staged-vla-humanoid.md
  - ../entities/paper-green-for-go-vla-nav-grounding.md
  - ../entities/paper-crosstracer.md
  - ../entities/paper-arcadia.md
  - ../entities/paper-joyai-ra-05.md
  - ../entities/paper-vesta-generalist-embodied-reasoning.md
  - ../entities/paper-mint-vla.md
  - ../entities/paper-evo1-lightweight-vla.md
  - ../entities/paper-fabrivla.md
  - ../entities/vla-sota-leaderboard.md
  - ../entities/paper-s-squared-vla.md
  - ../entities/paper-x-foresight.md
  - ../entities/paper-x-mind.md
  - ../entities/paper-turingvit.md
  - ../entities/lingbot-vla.md
  - ../entities/lingbot-vla-v2.md
  - ../entities/paper-tau0-vla.md
  - ../entities/limx-cosa.md
  - ../entities/fluxvla-engine.md
  - ../entities/paper-steam-advantage-modeling.md
  - ../entities/paper-deed.md
  - ../entities/paper-galaxea-g05.md
  - ../entities/paper-internvla-a15-unified-vla.md
  - ../entities/paper-harness-vla.md
  - ../entities/paper-embodiedskills.md
  - ../entities/paper-robofoundry.md
  - ../entities/paper-atomicvla.md
  - ../entities/paper-robo-harness.md
  - ../entities/paper-fm-vla.md
  - ../entities/paper-chronos.md
  - ../entities/paper-simplememvla.md
  - ../entities/paper-bridgevla-plusplus.md
  - ../entities/paper-rtcf.md
  - ../entities/paper-dreamwam.md
  - ../entities/paper-fact.md
  - ../entities/paper-flex-pi.md
  - ../entities/paper-neural-introspection-gating.md
  - ../entities/paper-robointer-1-5.md
  - ../entities/dexmal-dm05.md
  - ../entities/paper-last-hd-latent-physical-reasoning.md
  - ../entities/paper-code-as-world.md
  - ../entities/paper-infonce-geometry.md
  - ../entities/paper-clip.md
  - ../entities/paper-llava.md
  - ../entities/kinetiq-ascend.md
  - ../entities/cyclo-intelligence.md
  - ../entities/robo-bench.md
  - ../concepts/behavior-tree-vla-orchestration.md
  - ../entities/paper-uni-lavira.md
  - ../entities/lumina-embodied.md
  - ../entities/waytoagi.md
  - ../entities/paper-data-pyramid-embodied-manipulation.md
  - ../entities/gemini-robotics.md
  - ../entities/paper-gsr-paravla.md
  - ../entities/paper-advdex.md
  - ../entities/paper-prm-as-a-judge.md
  - ../entities/paper-ego2robot.md
  - ../entities/perceptron-isaac-05.md
  - ../concepts/llm-robotics-control-interfaces.md
  - ../entities/anthropic-embody.md
  - ../entities/ken-goldberg-agentic-robotics-goosebumps.md
  - ../entities/paper-gap-graph-as-policy.md
  - ../concepts/variational-automation.md
  - ../entities/paper-discrete-forcing.md
  - ../entities/paper-geomvla-2609-13812.md
  - ../entities/paper-simvla-zero-shot-mobile-manipulation.md
  - ../entities/paper-tacitvla.md
original:
  - ../../sources/papers/rt2_vla_reading_arxiv_2307_15818.md
  - ../../sources/papers/openvla_reading_arxiv_2406_09246.md
sources:
  - ../../sources/papers/rt2_vla_reading_arxiv_2307_15818.md
  - ../../sources/papers/openvla_reading_arxiv_2406_09246.md
  - ../../sources/papers/geomvla_arxiv_2609_13812.md
  - ../../sources/sites/geomvla-project-page.md
  - ../../sources/papers/simvla_arxiv_2610_11248.md
  - ../../sources/papers/discrete_forcing_arxiv_2609_39526.md
  - ../../sources/blogs/wechat_pinkrobot_vla_evolution_hierarchical_2026-09-17.md
  - ../../sources/blogs/wechat_shenlan_five_embodied_model_taxonomy.md
  - ../../sources/papers/rl_foundation_models.md
  - ../../sources/papers/diffusion_and_gen.md
  - ../../sources/repos/embodied-ai-guide.md
  - ../../sources/repos/xbotics-embodied-guide.md
  - ../../sources/repos/sceneverse-pp.md
  - ../../sources/repos/rldx-1.md
  - ../../sources/repos/robot-io-rio.md
  - ../../sources/blogs/limx_cosa_05_release_2026-07-15.md
  - ../../sources/repos/xiaomi-robotics-0.md
  - ../../sources/sites/xiaomi-robotics-1.md
  - ../../sources/papers/ucag_p_arxiv_2608_26058.md
  - ../../sources/papers/being_h07.md
  - ../../sources/papers/ros2smolvla_arxiv_2608_23320.md
  - ../../sources/papers/fwbc_vla_arxiv_2609_03889.md
  - ../../sources/papers/minerva_libero_arxiv_2609_03715.md
  - ../../sources/papers/ld4wam_arxiv_2608_22403.md
  - ../../sources/papers/arcadia_arxiv_2512_00076.md
  - ../../sources/papers/humannet.md
  - ../../sources/repos/humannet.md
  - ../../sources/papers/world_action_models_survey_2605.md
  - ../../sources/papers/pelican_unified_uei_arxiv_2605_15153.md
  - ../../sources/papers/pi07.md
  - ../../sources/papers/mimic_video_arxiv_2512_15692.md
  - ../../sources/papers/defi_arxiv_2604_16391.md
  - ../../sources/papers/egoscale_arxiv_2602_16710.md
  - ../../sources/sites/nvidia-research-egoscale.md
  - ../../sources/papers/egosteer_arxiv_2607_09701.md
  - ../../sources/repos/awesome-robotics-manipulation.md
  - ../../sources/papers/embodied_robot_manipulation_fm_survey_2512_22983.md
  - ../../sources/repos/awesome-wam-openmoss.md
  - ../../sources/papers/capvector_arxiv_2605_10903.md
  - ../../sources/sites/capvector-github-io.md
  - ../../sources/repos/openhelix_team_capvector.md
  - ../../sources/papers/legs_arxiv_2606_01458.md
  - ../../sources/papers/greenvla_arxiv_2602_00919.md
  - ../../sources/repos/greenvla.md
  - ../../sources/papers/mint_rss_2026.md
  - ../../sources/sites/mint-project.md
  - ../../sources/repos/renming_huang_mint.md
  - ../../sources/papers/evo1_arxiv_2511_04555.md
  - ../../sources/repos/mint_sjtu_evo1.md
  - ../../sources/blogs/thehumanoid_kinetiq_ascend.md
  - ../../sources/papers/last_hd_arxiv_2606_23685.md
  - ../../sources/repos/cyclo_intelligence.md
  - ../../sources/papers/lingbot_vla_v2_tech_report.md
  - ../../sources/repos/lingbot-vla-v2.md
  - ../../sources/papers/chronos_arxiv_2606_30318.md
  - ../../sources/papers/data_pyramid_embodied_manipulation_arxiv_2607_24744.md
  - ../../sources/blogs/gemini_robotics_2_whole_body.md
  - ../../sources/papers/fact_arxiv_2608_10232.md
  - ../../sources/papers/flex_pi_arxiv_2608_10860.md
  - ../../sources/papers/neural_introspection_gating_arxiv_2608_10824.md
  - ../../sources/blogs/perceptron_isaac_05.md
  - ../../sources/sites/anthropic-claude-plays-robotics.md
---

# VLA（Vision-Language-Action）

**VLA**：把视觉、语言和机器人动作统一到同一个模型里，让策略不只“看见状态后输出动作”，还能够显式理解任务指令和语义约束。

## 一句话定义

VLA 可以看成机器人版的多模态 foundation model：输入“看到了什么 + 要做什么”，输出“下一步怎么动”。在 [Foundation Policy](../concepts/foundation-policy.md) 抽象下，VLA 是 manipulation 域最主流的 foundation policy 实例。按历史脉络纵览 SayCan→RT-2→π₀→Helix 02→[Helix 2.5](../entities/helix-25.md) 的三次结构迁移与 Index 家庭零样本泛化，见 [VLA 演进技术地图](../overview/vla-evolution-lineage.md)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉、语言与动作统一的多模态策略模型 |
| VLM | Vision-Language Model | 预训练视觉–语言底座，常经 SFT 适配为 VLA |
| RT-2 | Robotics Transformer 2 | 将 web-scale VLM 能力迁移到机器人控制的代表工作 |
| BC | Behavior Cloning | 监督模仿路线，常与 VLA 预训练/微调组合 |
| SFT | Supervised Fine-Tuning | 将通用 VLM 适配到特定机器人任务与数据分布 |
| VAM | Video-Action Model | 先预测视频潜动力学再解码动作，如 mimic-video |
| UEI | Unified Embodied Intelligence | 同一扩散骨干联合生成视频与动作块的统一架构 |

### 纯仿真数据的移动操作 VLA：SimVLA

[SimVLA](../entities/paper-simvla-zero-shot-mobile-manipulation.md) 把程序化厨房仿真用于 VLA 的两阶段学习：SimAction + SimVQA 预训练，SimDeploy rollout 后训练，并在 Anubis 上做真实家庭零样本迁移。论文报告 54.4% 跨场景平均任务进度；官方仓库开放仿真与数据工作流，但未包含完整训练 recipe 和 checkpoint，适合与真机示范 VLA 的数据路径对照。

## 为什么重要

- 它把“任务描述”从手写 reward 或手工 state machine，转成自然语言接口。
- 它是 RT-2、π₀、OpenVLA、Octo 一类通用操作策略的共同抽象。
- 它让一个模型处理多任务成为可能，但代价是更大的数据需求、更高推理延迟，以及更复杂的部署链路。

### VLM 上游：CLIP → LLaVA

多数开源 VLA 并非从零训练多模态骨干，而是沿 **[CLIP](../entities/paper-clip.md) 对比对齐 → [LLaVA](../entities/paper-llava.md) 视觉指令微调 → 动作解码头** 三跳演进：CLIP 提供开放词汇视觉语义，LLaVA 提供多轮指令接口与可复现训练栈（冻结 CLIP + 投影 + LLM），VLA 再在机器人轨迹上替换/追加连续或离散动作输出。纵深阅读顺序见 [多模态 LLM 发展路线](../overview/multimodal-llm-development.md) 与 [VLA/WM 14 篇路线](../overview/vla-wm-reading-roadmap-14-papers-technology-map.md) 对齐基座段。

**三维几何一致路线：** [GeomVLA](../entities/paper-geomvla-2609-13812.md)（CMU/NVIDIA，arXiv:2609.13812）把多视角 VLM 特征提升到机器人基座坐标系，以任务条件的未来场景运动 token 几何感知地引导 flow 动作头；CALVIN ABC-D 4.624，2D 版本 4.437。其结果适合作为「3D 几何如何贯通感知到动作」的实例，真机复现则需重视标定与多视角配置；项目页所链模型仓库截至 2026-10-13 返回 404。

## 核心原理

以下依据 RT-2（arXiv:2307.15818）与 OpenVLA（arXiv:2406.09246）原文通读整理，归档见 [RT-2 通读](../../sources/papers/rt2_vla_reading_arxiv_2307_15818.md)、[OpenVLA 通读](../../sources/papers/openvla_reading_arxiv_2406_09246.md)。

- **动作即 token：** 把末端位姿增量与夹爪开合的每个连续维度离散为 256 个 bin，映射到语言模型词表（RT-2 在 PaLI-X 用整数 token、PaLM-E 覆盖最少使用的 256 个 token；OpenVLA 同样覆盖 Llama 词表末 256 个 token，并按训练数据 1%–99% 分位数划分 bin）。模型沿用 next-token 预测训练，推理时再反 token 化为动作。
- **VLM 底座 + 机器人数据：** 网络规模 VQA/图文数据提供语义与视觉概念，机器人示教提供动作；RT-2 采用 **co-fine-tuning**（同批混入网络数据，提高机器人数据采样权重）以减少遗忘，消融显示优于仅机器人数据微调，也远优于从零训练。
- **典型结构：** 视觉编码器（OpenVLA 为 SigLIP+DinoV2）→ 投影层 → LLM 骨干（Llama 2 7B）；输入图像 + 指令，输出动作 token 序列。
- **能力边界：** 网络预训练迁移的是语义/视觉概念（符号理解、关系推理、多语言），而不是新的运动技能；物理技能仍受限于机器人数据分布（RT-2 §5）。
- **推理链增强：** RT-2 在数据中加入自然语言 Plan 步骤（先 Plan 后 Action），定性上可做多步语义推理；该结论在原文中仅为定性展示。
- **范式延伸（本页下文，非上述两篇原文内容）：** 扩散/流匹配动作头、action chunk、世界模型耦合等路线见「主要技术路线」。

## 主要技术路线

```mermaid
flowchart TD
  in[语言指令 + 图像 / 本体感知]
  enc[多模态编码器<br/>VLM / Transformer]
  dec[动作解码器<br/>token / chunk / flow / diffusion]
  out[末端位姿 / 关节目标 / 动作块]

  in --> enc --> dec --> out
```

常见实现按 **主要贡献轴** 分组如下（同一工作可能跨组，只归入最主要的一组）：

### 奠基工作与开源基线

确立 VLA 范式与可复现起点的工作。

- **RT-2**：把 web-scale VLM 能力迁移到机器人控制
- **π₀**：在 VLA 上加入 Flow Matching，生成连续动作序列（见 [流匹配与具身策略](../concepts/flow-matching-embodied-policy.md)）
- **π₀.₇**：在 π 系 VLA 上系统化**多模态提示条件**（子任务语言、片段元数据、控制模态、视觉子目标）以合并异质数据并支持推理时 **steering**；官方报告开箱 dexterity 对标 RL 专精与组合/跨本体泛化迹象（见 [π₀.₇](./pi07-policy.md)）
- **OpenVLA / Octo**：更强调开源数据、跨任务泛化和 fine-tune 流程
- **StarVLA**：证明强 VLM 底座（Qwen3-VL）配合简单 MLP 动作头即可在多项基准上打破 SOTA，代表极简主义路线
- **VLAct**：在 StarVLA 栈上做 **表征中心持续预训练**（多头共监督 + 部分统一跨本体动作布局）；16 GPU 开源数据达 LIBERO-Plus **82.6%**、未见 GR-1 仅 20% 轨迹超全数据 GR00T-N1.6（见 [VLAct](../entities/paper-vlact.md)，arXiv:2608.27550）

### 产业通才与大规模预训练

以「大底座 + 万小时级真机数据」为主线的通才模型，多数给出统一动作空间与跨本体配方。

- **Gemini Robotics 2（闭源对照）**：DeepMind 全身人形 VLA + 公开预览 ER 2 agent + On-Device 快速跨本体；**VLA 权重未开源**，ER 编排样例见 [`robotics-samples`](https://github.com/google-gemini/robotics-samples)（[实体页](../entities/gemini-robotics.md)）
- **Xiaomi-Robotics-0**：**Qwen3-VL-4B + DiT flow matching**；两阶段预训练（**Choice Policies** 扩展 VLM → 冻结 VLM 训 DiT）+ 面向 **异步 action chunk** 的后训练（**Λ 形注意力、前缀随机遮蔽、flow 损失重加权** 等），强调仿真与双臂真机 **吞吐/延迟** 叙事（见 [Xiaomi-Robotics-0](../entities/xiaomi-robotics-0.md)）
- **Xiaomi-Robotics-1**：**>100k h UMI 预训练**（VLM **自动状态转移标注**）+ **~10k h 跨本体后训练**；**Qwen3-VL + DiT MoT**（**2B/5B/10B**）；预训练 **数据/模型 scaling** 可预测迁移至 **未见环境开箱** 与 **<10h/任务** 少样本微调（**75%** vs **π₀.₅ 40%**）；**RoboCasa365 / [RoboDojo](../entities/robodojo.md)** 等四基准 SOTA（见 [Xiaomi-Robotics-1](../entities/xiaomi-robotics-1.md)）；通用操纵 **官方 sim-and-real 公益榜** 与 **XPolicyLab** 适配见 [RoboDojo](../entities/robodojo.md) / [XPolicyLab](../entities/xpolicylab.md)
- **Qwen-VLA**：**Qwen3.5-4B + 1.15B DiT flow-matching** 的 **通才** 实例；**操作 + VLN + 轨迹** 同一 checkpoint，**embodiment prompt** 切换平台（见 [Qwen-VLA](../entities/qwen-vla.md)）
- **Qwen-RobotManip**：通义 [Qwen-Robot Suite](../entities/qwen-robot-suite.md) 内 **操作专精** VLA；**80-d 跨本体对齐 + Human-to-Robot 合成 + OOD 榜 north star**，与 Qwen-VLA **同 DiT flow 族** 但分域 scaling 叙事（见 [Qwen-RobotManip](../entities/qwen-robot-manip.md)）；相机系 ΔEEF 对照见 [UCAG-P](../entities/paper-ucag-p.md) 的锚点几何
- **Perceptron Isaac 0.5（2026-08）**：**36B-A2.5B** 稀疏 Qwen-family 骨干 + **null-expert** 路由；**FAST + Flow/DiT** 双动作接口；用专有未来 percept 自监督把 **1M h** 无动作视频与 teleop 共训，报告达到同一动作损失所需遥操作 **210×** 下降。代码 Apache 2.0；Hub 权重入库日 **COMING SOON**。**不是** NVIDIA Isaac 仿真栈（见 [Perceptron Isaac 0.5](../entities/perceptron-isaac-05.md)）
- **G0.5（星海图）**：**Qwen3.5-2B 单一解码器** 在同一自回归流里发 **CoT + 动作码**（VLM-as-Actor）；跨本体 **RVQ ActionCodec**（27 维）+ 视觉记忆；R1 真机 **76.7%**、LIBERO **98.9%**、RoboTwin **93.3%**；**GitHub + HF 已开源**（Community License）（见 [G0.5](../entities/paper-galaxea-g05.md)，arXiv:2608.11739）
- **RynnBrain 1.1 / RynnBrain-VLA（阿里达摩院）**：**Qwen3.5** 系 **2B/9B/122B-A10B** 具身基础模型 + **接触点 / native 3D**；VLA 用 **81 维统一动作空间 + embodiment mask + flow matching + RTC**，在 **G1 / Astribot / Tianji-Wuji** 上同配方优于 **Qwen-Based-VLA** 与 **π₀.₅ / GR00T N1.7**；**基础模型权重与推理已开源**，VLA 训练栈未见公开（见 [RynnBrain 1.1](../entities/paper-rynnbrain-1-1.md)，arXiv:2607.17977）
- **Grounded Action Model / GAM（Northwestern · UW · NUS）**：冻结 **WildDet3D** 把语言 / 2D 点 / 2D 框解析为 **对象中心 image + detection tokens**，**MM-DiT + flow matching** 预测动作块；**RoboTwin 2.0** 55.3%、**LIBERO-PRO** 61%、视觉偏移真机 **17/20**（对照 π₀.₅）；可作 **Molmo2 低层** 做长时操纵；官方 GitHub **待发布** 训练/权重（见 [GAM 实体页](../entities/paper-grounded-action-model-3d-grounding.md)，arXiv:2609.23863；**勿与** RCL **Geometric Action Model** 缩写混淆）
- **ACE-Brain-0.5（大晓 Ace Robotics）**：**Qwen3-VL 8B** 统一具身脑，把 **空间感知 / 规划 / 导航·操作 / 进度估计** 收进同一闭环；**SSR+**（含 Reactivate）合并异构接口；LIBERO **98.2%**、SimplerEnv-Bridge VLA 变体 **82.3%**、RBM progress VOC 强；**HF 权重已开源**，训练栈未见（见 [ACE-Brain-0.5](../entities/paper-ace-brain-0-5.md)，arXiv:2607.04426）
- **PhysBrain 1.5（DeepCybo / 中关村学院 / ZGCI）**：**Qwen3-VL 2B/8B** 统一 **具身理解 + ActionPiece 动作块 + 未来 RGB/depth/mask 预测**；28 benchmark Overall **72.5** 开源 SOTA；人类交互视频预训练 + 人类/真机/仿真 SFT；**HF 权重 + PhysBrainEvalKit 已开源**，训练栈未见（见 [PhysBrain 1.5](../entities/paper-sa-2512-16793-physbrain-human-egocentric-data-as-a-bridge-from.md)，技术报告 2026 / 前作 arXiv:2512.16793）
- **LingBot-VLA 1.0**：**Qwen2.5-VL-3B + flow 动作头**；**2 万小时**、**9 类双臂** 真机预训练；开源 **4B** 权重（含 depth 变体）、**GM-100** 数据与 **LeRobot v3.0** 后训练范例；RoboTwin 仿真平均 SR 超 **π₀.₅**（见 [LingBot-VLA](../entities/lingbot-vla.md)，arXiv:2601.18692）
- **LingBot-VLA 2.0**：**Qwen3-VL-4B + 稀疏 MoE action expert**；约 **6 万小时** 过滤预训练（**5 万 h** 机器人 ×**20** 本体 + **1 万 h** egocentric 人视频）、**55 维统一全身动作** 与 **Dual-Query 深度/视频蒸馏**；GM-100 / 长程移动操作 **generalist** 评测超 **π₀.₅**、**GR00T N1.7** 与 **1.0**；开源 **6B 权重** 与真机部署脚本（见 [LingBot-VLA 2.0](../entities/lingbot-vla-v2.md)，arXiv:2607.06403）
- **Dexmal DM0.5（OpenDM · Dexbotic）**：**Gemma3-4B VLM + 680M Flow-Matching Action Expert**；**~60s 历史上下文抽象**、**11 类具身 CoT** 与 **DP 动态轨迹对齐**；**已开源** [opendm](https://github.com/dexmal/opendm) 与 [dexbotic](https://github.com/dexmal/dexbotic)（共用 **DM05** 权重；Dexbotic 侧 LIBERO SFT/LoRA + 历史帧推理）及 **DM05** 系列 checkpoint（LIBERO **99.0%**、RoboTwin2 Clean/Rand **93.6%/93.3%**、Table30v2 **43% SR**、[RoboColiseum](../entities/robocoliseum.md) 四榜 **#1**、`DM05-Lerobot` / `DM05-MEM-Robodojo-Sim`）（见 [Dexmal DM0.5](../entities/dexmal-dm05.md)）

### 世界模型 / 视频耦合（WAM 侧）

把未来观测预测与动作生成耦合训练；分类边界见下文「与 World Action Models（WAM）的关系」。

- **Pelican-Unified 1.0**：在 Qwen3-VL 上叠 **推理末态潜变量 \(z\)** 与 **Wan 系 UFG**，用 **同一扩散去噪** 联合生成未来视频与动作块，语言 / 视频 / 动作损失回传共享表示；定位为 **统一具身智能（UEI）** 闭环而非 VLA+世界模型流水线拼接（见 [Pelican-Unified 1.0](./pelican-unified-1.md)）
- **mimic-video（Video-Action Model, VAM）**：用 **互联网规模视频扩散骨干**（如 Cosmos-Predict2）在 **潜空间** 形成与语言一致的 **视觉动力学计划**，再以 **流匹配动作解码器** 作 **逆动力学** 输出动作块；论文叙事强调相对传统 VLA 的 **样本效率** 与把瓶颈转移到 **视频表征质量**（见 [mimic-video](./mimic-video.md)）
- **DeFI**：将 **GFDM（SVD 系前向动力学）** 与 **GIDM（DINO+VQ 自监督逆动力学）** 在混合/无标签视频上 **分开预训练**，下游再 **冻结前向 + 扩散适配器** 耦合微调，缓解 2D 预测与 3D 动作的目标纠缠并放大无动作标签人视频（见 [DeFI](./defi-decoupled-dynamics-vla.md)）
- **TrAct（UMich / Stanford，arXiv:2608.24101）**：在 π₀.₅ 上扩展 **VLAT** 联合预测动作与 2D 轨迹，**轨迹条件 SVD 世界模型 + VLAC** 闭环选优；LIBERO-INTEGRAL **27%→55%**、真机 **49%→76%**；代码已公开，检查点及部分数据仍缺（见 [TrAct](../entities/paper-tract.md)）
- **MotionWAM vs VLA（Mondo / HKUST，arXiv:2606.09215）**：在 **同 Stage 3 演示 + 同 SONIC 低层** 设定下，**视频世界模型隐状态条件** 的 WAM（76.1%）大幅超过 **GR00T-N1.7**（43.9%）等 VLA 微调基线——说明人形 loco-manip 闭环更依赖 **动力学先验** 而非单独加强 **VLM 语义先验**（见 [MotionWAM](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md)）
- **Being-H0.7**：用 egocentric 人视频 + 机器人演示，在**潜空间**用未来观测分支监督 **latent world–action** 先验；测试时不滚未来像素，直接输出动作，并常与 **action chunking**、异步缓冲（UAC）组合部署
- **GlanceWAM（arXiv:2608.23927）**：视频 WAM 把想象移出控制关键路径，动作头潜空间 **48 ms**；RoboCasa **72.2%**、LIBERO **99.0%**；**MIT + HF 已开源**（见 [GlanceWAM](../entities/paper-glancewam.md)）
- **OpenWAM-α（arXiv:2609.07398）**：六项对照 Study 后的 **Wan2.2-5B + ActionDiT** 预训练 WAM；LIBERO **99.3%**、RoboTwin2.0-Full **93.60%**、RoboDojo 真机 **37.6 分/24.4% SR**；**GitHub + HF 46 检查点已开源**（见 [OpenWAM](../entities/paper-openwam.md)）
- **LaST-HD**：在 **reasoning-before-acting MoT VLA** 上，用 **动作条件世界模型** 把 **非配对人手与机器人轨迹** 对齐到 **共享前向动力学潜空间**，以潜式 **物理推理** 监督动作专家；配套 **OOL Glove** 采集与 **mixed-to-human**（混合共训 + 人手在线纠偏）配方，在 **6 项真机 / 3 本体** 上报告 **仅用人类数据泛化** 与 **约 20 分钟纠偏适应**（见 [LaST-HD](../entities/paper-last-hd-latent-physical-reasoning.md)，arXiv:2606.23685）
- **Code-as-World-VL（arXiv:2608.27549）**：**可执行代码** 表示物理世界 + agentic discovery，以 verified worlds 监督 VLM 做 **QuantiPhy 定量物理推理** SOTA；与 LaST-HD 的 latent 动力学对齐不同，强调 **simulator-executable 机制本体**（见 [Code-as-World](../entities/paper-code-as-world.md)）
- **InfoNCE Geometry（ICML 2026）**：解释 CLIP 式 **modality gap** 的 population geometry——单靠 pairwise alignment 不足以匹配 cross-modal marginal；设计 VLA 上游对比预训练时可对照 [InfoNCE Geometry](../entities/paper-infonce-geometry.md)
- **InternVLA-A1.5**：**Qwen3.5-2B MoT VLM + 460M unified expert**；Stage1 **持续 VQA/子任务/FAST** 共训保语义，Stage2 用 **50 foresight token** 查询 **冻结 WAN2.2** 潜式未来 + **flow matching** 连续动作；**1.2M** 机器人 + **3M** InternVLA-M1 预训练；**六套仿真全榜领先**，真机 **组合指令 OOD 绑定** 与 **13 步 MOF** 显著超 **π₀.₅/Motus**；**训练用世界模型、部署不滚像素**（~0.1s/步）（见 [InternVLA-A1.5](../entities/paper-internvla-a15-unified-vla.md)，arXiv:2607.04988）
- **JoyAI-RA 0.5（京东 Joy Future Academy）**：**VLWA** = VLM + **LAC-WM** + Flow Action Expert；**隐式 latent-action** 吃无标签人视频、**显式 130-D** 规范动作吃可靠轨迹；**内–外环 RL**；AgiBot G1 seen **92.0** / unseen **75.5**，人视频缩放未见饱和；**未开源**（见 [JoyAI-RA 0.5](../entities/paper-joyai-ra-05.md)，arXiv:2608.05674）
- **τ₀-VLA**：**分层子任务 + 世界模型引导 TTC**（beam search 比较想象后果）；低层 **Qwen3.5 + MoT flow**、**40 维** 统一动作、**40,115 h** 预训练；长程四任务分层 **45.0%** vs 整任务 **27.5%**；低层 **已开源**、高层 TTC **逐步发布**（见 [τ₀-VLA](../entities/paper-tau0-vla.md)，arXiv:2608.16885）
- **ForeTime-VLA**：从 **Fast-WAM 教师** 蒸馏 **64-D 未来码** 到因果 **π₀.₅**（4 future + 1 phase token）；传送带真机 **44/90** vs π₀.₅ **23/90**；**未开源**（见 [ForeTime-VLA](../entities/paper-foretime-vla.md)，arXiv:2608.20735）
- **Lumo-2**：**Qwen3.5-4B latent WAM**——**潜空间世界动力学 φ** + **三阶段动作–视觉–语言预对齐**、历史动作记忆与 **BAR 2.71×** 推理加速；**Astribot S1** 上 **22 项** 挑战真机任务全面超 **π₀.₅/Fast-WAM**；人–机共训无需专用迁移机制（见 [Lumo-2](../entities/lumo-2.md)，arXiv:2607.11270）；[Philia](../entities/philia.md) 将其作为 gateway capability 部署

### 人类视频与跨本体数据规模化

用 egocentric 人视频、跨本体对齐替换或前置昂贵真机遥操作数据。

- **Gen-HumanEgo（GenRobot / 简智，2026-09）**：**RealOmni-Open** 人类 ego 子集 **1,848 h / 44,632** MCAP episode，**六相机 DAS-Ego** 同步 RGB + **双手 3D/MANO/mesh + Ego-Depth + video/task/subtask 三级标注**；HF **ungated CC BY-SA 4.0**，读取走 **[das-datakit](../entities/cn-os-das-datakit.md)**（见 [Gen-HumanEgo](../entities/gen-human-ego-dataset.md)）
- **HumanNet**：百万小时量级 **人中心** 一三人称视频语料 + 策展/标注管线；论文在 LingBot-VLA 设定下给出「**约 1000h** egocentric 人视频持续预训练 vs **约 100h** 真机数据」等受控对比，用于讨论 **人类视频小时** 能否在成本上部分替代早期真机预训练（见 [HumanNet](../entities/humannet.md)；论文 Table 1 相关基准语料索引见 [对照页](../comparisons/humannet-table1-human-video-corpora.md)）
- **HuRo（RLWRLD / 延世大学，CoRL 2026，arXiv:2609.10706）**：**10 阶段机器人化流水线** 把五源 egocentric 人视频变成 **联合 robot-aligned 观测+重定向动作**（630K episode / 142M 帧）；ALLEX 上 VLA 预训练 scaling 使 Overall **51.5→80.3%**、**OOD 34.9→72.2%**；**流水线 Apache-2.0 已开源**，预构建 HuRo 语料与 VLA 权重待发布（见 [HuRo](../entities/paper-huro.md)）
- **EgoScale**：在 **>20k h** 带 **腕 + 重定向高 DoF 手** 标签的 egocentric 人视频上预训练 **流式 VLA**，给出 **人数据规模 ↔ 验证损失（log-linear）↔ 真机灵巧后训练表现** 的实证链条，并以 **小规模视点对齐的人–机 mid-training** 承接 embodiment gap（见 [EgoScale](./egoscale.md)）
- **EgoSteer**：用 **EgoSmith** 策展 **9.6K h** 全标注 egocentric 语料 + **统一 Robot Stack HITL DAgger** + **训练-only DINOv3 世界专家** 的 flow-VLA；**40+** 自由语言双灵巧任务约 **75%** SR，双具身长程 few-shot **75+%**；**代码与权重已开源**（全量处理后数据待发）（见 [EgoSteer](../entities/paper-egosteer.md)，arXiv:2607.09701）
- **EgoWild2Dex（港大 / Kinetix AI，arXiv:2609.23755）**：**538.9 h** 野外 egocentric 数据预训练 + **GeoFormer** 二维单应把 ego 视角对齐机器人相机 + 三阶段人–机渐进训练（共享 H=50 flow-matching 动作块）；双臂灵巧手三项长程真机共 **29/30**，每任务 robot 示范 <1 h 但另需任务专用人类 ego 与手套数据；data/models/code 待发布（见 [EgoWild2Dex](../entities/paper-egowild2dex.md)）
- **Psi-R2.5**（PsiBot，2026-09 博客）：**[强 pair data](../concepts/strong-pair-data.md)** + Psi-W0 蒸馏转换器；QwenVL3.5-4B 规划 + Wan2.2-IT2V-5B 轨迹；ICL 与 HIL 后训练；**未开源**（见 [Psi-R2.5](../entities/psibot-r25.md)）
- **T-Rex**：在 EgoScale 同族 **人视频预训练** 之上，用 **100 h 触觉同步 play mid-training** 与 **变频率 MoT + 异步触觉 flow matching** 实现 **毫秒级触觉反应**；**12 项双手灵巧真机任务** 宏平均 **65%**，且 **朴素拼接触觉会损害 π₀.₅**（见 [T-Rex](../entities/paper-trex-tactile-reactive-dexterous-manipulation.md)，arXiv:2606.17055）
- **UCAG-P（小米具身智能 × 澳门大学，arXiv:2608.26058）**：共享 **相机系腕/抓取锚点几何**，翻译器再出 80 维稀疏命令；人手当独立 embodiment 直接监督；单 checkpoint LIBERO **98.3%** / RoboTwin **88.7%/89.2%** / GR-1 **62.0%** / LIBERO-Plus 零样本 **82.0%**；**代码 coming soon**（见 [UCAG-P](../entities/paper-ucag-p.md)）
- **DyPES-VLA（HKUST-GZ / COCO Matrix，arXiv:2608.06374）**：用 **未来帧预测** 学 **共享动力学先验（query）**，再用 **本体特化 MoE** 在 **原生动作空间** 出控，避免手工统一动作格式；LIBERO **98.0%** / RoboCasa-GR1 **59.25%** / RoboTwin **89.02%**，真机三本体均值 **75.6%**（代码 coming soon；见 [DyPES-VLA](../entities/paper-dypes-vla.md)）

### 中间表征、推理与动作表示

不换骨干，改中间监督、思维链或动作 tokenization 的路线。

- **CapVector**：在 **参数空间** 用 **辅助目标 SFT** 与 **标准 SFT** 两枚同分布 checkpoint 的差 **\(\theta_{\text{ao}}-\theta_{\text{ft}}\)** 抽取 **capability vector**，合并回 **\(\theta_{\text{pt}}\)** 得 **\(\theta_{\text{meta}}\)**；下游仅用 **标准 SFT + 轻量正交正则** 以接近纯 SFT 的开销复现 **Spatial Forcing、LaRA-VLA** 等辅助微调带来的收敛与成功率收益，并在 **LIBERO / RoboTwin** 与多 VLA 骨干上讨论 **跨域与真机** 迁移（见 [CapVector 论文实体页](../entities/paper-capvector-capability-vectors-vla.md)）
- **EffVLA（MindVLA / 理想等，2026）**：固定 SigLIP2+Qwen2.5 骨干在 **延迟配对** 条件下扫 action-head 四轴；**VLM-init** 单杠杆 **+7.1** LIBERO-Plus 点、零延迟；~**3.75B** 效率膝；LIBERO-Plus **六轴领先**；`mindvla-team/EFFVLA` **部分开源** action-head（见 [EffVLA](../entities/paper-effvla.md)；横切面 [具身资源 10 篇地图](../overview/embodied-resources-10-papers-technology-map.md)）
- **GIFT / MINERVA / LIBERO-Recover / XR-2（2026-09-04 九篇盘点 + 2026-09-08）**：[GIFT](../entities/paper-gift-intermediate-feature-training.md) 用几何/可供性/目标区域监督中间特征（LIBERO-Plus 79.6/72.6/87.8%，代码待发布）；[MINERVA](../entities/paper-minerva-libero.md) 用 0.54M task-ID 策略量 LIBERO 容量下限（约 95%，CPU 5.1 ms/chunk，已开源）；[LIBERO-Recover](../entities/paper-libero-recover.md) 从 SOTA 真实执行失败构造 2178 恢复场景（RSR 普遍 −50%+，评测栈已开源）；[XR-2](../entities/paper-xr2-bimanual-household.md) 开放 1500 小时双臂家务数据（策略未见）。横切面见 [开源可复现性 9 篇地图](../overview/open-source-reproducibility-9-papers-technology-map.md)
- **THAW-VLA（UW–Madison/UIUC，arXiv:2609.24682）**：离线缓存 Cosmos3-Nano 特征，对 [StarVLA](./star-vla.md) QwenGR00T 0.8B 加 cosine 对齐；部署图与 undistilled 相同（32 ms / 1.86 GB RTX 5090），LIBERO **97.9%**、RoboCasa-GR1 **50.5%**；**GitHub + HF 权重已开源**（见 [THAW-VLA](../entities/paper-thaw-vla.md)）
- **RouteRLT（多伦多大学，arXiv:2609.26467）**：冻结 **SmolVLA** + 多枚 phase-specific **RL specialist**；从 VLA latent **学习 controller ownership**（含 mid-chunk 换控）；LIBERO **92.22%**、真机 insertion **35.0%**；**代码未列链接**（见 [RouteRLT](../entities/paper-routelt.md)）
- **DeCAL（北大 / BAAI，CoRL 2026，arXiv:2609.09119）**：MoT + 接触感知门控 + 视触 **latent co-imagination**；六项真机 mean SR **71%** / PSR **83.4%**；[GitHub](https://github.com/AureleoPKU/DeCAL) + ModelScope 已开源（见 [DeCAL](../entities/paper-decal.md)）
- **GeoSR（ECCV 2026 Oral）**：在几何 token 注入 VLM 的基线上，用 **Geometry-Unleashing Masking** 与 **Geometry-Guided Fusion** 迫使模型在静态/动态空间推理中真正使用 3D 几何；**VSI-Bench 51.9**、**DSR-Bench 66.1**（见 [GeoSR](../entities/paper-sa-2603-26639-geosr.md)；NUS；**已开源**）
- **MINT（RSS 2026）**：用 **SDAT** 在 **DCT 频域** 做多尺度动作分词，**Intent token（低频全局）** 与 **Execution token（高频残差）** 显式解耦；策略以 **next-scale 自回归** 做意图→执行推理，**MINT-Zero** 支持 **单演示 Intent 注入** 的 one-shot 迁移；LIBERO / LIBERO-Plus / 真机报告强泛化与鲁棒性（见 [MINT](../entities/paper-mint-vla.md)，arXiv:2602.08602）
- **Indi（arXiv:2608.23478）**：冻结教师 VLM 把示范片段的 **局部目标** 蒸馏进动作解码器中间态；部署零教师。GR00T-N1.7 SimplerEnv-Bridge **64.3→84.7%**、真机 **62.0→68.7%**；**项目页未列训练仓**（见 [Indi](../entities/paper-indi.md)）
- **ECoT（CoRL 2024，arXiv:2407.08693）**：奠基 **具身思维链**——VLA 在动作前生成 plan/subtask/运动与 bbox 等接地推理；OpenVLA **+28%** 绝对成功率；**已开源**（见 [ECoT](../entities/paper-ecot.md)）
- **Fast ECoT（arXiv:2506.07639）**：推理时缓存复用高层 ECoT + 并行模块化生成 + 异步调度；**最高 7.5×** 降延迟、无需重训；**MIT 已开源**（见 [Fast ECoT](../entities/paper-fast-ecot.md)）
- **M3（arXiv:2608.22419）**：训练期结构化遮蔽腕相机/语言/查询，推理结构不变；RoboTwin Clean **+21.7**，真机长时程完整任务 **+30**；**未开源**（见 [M3](../entities/paper-m3-modality-masking.md)）
- **RoboInter1.5**：**230k+** episode 稠密中间表示套件（Data / VQA / VLM / VLA）+ **IR 条件世界模型**；三种 plan-then-execute（IC/EC/Modular + F-CoT）；**数据与 VLM 已开源**，VLA 权重与 World 代码待齐（见 [RoboInter1.5](../entities/paper-robointer-1-5.md)，arXiv:2607.18709）
- **AtomicVLA（CVPR 2026）**：**统一规划–执行**——联合 **task plan + atomic skill + fine-grained action**；**SG-MoE** 原子技能库 + **routing encoder** 持续扩技能；LIBERO-LONG **+10%**（vs π₀）、CALVIN 链长 **+0.22 / +0.25**（vs π₀ / π₀.₅）；**MIT 已开源**（openpi 基座，见 [AtomicVLA](../entities/paper-atomicvla.md)，arXiv:2603.07648）

### 轻量化与工程部署

亚十亿参数、边缘算力与现有机器人栈（ROS 2 / LeRobot）集成。

- **Evo-1（CVPR 2026）**：**0.77B** 轻量 **InternVL3-1B + cross-modulated DiT flow-matching**；**两阶段训练**（冻 VLM 对齐动作头 → 全量微调）**保持 VLM 语义对齐**；**无机器人数据预训练** 即在 Meta-World **80.6%**、LIBERO **94.8%**、RoboTwin **37.8%** 与 xArm6 真机 **78%**；RTX 4090d **2.3 GB / 16.4 Hz**；**官方 LeRobot 集成**（SO100/SO101，`lerobot-record --policy.path`）（见 [Evo-1](../entities/paper-evo1-lightweight-vla.md)，arXiv:2511.04555）
- **FabriVLA（arXiv:2607.08575）**：**0.89B** 轻量 **InternVL3.5-1B + gated self-attention flow-matching + shallow VLM layer fusion**；在公开 **Evo-1 Meta-World** 数据上 **单阶段联合微调**（DeepSpeed FP32 master）；MT50 **tier-avg 90.0%** / episode **92.0%**；代码与 93k 权重已开源（见 [FabriVLA](../entities/paper-fabrivla.md)）；多基准相对位次可对照 [VLA SOTA Leaderboard](../entities/vla-sota-leaderboard.md)
- **ROS2SmolVLA（arXiv:2608.23320）**：把 **SmolVLA 450M** 接到 **ROS 2 + UR10e** 做 **本地/边缘** 工业轻量臂拾放，而不是再刷桌面 SO-101；349 episode 笛卡尔速度微调，九场景总体 **77.72%**；**Docker + HF 权重已开源**（见 [ROS2SmolVLA](../entities/paper-ros2smolvla.md)）
- **RLDX-1**：在 Qwen3-VL 与 GR00T 系训练栈上引入 **MSAT** 多流扩散动作头，可选运动模块、时序记忆与触觉/力矩物理流，并配套图捕获与 RTC 的低延迟推理实现

### 人形全身与分层编排

全身自由度、力/接触补偿，或把 VLA 当作被外壳调度的一段能力。

- **FWBC-VLA（浙大 / 上海 AI Lab 等，arXiv:2609.03889）**：无 F/T 的 HSR-Force 残差同时条件化 π₀.₅ 与轮足底盘补偿；M20S 擦白板终段 **64%**、开门 **52%**；**确认未开源**（见 [FWBC-VLA](../entities/paper-fwbc-vla.md)）
- **Eka VFA（2026，非 VLA 扩展）**：[Eka Robotics](../entities/eka-robotics-vfa.md) 公开 **Vision-Force-Action** 路线：力与视觉同为闭环一等信号，训练以 **仿真 RL** 为主并宣称 sim-to-real 产品级吞吐；**无论文/无官方代码**（见 [官网归档](../../sources/sites/eka_robotics_com.md)），与 π 系 VLA 对照阅读即可，勿混为同一 API 栈。
- **TANGO（北大 / Berkeley / Princeton 等，CoRL 2026，arXiv:2609.09158）**：首个 **全身 VLA** 语言导航——仿真合成路径→全身运动→障碍编辑→RL tracking 监督 **29-DoF** 关节；G1 零样本 cluttered 真机；**截至 2026-09-10 未开源**（见 [TANGO](../entities/paper-tango-vla.md)）
- **Green-VLA**：**L0→L1→R0→R1→R2** 五阶段课程 + **DataQA** + **64 维语义统一动作** + flow-matching 专家；**R2** 用 **IQL 轨迹优化** 与 **源噪声分布 actor** 突破 BC 饱和而不直接 RL 穿 flow；主平台 **Green 人形 32 DoF 上身**（见 [Green-VLA](../entities/paper-greenvla-staged-vla-humanoid.md)，arXiv:2602.00919）
- **SONIC × GR00T N1.5（NVIDIA 公开演示）**：高层 VLA 与低层 **规模化 motion tracking** 策略经 **统一控制接口** 串联，由同一套 tracking policy 承担快速全身反应；可作为「慢 VLA + 快执行器」分层形态的案例（细节以 [SONIC](../entities/nvidia-sonic.md) 与 [GR00T N1.5 实体](../entities/paper-gr00t-n1-5.md) / GEAR 项目页为准）
- **LLM 监督 VLA（Anthropic Embody，2026-07）：** 通用聊天模型不直接出关节，而是对 **MolmoAct** 的 7 维提案做接受/修改/替换。这把操作成功率从直接控制的个位数抬到可用，但 **所有测试模型仍弱于 VLA 单独跑**；过改会伤分，VLA 不会的新场景上最强模型才有净增益。接口抽象见 [LLM 机器人控制接口](../concepts/llm-robotics-control-interfaces.md)，评测床见 [Embody](../entities/anthropic-embody.md)。
- **Vesta（planner VLM，非 VLA）**：在 **Qwen3-VL-8B** 上 **SFT 统一** 定位 / VLN / 具身推理 / **带 memory 的子任务规划**，作 **System-2 planner** 向 **Gr00t-N1.6** 等 actor 输出文本子任务；四轴 benchmark 平均超最强单基线 **>20 pt**，R2R-CE SR **55.5%** 逼近 navigation specialist（见 [Vesta](../entities/paper-vesta-generalist-embodied-reasoning.md)，arXiv:2606.20905）
- **GaP staging（非纯 VLA，但直接消费 VLA）**：[GaP](../entities/paper-gap-graph-as-policy.md) 在 [变体自动化](../concepts/variational-automation.md) benchmark 上用 **计算图** 做感知/相机位姿等 **结构化 staging**，再 handoff **π₀.₅ / MolmoAct2**；大位姿变化列裸 VLA **~0.20**，**π₀.₅ w/ GaP** 可达 **0.66+**（Pack varied）——说明 **可靠性 gap** 有时靠 **图式工程壳** 而非单点放大 VLA 数据

### 导航与驾驶域（非操作 VLA）

同一范式在导航 / 驾驶域的实例，动作空间与评测与桌面操作不同，勿直接横比。

- **Arcadia**：把操作 VLA 与 VLN 绑在同一 Qwen2.5-VL 骨干，并用真机反馈写回仿真；公开仓只部分兑现数据生成与训练脚本（见 [Arcadia](../entities/paper-arcadia.md)）
- **DA-Nav（导航 VLM，非操作 VLA）**：把城市户外导航写成 **商业方向指令 + 图像平面离散网格 grounding + CoT 偏离恢复**（Qwen2.5-VL-7B LoRA）；相对连续 waypoint / 分层 NaVILA，强调 **动作表示对齐 2D 视觉推理** 与 **recovery 数据**；CARLA SoTA 并零样本 Go2/人形（见 [DA-Nav](../entities/paper-da-nav.md)，arXiv:2607.11638；**暂未开源**）
- **FSD-VLN（空中导航双系统，非操作 VLA）**：把 [GR00T N1](../entities/paper-hrl-stack-34-gr00t-n1.md) 的 VLM+DiT 迁到 UAV VLN——慢路冻结 VLM 写 VLSF，快路短视界 DiT 出 8 类离散飞行动作；未见相对自复现 OpenFly SR 5.1%→13.6%，单步 402→176 ms（见 [FSD-VLN](../entities/paper-fsd-vln.md)，arXiv:2607.08359；**确认未开源、无真机**）
- **Green for Go（导航 VLA 推理时 overlay，非新模型）**：SegFormer **绿=可通行 / 红=不可通行** 喂冻结 **OmniVLA**；Grand Tour 最远航点误差 **−27–44%**，但归一化后主要是轨迹缩短约 **30%**；图像目标与 **stop** 几乎无增益（见 [Green for Go](../entities/paper-green-for-go-vla-nav-grounding.md)，arXiv:2607.05122；**确认未开源**）。**勿与** [Green-VLA](../entities/paper-greenvla-staged-vla-humanoid.md) **混淆**。
- **CrossTracer（导航 VLA 跨本体残差，非操作 VLA）**：OmniVLA 改成 **VL-Tracer** 出无本体像素轨迹，**CE-Adapter** 按机器人 ID 做残差；NaviTrace 总分 **45.68**（相对 Gemini-2.5-Pro +28.1%），去 adapter 掉到 22.56；真机相对 OmniVLA 轮式 SR **0.40→0.65**、腿式 **0.45→0.70**（见 [CrossTracer](../entities/paper-crosstracer.md)，arXiv:2608.06688；**宣称开源 / 待核实**）
- **S²-VLA（驾驶 VLA，武汉理工，arXiv:2607.13926）**：针对单流驾驶 VLA 的 **spatial representation collapse**，把 **InternVL3-2B 多尺度语义流** 与 **绕过自回归头的 ViT 空间流**（BEV map / agent 辅助）解耦，经 **Dual-Stream Planning Adapter** 级联融合；NAVSIM 纯 SFT **PDMS 87.1 / NC 98.4**；**未开源**（见 [S²-VLA](../entities/paper-s-squared-vla.md)）
- **DriveTeach-VLA（驾驶 VLA，BUAA/AIR/滴滴等，ECCV 2026，arXiv:2607.01658）**：**DVD** 注入交通视觉先验 + **2D-TGP** 轨迹空间 prompt，**TGP-guided SFT + GRPO** 生成 BEV 轨迹；NAVSIM 与 nuScenes **SOTA 级**；**已开源** Apache-2.0（GRPO 见 Curious-VLA）（见 [DriveTeach-VLA](../entities/paper-driveteach-vla.md)）

## VLA 与传统策略的区别

| 维度 | 传统 BC / RL 策略 | VLA |
|------|-------------------|-----|
| 任务输入 | 预定义 observation / goal | 自然语言 + 视觉 + 状态 |
| 泛化方式 | task-specific | 多任务/零样本/少样本 |
| 数据规模 | 百到千级演示 | 通常需要数千到数十万演示 |
| 推理开销 | 低，适合高频控制 | 高，常见 50ms+，需异步部署 |
| 适合任务 | 单任务控制 | 通用操作、多任务调度 |

## 核心优势

### 1. 语言条件化
可以直接用“把红色杯子放到左边托盘”之类的任务描述驱动策略，而不是单独写状态机。

### 2. 多任务统一
VLA 常把抓取、放置、开关门、抽屉操作等任务放进一个统一模型，而非每项任务单训一个 policy。

### 3. 语义泛化
Web 知识和视觉语义可以帮助机器人处理训练集中稀疏出现的物体、关系和指令表述。这通常配合 [Data Flywheel](../concepts/data-flywheel.md) 来实现闭环性能提升；进一步地，[LWD](./lwd.md) 把这套闭环重写为车队级 offline-to-online RL，把部署中的失败与人为干预也变成 generalist VLA 的训练信号。

## 算法能力栈 (Algorithm Capability Stack)

根据 [embodied-ai-guide](../../sources/repos/embodied-ai-guide.md) 与 [xbotics-embodied-guide](../../sources/repos/xbotics-embodied-guide.md) 的总结，具身智能的完整算法栈包含：
- **感知层 (Vision & Perception)**: 2D/3D/4D 视觉、视觉提示 (Visual Prompting)、Affordance 学习；在大规模室内场景中，可辅以互联网视频重建得到的 **3D 场景理解** 监督（例如 [SceneVerse++](../entities/sceneverse-pp.md) 支持的 [3D 空间 VQA](../concepts/3d-spatial-vqa.md) / [VLN](../tasks/vision-language-navigation.md) 数据），缓解纯 2D 图文预训练在度量空间关系上的短板。
- **规划层 (Planning)**: 基于 LLM 的任务拆解与逻辑推理。
- **策略层 (Policy)**: VLA 基础模型，通常采用分层双系统架构（慢速高层语义 + 快速低层反应）。**SFT (Supervised Fine-Tuning)** 是将通用 VLM 适配到机器人特定任务的关键步骤。
- **执行层 (Action)**: [action-chunking](action-chunking.md)、[diffusion-policy](diffusion-policy.md) 或关节控制。

## 实战路径建议

根据 [xbotics-embodied-guide](../../sources/repos/xbotics-embodied-guide.md) 的路线图，VLA 的落地建议分为四个阶段：
1. **基础掌握**：熟悉 [lerobot](../entities/lerobot.md) 框架与基础 [imitation-learning](imitation-learning.md) 算法。
2. **数据飞轮**：建立自动化数据采集与标注流水线（[auto-labeling-pipelines](auto-labeling-pipelines.md)）。
3. **模型微调**：对 OpenVLA 或 Octo 等开源模型进行针对性 SFT。
4. **真机闭环**：结合 [action-chunking](action-chunking.md) 解决推理延迟，完成实物部署。VLA 的动作头也常借助 [生成式模型基础](../formalizations/generative-foundations.md) 中的 diffusion / flow / latent variable 视角理解。

## 工程瓶颈

### 1. 推理延迟
VLA 通常不是高频底层控制器，真机上常见 50ms 以上推理延迟，因此更适合输出 action chunk、目标位姿 or 中频命令，再由低层控制器执行。

### 2. 数据规模要求高
想要稳健泛化，通常需要大量多样化演示数据。十几条示教可以做 task-specific BC，但远不足以支撑通用 VLA。除跨机构机器人日志外，**人中心互联网视频**（经策展与交互标注，如 [HumanNet](../entities/humannet.md)）正在成为持续预训练的一种规模化来源，但其分布与真机仍不同，需要与 Sim2Real 与执行层栈联合评估。

「该补哪一层数据」的类目级选型框架见 [具身数据金字塔综述](../entities/paper-data-pyramid-embodied-manipulation.md)（arXiv:2607.24744）：真机 / UMI / Ego-Exo / 仿真 / 通用五层 × 可扩展性、机器人对齐等六维属性，并把 70+ VLA/WAM 的数据配方趋势（异构混合化、规模陡增、ego 数据主料化）统一解读。

另一条被系统讨论的路线是让 **视频模态大模型** 直接提供 **时序物理先验**，把「语义 + 动力学」从静态 VLM 中部分解耦出去，再用轻量动作头吸收机器人轨迹；代表叙述见 [mimic-video（VAM）](./mimic-video.md) 与论文中的 oracle 缩放实验读法。

### 3. 部署链路复杂
摄像头时间同步、图像预处理、prompt 模板、动作反归一化、GPU 推理和安全 fallback，任何一步都可能拖垮真机体验。工程上可把「传感 + 遥操作 + 异步 chunk 推理 + 本体命令」收到可复用的实时 I/O 编排层，例如 [RIO（Robot I/O）](../entities/robot-io-rio.md) 所代表的 **Node + 可切换中间件** 路线，以减少换硬件组合时的重写面（仍以具体任务 profiling 为准）。

**长程任务编排：** 当单段 VLA chunk 不足以覆盖「复位 → 移动 → 多轮操作 → 卸载」时，可用 **行为树** 显式调度策略 `LOAD/RESUME/STOP` 与确定性宏动作（关节/底盘）。开源锚点见 [Cyclo Intelligence](../entities/cyclo-intelligence.md) 与概念页 [行为树 × VLA 编排](../concepts/behavior-tree-vla-orchestration.md)。

**长程记忆增强（模型内）：** 相似观测在不同执行阶段需不同动作时，可在 VLA 视觉侧注入 **稀疏历史证据** 而非稠密帧堆叠或在线 VLM 子任务分解。[KEMO](../entities/paper-kemo-event-driven-keyframe-memory-vla.md)（arXiv:2606.23589）用 **运动学减速峰 + DINOv2 视觉去重** 选事件关键帧，经 **门控 cross-attention** 插拔进 **π₀.₅**，在真机双臂六项记忆依赖任务上相对无记忆基线 **TSR +23.6 pt**。[EventVLA](../entities/paper-eventvla-visual-evidence-memory.md)（arXiv:2606.20092）以 **基础视觉锚点 + 前瞻式 KEM** 在 **QwenOFT** 上端到端预测关键帧并 **拼接原始图像**；发布 **RoboTwin-MeM** 诊断基准，在 17 项仿真记忆任务与 4 项真机双臂任务上相对 SOTA 记忆 VLA 平均约 **+40%**（RoboTwin-MeM **75.2%**）。另一条路线是给时序 latent **显式物理目标**：[TemporalFlow-VLA](../entities/paper-temporalflow-vla.md)（arXiv:2608.26821，港科大广州/浙大/SFU/智元）用离线 **机器人表面时序流** 监督 **π₀.₅** 上两个 chunk 对齐 query（Q₈/Q₁₅），部署 **无几何/流估计**；RoboTwin **H=3** Randomized **87.5%**、LIBERO Long **96.60%**。当阶段变化 **视觉几乎不可见**（重复按键、指定次数擦拭）时，改记 **接触力历史**：[FM-VLA](../entities/paper-fm-vla.md)（arXiv:2607.18231，清华/微软研究院等）用冻结 **Force-VAE** 把整集腕部 wrench 压成 **K=8** token（+短窗状态）注入 π₀.₅ action expert，智元 G1 三项任务平均 **83.3%**、推理仅 **+3.3 ms**，显著优于短窗力（TA-VLA）与视觉记忆（π-MEM）。**3D 多视图路线**：[BridgeVLA++](../entities/paper-bridgevla-plusplus.md)（arXiv:2608.05042，CASIA 等）在 heatmap 对齐底座上加 **时间关键帧记忆 𝒯 + 空间初始几何记忆 𝒮**（patch-token 注入、动作头不变），RMBench **96.0%**（无记忆 base 18.9%）、RLBench **93.7%**，+9.2% 参数；代码与权重已开源。与「往大 VLA 上挂记忆」正交的一条线是 **紧凑全历史策略**：[Chronos](../entities/paper-chronos.md)（arXiv:2606.30318，HUST）把观测历史写成 **SSM 潜状态**（一 token/物理步），再以 **IMLE 粗先验 + 二阶加速度桥** 生成动作；RMBench **73.6%**（相对 π₀.₅ **+62.4 pt**、Mem-0 **+22.8 pt**，约 **0.3B**），真机双臂平均 **78%**，代码与 HF ckpt 已开源。**原生视频上下文** 路线见 [SimpleMemVLA](../entities/paper-simplememvla.md)（arXiv:2609.05533，清华/面壁 OpenBMB）：**不建专用记忆模块**，把 subsample 历史以 **plaintext 时间戳视频** 喂 **Qwen3.5-4B**，**sub-task span 隐状态** 条件 **DiT flow-matching** 动作头；RMBench **94.0**、RoboMME **88.3**、MIKASA **74.0**、RoboMemArena **63.6/72.1**，LIBERO **97.5** 无损；同骨干上 native context **88.3%** vs retrieval/compression/recurrent **31.5/22.6/20.6%**（RoboMME）；流式 prefill **1.02→0.68 s**；MIT 五基准训练/评测/权重已开源。另一条轴是把历史 **压缩进固定大小 fast weights** 而非显式帧记忆：[RoboTTT](../entities/paper-robottt-test-time-training-vla-context.md)（arXiv:2607.15275，NVIDIA GEAR）在 **GR00T N1.7** 内嵌 **TTT 层**，每步 visuomotor token 对 fast weights 做 **自监督梯度更新**，把上下文扩到 **8K 步**（约 5 min）且 **推理延迟不随上下文增长**；相对单步上下文基线报告约 **+87%** 长程装配完成分，并支持 **单次人视频 in-context 模仿** 与 **部署后在线自纠偏**（与 [TTT-Parkour](../entities/paper-notebook-ttt-parkour.md) 的仿真短时微调式 TTT 不同）。**零梯度结构化 ICL** 路线见 [StellaVLA](../entities/paper-stellavla-structured-icl-vla.md)（arXiv:2608.11671）：单次检索 **任务计划 + 子目标 + 2D/3D 运动** 示范，VLA-Arena overall **0.63**。

**测试时纠偏（模型外、免训练）：** 当已有成功 rollout 可复用、又不想更新大 VLA 时，[RTCF](../entities/paper-rtcf.md)（arXiv:2608.04527）用 **PMA** 按执行历史对齐记忆轨迹，再只叠 **低频运动残差** 到冻结 PI-FAST 提案；LIBERO 聚合 **86.4→88.4**、Long **61.6→68.6**，额外延迟中位约 **11 ms（CPU）**。与可训的 [DynaWM](../entities/paper-dynawm-vla-online-correction.md)（流匹配重写）及 [DreamSteer](../entities/paper-dreamsteer-vla-deployment-steering.md)（部署筛选）对照：RTCF 零参数、单次前向，但 **截至 2026-08 无公开代码**。

**部署期 hardware shift（可训 context · 失败 rollout）：** [Self-Adaptive VLA](../entities/paper-self-adaptive-vla.md)（arXiv:2609.30092，UMass / Genesis AI）在 **冻结 base VLA** 上 post-train **plug-in context encoder**：已知 shift 下 rollout 作 context、**预补偿专家动作** 作监督，**AdaLN** 注入单 token；测试时 **ensemble 多次失败 token** 逐步恢复 **actuation bias / joint encoder offset** 等漂移，四项精密任务报告恢复 base **>80%** 性能，新工位 **0/5→5/5**（Assemble Ring 案例）；**截至 2026-09-26 无公开代码**。

**真机精密在线 RL（更新权重）：** [VLA-Precision](../entities/paper-vla-precision.md)（arXiv:2609.04355，USTC）在 OpenPI 全参 SFT 后用 **ACoB** 非对称共自举做 Stage II 在线 RL，**ACoB-Stream** 闭环架构最高 **10.9×** 吞吐；九项精密化学任务平均 **98.3%**、**45.8 min/task**；Apache-2.0 全栈已开源。

## 适合放在系统中的哪一层

- **高层任务规划 / 中层动作生成**：适合
- **1kHz 力矩闭环控制**：通常不适合
- **和 WBC / impedance / skill library 结合**：当前更现实的真机方案
- **常见落地方式**：输出 [Action Chunking](./action-chunking.md) 或末端目标，再交给低层控制器和 [Safety Filter](../concepts/safety-filter.md) 执行

## 与 World Action Models（WAM）的关系

综述 *World Action Models*（arXiv:2605.12090）把典型 VLA 写作 **\(p(a \mid o, l)\)** 的语义条件策略，并指出其往往 **不显式滚未来物理状态**。当未来观测预测与动作生成在 **同一策略框架内耦合**、并以联合对象 **\(p(o', a \mid o, l)\)** 为训练目标时，文献中才归类为 **WAM**（含 Cascaded 与 Joint 两族）。入口概念页见 [World Action Models（WAM）](../concepts/world-action-models.md)。闭源产业侧 [Riemann-1.0](../entities/paper-riemann-1.md) 把 Joint 再收成 **动作优先全因果 AR**（先 \(a_t\) 再 \(z_t\)），同一模型兼任策略与仿真；真机对照表里 [G0.5](../entities/paper-galaxea-g05.md) 是其开源 VLA 对手。

*Bai et al., Embodied Robot Manipulation in the Era of Foundation Models*（arXiv:2512.22983）从 **功能角色** 而非模型家族组织操作文献：VLA 落在低层「输入建模 → 策略学习」管线，常与高层 LLM/MLLM 规划器、几何约束或 affordance 模块组合；详见 [基础模型时代具身操作综述](../entities/paper-embodied-manipulation-foundation-models-survey.md) 与配套 [Awesome-Robotics-Manipulation](https://github.com/BaiShuanghao/Awesome-Robotics-Manipulation)。

更早的具身 VLA 总览见 *Ma et al., A Survey on Vision-Language-Action Models for Embodied AI*（arXiv:2405.14093v8 / *IEEE TNNLS* 2026），把研究拆为组件、低层控制策略与高层任务规划器三线并汇编表 I–VIII 资源，详见 [VLA Survey](../entities/paper-vla-survey-embodied.md)。

[TOVS](../entities/paper-training-only-video-supervision.md) 是训练与部署解耦的例子：微调时让未来视频损失更新共享表征，部署移除视频专家，仅执行原有动作路径。分析此类策略时应分别记录训练目标和上线计算图。

[PhySpark](../entities/paper-physpark.md) 先对视频骨干做物理监督，再用50条示范/任务适配联合视频动作模型；RoboTwin 7任务单任务平均81.6→89.9%，另一个完全冻结视频骨干的动作模块对照42.4→51.0%。两协议设置不同，均为仿真，不代表真实机器人可直接部署。

## 部署经验后训练（post-training from experience）

[Dobot Nexus](../entities/dobot-nexus.md) 提供同一训练仓内的 BC、RECAP/ACP 与部署 Artifact，可用来核对策略配置、归一化统计及本体接口是否成套导出。

离线 SFT / BC 往往不足以覆盖真机 **分布偏移** 与 **接触/精细操作** 长尾失败。近年路线在预训练 VLA 之上，用 **自主 rollout + 人类干预 + 价值/优势信号** 做迭代提纯：

- **臂部为主：** RECAP、π\*0.6 等将部署轨迹转为 advantage-conditioned 微调；**[STEAM](../entities/paper-steam-advantage-modeling.md)**（arXiv:2606.29834）用 **专家帧对自监督时序偏移 + worst-of-N ensemble** 无标签估计帧级 advantage，再经 **CFGRL** 提纯 **π₀**，真机四任务较 BC **+16.2%–59%** 绝对成功率，[RLinf](https://github.com/RLinf/RLinf) 提供 LeRobot 三阶段管线；
- **零售人形系统配方（未开源）：** [DEED](../entities/paper-deed.md)（arXiv:2607.20345）在 G1-Edu + GR00T N1.6 薯片补货上，用 Data-Efficient 后训练把 naive SFT 从 **0%→32%**，再以文本 advantage 前缀适配 RECAP 到 **42%**；强调频率对齐/策展/视觉高亮，并警示第二轮自举漂移；
- **车队级：** [LWD](./lwd.md) 把成功/失败/干预统一进 offline-to-online replay；
- **人形全身：** [ROVE](../entities/paper-rove-humanoid-vla-intervention.md)（arXiv:2606.17011）指出 MoCap **全身 + 灵巧手接管** 含 **adaptation 噪声**，需 **三阶段标注 + OVE 状态价值 + 跨 embodiment 人类视频**，避免 HG-DAgger 式直接模仿干预。
- **人形全身 loco-manip 适配：** [HAF](../entities/paper-haf-humanoid-vla-adaptation.md)（arXiv:2608.16837）在冻结 flow-matching VLA 上，用 **HAF-VLA** 三阶段 action flow（locomotion+head → waist → manipulation）与 **HAF-Steer**（flow reversal + **DCT** 潜空间 **SAC**）适配天工 2.0/3.0 七项家庭长程任务，平均归一化任务分 **70.5%** vs π₀.₅ **53.3%**；**确认未开源**。
- **flow-VLA 保守 RL：** [Green-VLA](../entities/paper-greenvla-staged-vla-humanoid.md)（arXiv:2602.00919）在 **R2** 用 **Q 梯度轨迹修正回灌** 与 **初始噪声 actor**，在 WidowX 上较 R1 **+24%** 绝对成功率，适合与 on-policy PG 微调 flow 模型对照阅读。
- **产线真机 PPO on CFM-VLA：** [KinetIQ Ascend](../entities/kinetiq-ascend.md)（Humanoid, 2026）在 **BC 预训练 CFM 操作 VLA** 上用 **解耦 Thor 采样 / 云端 PPO**、**prefix-CFM 正则** 与 **稀疏奖励 + 在线 A/B 基线**，在双臂 **Alpha** 三项生产任务上用 **数天 robot-time** 报告 **42%–2× 吞吐** 与 **10–20× 失败率下降**；强调 **仅 RL 瓶颈阶段** 与 **车队部署后持续学习**。
- **语义–动作双频 RL：** [TEMPO](../entities/paper-tempo.md)（arXiv:2608.07314）冻结 VLM，对 semantic projection / action expert 分设 TD3 环并令动作侧更高更新频率；CALVIN ABC→D **SR5 81.7%**；截至入库日确认未开源。
- **同结果组 quality GRPO：** [Prism-GRPO](../entities/paper-prism-grpo.md)（arXiv:2608.17423）在 success+\(\lambda q\) 下把 all-success/all-failure 组拆成 execution-quality 谱，RoboTwin rollout 最多 **−56%**；基座 [SimpleVLA-RL](https://github.com/PRIME-RL/SimpleVLA-RL) 开源、Prism 补丁未单独发布。
- **阶段条件 GRPO：** [Temporal GRPO](../entities/paper-temporal-grpo.md)（arXiv:2608.13026）修结果驱动 VLA-RL 的**轨迹级信用混叠**——只在进入同一阶段的 rollout 之间比相对优势并写回对应区间；RoboTwin 宏平均 **75.8%**（+7.0 vs SimpleVLA-RL）；**确认未开源**，勿与 TGRPO 混名。
- **VLA↔RL 专家路由：** [RouteRLT](../entities/paper-routelt.md)（arXiv:2609.26467，IROS 2026 IARL）在 **冻结 SmolVLA** 上学习 **何时切换哪枚 phase RL specialist**，action-boundary manager 保证 mid-chunk 立即换控；LIBERO **92.22%**、真机 cable insertion **35.0%**；代码未列链接。
- **Chunk 策略自动接管：** [AutoIntervene](../entities/paper-autointervene.md)（arXiv:2608.07065）用 visual-action 支持分位数校准双向人机切换，把干预段变成选择性 DAgger；九项双臂真机上 R2 平均 **80%** 成功且操作员时间低于人工盯梢。
- **动态 execution horizon：** [AutoHorizon](../entities/paper-autohorizon.md)（arXiv:2602.21445，ECCV 2026）在 flow VLA test-time 读 action self-attention，为每 chunk 估计开环前缀长度；π0.5 + LIBERO 接近 static oracle，**Apache-2.0 代码已开源**。
- **Action-expert 证据 horizon：** [ChunkTrust](../entities/paper-chunktrust.md)（arXiv:2609.39754）用去噪速度谱 + 执行边界连续性作 **训练-free AHS**，可选 **QHA** 先验；RoboTwin2.0 / RoboCasa / 真机 π0.5 增益；**MIT 代码 + HF QHA 已开源**。
- **Tail 复用减 policy call：** [Action Upcycling](../entities/paper-action-upcycling.md)（arXiv:2609.34911）训练-free 执行 chunk tail（速度波动门控）；四 VLA/WAM × 三基准 **call 1.2–1.7×↓**、SR≥baseline；**Apache-2.0 已开源**。
- **全身触觉适配 VLA：** [Uni-VLaT](../entities/paper-uni-vlat.md)（arXiv:2609.35450，清华等）post-DiT 触觉锚 + 未来触觉/本体/视觉 latent 预测；G1 五任务 **75%** vs 无触觉 **32%**；**截至入库日无官方代码**。
- **离散 token 人形 VLA：** [Holo-M](../entities/paper-holo-m.md)（arXiv:2609.35709，地平线）四部件 tokenizer + 分组离散 diffusion；SIMPLE specialist **163/180**、generalist **143/180**；**代码待发布**。
- **Q-Planning**：**冻结 BC/VLA + 小型离策略 Q-chunking**；推理 **Q 加权平均** N 个 BC flow 采样；在线 **只微调 Q**、吸收失败 rollout；LIBERO-10 **93→99%**、双臂真机 stack-cups **40→90%**；**已开源**（见 [Q-Planning](../entities/paper-qplanning.md)，arXiv:2608.21204）
- **ARLI**：**异步 VLA + 延迟感知 DSRL**——用已承诺中间动作与 VLM 完成后的中间观测恢复近马尔可夫性；真机双臂 UR5e 三任务约 **40%→近 100%**（100–125 episode）；**确认未开源**（见 [ARLI](../entities/paper-arli.md)，arXiv:2608.23831）
- **端侧 π₀.₅ on Thor：** NVIDIA 官方 [OpenPi π₀.₅ on Jetson Thor](../entities/jetson-openpi-pi05-on-thor.md)（ModelOpt **FP8+NVFP4** + TensorRT，`pi05_libero` **~49 ms**）；第三方 [APXInf](../entities/apxinf.md)（[RLinf/APXinf-robo](https://github.com/RLinf/APXinf-robo)）把 OpenPI 端侧 **~278 ms** 压到 **~26 ms** 量级（FP8 + onestep；P50 **41.16 ms**），**OpenPI-compatible serve** + LIBERO-10 **92.2%**；与通用 vLLM/TensorRT-LLM **小 batch 实时** 目标错位，见 [VLA 部署指南](../queries/vla-deployment-guide.md)
- **云–边交错：** [VLA-ULAP](../entities/paper-vla-ulap.md)（arXiv:2609.18663）用 **~7.4M ULAP** 在 Orin Nano **19.9 ms** 预测 chunk，与远程 VLA 交错，保留 **95–97.5%** baseline SR 并减 **48.8–76.7%** cloud 调用。
- **固定 VLM 代理 ICL：** [GPT-Policy](../entities/paper-gpt-policy.md)（arXiv:2609.19138）context compiler + 约束 Cartesian adapter；GPT-6 Astra 真机十任务 in-context ablation；[cheng-haha/GPT-Policy](https://github.com/cheng-haha/GPT-Policy) 已开源。

选型时区分：**数据采集质量**（见 [Teleoperation](../tasks/teleoperation.md)）与 **后训练如何从次优经验中提取策略**（见 [Online vs Offline RL](../comparisons/online-vs-offline-rl.md)）。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant C as 机器人客户端
  participant S as serve_policy.py
  participant K as create_trained_policy
  participant W as WebsocketPolicyServer
  participant P as Policy
  participant M as 模型
  S->>K: 解析配置并加载检查点，装配输入输出变换
  K->>S: 返回 Policy
  S->>W: 注册策略并启动服务
  C->>W: 发送图像、状态和任务文本
  W->>P: 解包消息并调用 infer
  P->>M: 输入变换后调用 sample_actions
  M->>P: 返回动作块
  P->>W: 反归一化并返回动作
  W->>C: 打包并发送推理结果
```

以 OpenPI 的 WebSocket 推理为例，机器人端怎样执行动作取决于客户端，图截至服务端返回动作。

> 核对依据（2026-12-07，静态阅读）：[`Physical-Intelligence/openpi@215abfb2`](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) 的 [`scripts/serve_policy.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/serve_policy.py)、[`src/openpi/policies/policy_config.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/policy_config.py)、[`src/openpi/serving/websocket_policy_server.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/serving/websocket_policy_server.py)、[`src/openpi/policies/policy.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/policy.py)。

## 常见误区

- **误区 1：VLA 的实时性和传统控制器相当。**
  通常并非如此，必须认真处理推理频率和动作缓冲。
- **误区 2：VLA 可以在十条演示上学成通用能力。**
  通用能力依赖大规模、异构、多任务数据。
- **误区 3：VLA = 直接替代所有控制模块。**
  当前更可靠的工程做法仍是“VLA 负责语义与任务层，传统控制负责执行层”。
- **误区 4：LIBERO 高分等于产线可靠。**
  [GaP](../entities/paper-gap-graph-as-policy.md) 的 **VA** benchmark 显示 π₀.₅ 在 **小扰动 LIBERO** 上 **0.96**，在 **大位姿/排列变化** 列可跌至 **~0.20**；工业持久自动化需另看 [变体自动化](../concepts/variational-automation.md) 刻度与 **图式/agentic** 互补路线。
- **误区 5：VLA 端到端分数高 ⇒ System 2 认知完备。**
  [RoboBench](../entities/robo-bench.md) 显示 SOTA MLLM 在 **隐式指令、robot-view 感知、执行失败诊断** 等轴仍远低于人类；且 RoboBench 分与 **CALVIN/LIBERO** 下游 VLA 相关——选型 VLM 骨干时宜同时看 **操纵流水线认知诊断** 与 **控制基准**。
- **误区 6：VLM/VLA「会看」⇒ 能通过身体闭环行动。**
  [HumanCLAW](../entities/paper-humanclaw.md) 在 1,218 条 HSSD egocentric find–navigate–interact 回合上测 **冻结 VLM 的 action intelligence**；九款 SOTA VLM 最高 InteractSR 仅 **16.8%**，FindSR 与 NavSR/InteractSR 断崖暴露 **embodied self-awareness** 缺口——勿用静态 VQA 或桌面 VLA 分数外推全身决策能力。

## TacitVLA：训练推理监督与部署动作延迟解耦（2026）

[TacitVLA（arXiv:2610.17540）](../entities/paper-tacitvla.md) 通过掩蔽动作专家对当次推理文本的注意力，让推理目标继续训练 VLA 骨干表征，部署时却不必等待这段文本自回归生成；在需要记住历史子任务的 RoboMME / RMBench 中，仍在动作执行期间异步生成下一条账本。论文在 LIBERO 的动作就绪延迟从显式推理 495 ms 降至 147 ms（单 H100，成功率 73.5% vs 72.9%）；不同硬件部署须重新计时。详见[完整机制、Mermaid 流程与基准边界](../entities/paper-tacitvla.md)。

## 工程实践

- **推理与部署（原文数据）：** RT-2-PaLI-X-55B 经云端多 TPU 服务约 1–3 Hz、5B 约 5 Hz；OpenVLA bf16 约 15GB 显存、RTX 4090 上约 6 Hz（未做编译/推测解码）。需要更高频率时见下文 action chunk 与异步执行。
- **适配新机器人：** OpenVLA 用 10–150 条示教全量微调即可；**LoRA（r=32）** 与全量微调成功率相当（68.2% vs 69.7%）而只训约 1.4% 参数，单张 A100 约 10–15 小时；只训最后一层或冻结视觉编码器明显变差，视觉特征需适配目标场景。
- **量化：** int4 在其 BridgeData 任务上与 bf16 持平（71.9% vs 71.3%）、显存约 7GB；int8 因推理变慢偏离数据采集节拍反而掉点。
- **训练经验（OpenVLA §3.4）：** 微调视觉编码器、训练远多于 LLM 的 epoch（动作 token 精度超 95% 后真机仍提升）、224px 分辨率已够、固定学习率 2e-5。
- **选型提示：** 窄而灵巧的单指令任务，Diffusion Policy 类从零模仿仍可能更平滑；多物体、多指令、需语言落地的任务更适合微调 VLA（OpenVLA §5.2）。
- **与本页其余工程内容的衔接：** 数据飞轮、action chunk、异步控制与后训练见「实战路径建议」「工程瓶颈」「部署经验后训练」。

## 局限

- **不产生新技能：** 网络预训练不赋予新的运动能力，技能分布受限于机器人数据（RT-2 §5）。
- **算力与频率：** 大模型推理代价高，难以直接服务 50 Hz 级高频控制（OpenVLA §6 以 ALOHA 为例），原文建议量化、蒸馏、action chunking、推测解码等方向。
- **可靠性：** OpenVLA 在所测任务上通常仍 <90% 成功率；输入仅单图，无观测历史与本体感知。
- **可用底座少 / 设计问题未决：** RT-2 时期可用于构造 VLA 的开放 VLM 很少；VLM 规模、是否与网络数据 co-train、最佳视觉特征等在 OpenVLA 中留作开放问题。
- **评测范围：** 上述结论来自特定具身（Google robot、WidowX、Franka）与有限任务集，推广到其他平台需自行验证（推断）。
- 更多系统性误区见下文「常见误区」。

## 参考来源

- [EgoCraft](../entities/paper-egocraft.md) — 将人类第一视角视频按动作、视觉动力学和具身问答监督路由。

- [ARISE](../entities/paper-arise-stage-structured-skill-tree.md) — 在执行前用分阶段技能树审阅并改写冻结策略提议的末端轨迹。

- [ActAlign](../entities/paper-actalign.md) — 动作嵌入重建补充表征监督，特别关注相机和起始状态变化。

- [Physical Intelligence 官网技术文章索引](../../sources/sites/pi-website-technical-articles.md) — π₀ 至 π₀.₇ 的官方博客：动作表示、分层指令、知识隔离、实时执行、经验 RL、人视频迁移与伙伴部署。

- [wechat_pinkrobot_vla_evolution_hierarchical_2026-09-17.md](../../sources/blogs/wechat_pinkrobot_vla_evolution_hierarchical_2026-09-17.md) — PinkRobot：VLA 从动作 token 到分层具身智能体的演进综述
- [wechat_shenlan_robot_learning_five_paradigms.md](../../sources/blogs/wechat_shenlan_robot_learning_five_paradigms.md) — 深蓝具身智能：机器人学习五大范式中的多模态 / VLA 定位
- [wechat_shenlan_five_embodied_model_taxonomy.md](../../sources/blogs/wechat_shenlan_five_embodied_model_taxonomy.md) — 深蓝具身智能五大模型（VLM/VLN/VLA/VLX/WM）分类与协同链路
- [深蓝具身智能：2025 VLA 开源复现景观（微信公众号）](../../sources/blogs/wechat_shenlan_vla_github_repro_survey_2025.md) — OpenPI、VLA-Adapter、RLinf 等 11 项 GitHub 栈策展索引
- [sources/papers/rl_foundation_models.md](../../sources/papers/rl_foundation_models.md) — RT-1 / RT-2 / π₀ / Octo / TD-MPC2 综述
- [sources/papers/diffusion_and_gen.md](../../sources/papers/diffusion_and_gen.md) — π₀ 与生成式动作建模路线
- [Embodied-AI-Guide](../../sources/repos/embodied-ai-guide.md) — Lumina 社区具身智能百科全书，涵盖能力栈与仿真管线；门户见 [Lumina](../entities/lumina-embodied.md)
- [Xbotics-Embodied-Guide](../../sources/repos/xbotics-embodied-guide.md) — 工程实践导向，包含 VLA 实战路线图与数据飞轮建设
- [embodied-interview-qa](../../sources/repos/embodied-interview-qa.md) — 中文高频面试题库（卷三 VLA/IL）；站点见 [GitHub Pages 归档](../../sources/sites/embodied-interview-qa-github-io.md)
- [SceneVerse++](../../sources/repos/sceneverse-pp.md) — 互联网视频→3D 场景的大规模自动标注与 VQA/VLN 监督（补充空间推理数据来源）
- [RLDX-1](../../sources/repos/rldx-1.md) — RLWRLD 灵巧操作 VLA 仓库与技术报告归档
- Brohan et al., *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control*
- Black et al., *π₀: A Vision-Language-Action Flow Model for General Robot Control*
- Ye et al., *StarVLA-α: Reducing Complexity in Vision-Language-Action Systems* (2026)
- [sources/papers/star_vla.md](../../sources/papers/star_vla.md) — StarVLA 极简基准模型
- [sources/papers/being_h07.md](../../sources/papers/being_h07.md) — Being-H0.7 潜空间世界–动作模型
- [sources/papers/ros2smolvla_arxiv_2608_23320.md](../../sources/papers/ros2smolvla_arxiv_2608_23320.md) — ROS2SmolVLA：ROS 2 本地 SmolVLA × UR10e
- [sources/papers/fwbc_vla_arxiv_2609_03889.md](../../sources/papers/fwbc_vla_arxiv_2609_03889.md) — FWBC-VLA：无传感器接触残差 + 轮足全身补偿
- [sources/papers/minerva_libero_arxiv_2609_03715.md](../../sources/papers/minerva_libero_arxiv_2609_03715.md) — MINERVA：LIBERO 容量下限与 CPU 推理成本
- [sources/papers/ld4wam_arxiv_2608_22403.md](../../sources/papers/ld4wam_arxiv_2608_22403.md) — LD4WAM：运动对齐潜动力学 WAM
- [sources/papers/humannet.md](../../sources/papers/humannet.md) — HumanNet 百万小时人中心视频语料与 VLA 受控预训练对比
- [sources/repos/humannet.md](../../sources/repos/humannet.md) — HumanNet 项目页与 GitHub 索引
- [sources/papers/world_action_models_survey_2605.md](../../sources/papers/world_action_models_survey_2605.md) — WAM 综述与 Cascaded/Joint 分类
- [sources/papers/embodied_robot_manipulation_fm_survey_2512_22983.md](../../sources/papers/embodied_robot_manipulation_fm_survey_2512_22983.md) — 基础模型时代操作综述（规划 × 学习双轴）
- [sources/repos/awesome-robotics-manipulation.md](../../sources/repos/awesome-robotics-manipulation.md) — Awesome-Robotics-Manipulation 策展列表
- [sources/papers/pelican_unified_uei_arxiv_2605_15153.md](../../sources/papers/pelican_unified_uei_arxiv_2605_15153.md) — Pelican-Unified 1.0（UEI）技术报告 arXiv:2605.15153
- [sources/papers/pi07.md](../../sources/papers/pi07.md) — π₀.₇ 论文与官方博客归档
- [sources/repos/awesome-wam-openmoss.md](../../sources/repos/awesome-wam-openmoss.md) — Awesome-WAM 论文库
- [sources/repos/xiaomi-robotics-0.md](../../sources/repos/xiaomi-robotics-0.md) — Xiaomi-Robotics-0 官网 / GitHub / arXiv 归档
- [sources/papers/ucag_p_arxiv_2608_26058.md](../../sources/papers/ucag_p_arxiv_2608_26058.md) — UCAG-P 相机系锚点几何预训练（arXiv:2608.26058）
- [sources/sites/xiaomi-robotics-1.md](../../sources/sites/xiaomi-robotics-1.md) — Xiaomi-Robotics-1 品牌站 / 技术报告 PDF 归档
- [sources/papers/xiaomi_robotics_1_arxiv_2607_15330.md](../../sources/papers/xiaomi_robotics_1_arxiv_2607_15330.md) — Xiaomi-Robotics-1 arXiv:2607.15330 论文归档
- [sources/papers/mimic_video_arxiv_2512_15692.md](../../sources/papers/mimic_video_arxiv_2512_15692.md) — mimic-video：Video-Action Model 与 VLA 对照的 arXiv:2512.15692 摘录
- [sources/papers/defi_arxiv_2604_16391.md](../../sources/papers/defi_arxiv_2604_16391.md) — DeFI：解耦前向/逆动力学预训练的 arXiv:2604.16391 摘录
- [sources/courses/nvidia_sim_to_real_so101_isaac.md](../../sources/courses/nvidia_sim_to_real_so101_isaac.md) — GR00T N1.6 + 语言条件操作臂 post-training 官方教程
- [sources/papers/rove_arxiv_2606_17011.md](../../sources/papers/rove_arxiv_2606_17011.md) — ROVE：人形 VLA 干预轨迹 RL 后训练（arXiv:2606.17011）
- [sources/papers/haf_arxiv_2608_16837.md](../../sources/papers/haf_arxiv_2608_16837.md) — HAF：层次 action flow + 频谱潜空间 RL 适配通才 VLA 到人形 loco-manipulation（arXiv:2608.16837）
- [sources/papers/greenvla_arxiv_2602_00919.md](../../sources/papers/greenvla_arxiv_2602_00919.md) — Green-VLA：五阶段 VLA + 统一动作 + R2 对齐（arXiv:2602.00919）
- [sources/papers/last_hd_arxiv_2606_23685.md](../../sources/papers/last_hd_arxiv_2606_23685.md) — LaST-HD：潜式物理推理 + OOL Glove 人手→机器人 VLA（arXiv:2606.23685）
- [sources/repos/cyclo_intelligence.md](../../sources/repos/cyclo_intelligence.md) — ROBOTIS Cyclo Intelligence：BT 编排 LeRobot/GR00T VLA 真机栈
- [sources/papers/lingbot_vla_arxiv_2601_18692.md](../../sources/papers/lingbot_vla_arxiv_2601_18692.md) — LingBot-VLA 1.0：2 万小时双臂务实 VLA（arXiv:2601.18692）
- [sources/repos/lingbot-vla.md](../../sources/repos/lingbot-vla.md) — LingBot-VLA 1.0 官方仓库与 4B 权重入口
- [sources/papers/lingbot_vla_v2_tech_report.md](../../sources/papers/lingbot_vla_v2_tech_report.md) — LingBot-VLA 2.0：6 万小时数据管线 + MoE + Dual-Query 蒸馏（arXiv:2607.06403）
- [sources/repos/lingbot-vla-v2.md](../../sources/repos/lingbot-vla-v2.md) — LingBot-VLA 2.0 官方仓库与权重入口
- [sources/papers/harness_vla_arxiv_2607_08448.md](../../sources/papers/harness_vla_arxiv_2607_08448.md) — Harness VLA：冻结 VLA 作接触原语 + 记忆增强 agentic harness（arXiv:2607.08448v3）
- [sources/papers/embodiedskills_arxiv_2609_01281.md](../../sources/papers/embodiedskills_arxiv_2609_01281.md) — EmbodiedSkills：guarded AgentLoop + 可执行 skill contract（arXiv:2609.01281）
- [sources/papers/fm_vla_arxiv_2607_18231.md](../../sources/papers/fm_vla_arxiv_2607_18231.md) — FM-VLA：Force-VAE 力觉长程记忆（arXiv:2607.18231）
- [sources/papers/chronos_arxiv_2606_30318.md](../../sources/papers/chronos_arxiv_2606_30318.md) — Chronos：全历史 SSM + IMLE + 二阶桥（arXiv:2606.30318）
- [sources/papers/robointer_1_5_arxiv_2607_18709.md](../../sources/papers/robointer_1_5_arxiv_2607_18709.md) — RoboInter1.5 中间表示套件（arXiv:2607.18709）
- [sources/repos/rpent.md](../../sources/repos/rpent.md) — RPent：Harness VLA 官方 agent 运行时
- [sources/papers/lehome_learning_to_fold_arxiv_2606_27163.md](../../sources/papers/lehome_learning_to_fold_arxiv_2606_27163.md) — Learning to Fold：π₀.₅ + AWR/RECAP 异步 RL 叠衣全链路（arXiv:2606.27163）
- [sources/repos/lehome_solution.md](../../sources/repos/lehome_solution.md) — LeHome 方案开源仓与 HF 权重入口
- [sources/papers/deed_arxiv_2607_20345.md](../../sources/papers/deed_arxiv_2607_20345.md) — DEED：G1-Edu + GR00T N1.6 零售补货后训练（arXiv:2607.20345）
- [sources/papers/da_nav_arxiv_2607_11638.md](../../sources/papers/da_nav_arxiv_2607_11638.md) — DA-Nav：方向感知城市尺度 VLN（arXiv:2607.11638）
- [sources/papers/fsd_vln_arxiv_2607_08359.md](../../sources/papers/fsd_vln_arxiv_2607_08359.md) — FSD-VLN：空中长程 VLN 快慢双系统（arXiv:2607.08359）
- [sources/papers/green_for_go_vla_nav_grounding_arxiv_2607_05122.md](../../sources/papers/green_for_go_vla_nav_grounding_arxiv_2607_05122.md) — Green for Go：冻结导航 VLA 绿/红视觉接地（arXiv:2607.05122）
- [sources/papers/crosstracer_arxiv_2608_06688.md](../../sources/papers/crosstracer_arxiv_2608_06688.md) — CrossTracer：像素轨迹残差跨本体导航（arXiv:2608.06688）


### 人类数据驱动的人形控制

- [VioLA：从人类数据学习人形通用控制](../entities/paper-viola-human-data-control.md) — human/robot 共享动作潜空间，预测身体与手部潜变量并由冻结控制器执行。

## 关联页面

- [AlphaBrain 2.0](../entities/paper-alphabrain-2.md)：统一80D动作接口、外部空间提示、快权重记忆与去噪不确定性；已公开 RoboCasa365 eval-only 推理评测仓（未启 SynapMem），HF 权重匿名访问 401、无训练代码。

- [位置词与无抓取运动数据](../entities/paper-location-words-vla.md) — 交换目标位置，检查路径记忆捷径与运动数据覆盖的交互。

- [SuTaR](../entities/paper-sutar.md) — 训练时用代理搜索和验证形成触觉残差监督，部署直接运行适配后的策略。

- [RoLT：稀疏动作文本](../entities/paper-rolt.md) · 双时刻输入，普通文本输出，与同设置 OFT 头对照。

- [面向数字与物理环境多模态智能体的系统一决策模型](../entities/paper-vlx-decide.md)
- [面向嵌入式 VLA 的硬件感知闭环评测](../entities/paper-vla-hil.md)

- [What Transfers to Action](../entities/paper-what-transfers-to-action.md)：分别检验骨干操作问答成绩与下游闭环成功率、内部特征与动作之间的关系。

- [ARISE](../entities/paper-arise.md)：用 AR 在执行前预览并修正策略动作，形成干预数据。

- [WAX](../entities/paper-wax.md)：共享末端动作空间并分本体适配，核对跨本体评测划分。

- [SageVLA-A2](../entities/paper-sagevla-a2.md)：统一长视觉历史、推理与动作，并以流匹配解码控制。

- [Anvil-1](../entities/anvil-rt.md)：Jetson 上的 π₀.₅ 量化推理；区分单动作块和完整闭环延迟。

- [LongContextVLA](../entities/paper-longcontextvla.md)：缓存历史帧特征并监督显式时间推理；长上下文时延与真机成绩分别测量。

- [CogACT2](../entities/paper-cogact2.md)：用相机坐标统一异构机器人示范，并以静态图像几何生成动作预训练监督。

- [CLARE：VLA 持续学习](../entities/paper-clare-continual-vla.md) — 冻结基座，按观测逐层路由；分开评估初学与遗忘。

- [Robot Policies：从模仿学习到 Token VLA](../overview/robot-policies-il-to-token-vla.md) — 课程笔记入口，连接学习信号、动作表示、控制器与 VLA 调度；原讲座出处已确认，课件全文待核读。
- [VLA 演进简史：从 SayCan / RT-1 到 MolmoAct 2（Khushi 长文阅读坐标）](../overview/vla-history-rt1-to-molmoact-technology-map.md) — 十个模型的时间线与动作表示三条路线

- [VLA-Rolling](../entities/paper-vla-rolling.md) — 冻结 flow-matching VLA 的动作尾部复用，降低去噪步数与推理延迟

- [Discrete Forcing](../entities/paper-discrete-forcing.md) — 以离散 token 先定动作结构、再用连续 flow refinement 输出高精度动作；LIBERO 上两次 action-expert 前向达到 97.6%。
- [AI 架构地图](../overview/ai-architecture-map.md) — VLA 在六支函数族中的决策层位置
- [2026-10-15 具身新论文 31 篇技术地图索引](../overview/embodied-papers-2026-10-15-31-digest-map.md) — 其中多篇 VLA 适配、恢复与加速论文的入口
- [2026-10-17 具身新论文 36 篇技术地图索引](../overview/embodied-papers-2026-10-17-36-digest-map.md) — 纠错学习、WAM、接触操作与导航等 36 篇论文的独立详情入口
- [人形认知可靠性鸿沟](../concepts/humanoid-cognitive-reliability-gap.md) — VLA 已会抓 vs 仍缺情境常识、长时记忆与「暂停优先」
- [具身三层控制架构](../concepts/embodied-three-layer-control-architecture.md) — VLA 常居「大脑层」；与 MPC/WBC、反射安全链的分工
- [NeuroVLA](../entities/paper-neurovla.md) — 皮层–小脑–脊髓式脑启发 VLA（AlphaBrain 开源）
- [Imitator Game](../entities/paper-imitator-game.md) — 字幕条件 VLA vs 人视频条件：L3 功能替代与未见任务零样本都弱（arXiv:2608.22301）
- [HOST](../entities/paper-host-one-shot-human-video.md) — 人视频 one-shot 不改 VLA 权重；先预测机器人未来观测再出动作（arXiv:2607.20033）
- [具身智能高频面试题库](../entities/embodied-interview-qa.md) — 卷三 VLA/IL 面试速查（短答案 + 频次）；深读仍以本页与实体为准
- [机器人学习五大范式](../comparisons/robot-learning-five-paradigms-taxonomy.md) — VLA 作为多模态学习信号主线，与 IL / RL / LfV / 持续学习对照
- [FB / BFM-Zero / INTACT / Mimic / VLA 任务空间表征对比](../comparisons/fb-bfm-zero-intact-mimic-vla-task-space.md) — VLA 作为任务球上的稀疏语义投影；OOD 勿只归因数据量
- [五大具身模型分类（VLM/VLN/VLA/VLX/WM）](../comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md) — 感知→导航→执行→推演递进框架
- [统一机器人学习综述](../entities/paper-unified-robot-learning-survey.md) — 表征–VLA–WM 六种耦合；TMLR 2026
- [Query：具身大模型分类学选型闭环知识链](../queries/embodied-fm-taxonomy-loop.md) — VLA 是五层选型闭环的 **③ 动作执行层**：全模态+本体状态 → 关节/末端控制量，也是「泛化 ↔ 实时带宽」矛盾最尖锐的一层
- [WAM / VLA / 跨本体 9 篇技术地图](../overview/wam-vla-cross-embodiment-9-papers-technology-map.md) — Zero-WAM / StreamPI / UCAG-P / MA-VLA 等接口显式化盘点
- [GVLA（夹爪感知 VLA）](../entities/paper-gvla-gripper-aware-vla.md) — MiGA 103K 五类夹爪 + dual MoA；ECCV 2026；数据已 HF 发布（arXiv:2608.24603）
- [VLA 开源复现景观（2025）](../overview/vla-open-source-repro-landscape-2025.md) — GitHub 高可见项目按复现目标分组
- [具身 Infra 2026 全景](../overview/embodied-infra-2026-panorama.md) — 闭环周转时间 vs 单点模型分
- [Query：具身时代 SLAM 精华与糟粕](../queries/slam-second-spring-embodied.md) — 深蓝沙龙：VLA 是 BC，Planning 不会随参数自动出现
- [VLN 四范式复现路径](../overview/vln-open-source-repro-paradigms.md) — 导航域 Uni-NaVid 等（与 UniVLA 操作栈区分）
- [Uni-LaViRA](../entities/paper-uni-lavira.md) — training-free 导航 agent：主张导航可落在 MLLM 输出流形内，对照「堆轨迹训导航 VLA」
- [DA-Nav](../entities/paper-da-nav.md) — 城市尺度方向感知 VLN：图像平面网格 + CoT 恢复（对照连续 waypoint / NaVILA）
- [FSD-VLN](../entities/paper-fsd-vln.md) — 空中 VLN 快慢双系统：GR00T N1 骨干 + VLSF（仿真、未开源）
- [Green for Go](../entities/paper-green-for-go-vla-nav-grounding.md) — 冻结 OmniVLA 的绿/红可通行 overlay（对照 Green-VLA；未开源）
- [CrossTracer](../entities/paper-crosstracer.md) — 像素轨迹残差做跨本体导航（NaviTrace；宣称开源 / 待核实）
- [深度学习基础](../concepts/deep-learning-foundations.md)
- [Foundation Policy（基础策略模型）](../concepts/foundation-policy.md)
- [仿生多模态机器人综述（Science Robotics 2026）](../entities/paper-bioinspired-multimodal-robotics.md) — 展望中将 VLA/世界模型等纳入多模态切换与环境适配的计算智能侧
- [π₀ (Pi-zero) 策略模型](./pi0-policy.md) — 结合 Flow Matching 的最新 VLA 突破
- [DexHoldem](../entities/paper-dexholdem.md) — 真机扑克：预训练 VLA 领先任务 IL，但 SPSR 仍只有 47.5%
- [π₀.7（Pi-zero 0.7）通才 VLA](./pi07-policy.md) — Physical Intelligence 2026 通才模型与多模态提示条件路线
- [Perceptron Isaac 0.5](../entities/perceptron-isaac-05.md) — 36B 稀疏开源通才；视频小时置换 teleop 的 scaling law（部分开源）
- [StarVLA](./star-vla.md) — 基于 Qwen3-VL 的极简 VLA 基准
- [LingBot-Map](./lingbot-map.md) — 为 VLA 提供几何背景的流式 3D 基础模型
- [LingBot-VLA](../entities/lingbot-vla.md) — Robbyant 务实 VLA 1.0（4B、双臂 2 万小时、GM-100）
- [LingBot-VLA 2.0](../entities/lingbot-vla-v2.md) — Robbyant 务实 VLA 基础模型（6B、全身统一动作、真机部署链）
- [3D 空间 VQA](../concepts/3d-spatial-vqa.md) — 视觉–语言模型的度量空间推理任务
- [RoboBench](../entities/robo-bench.md) — MLLM 作为操纵流水线 **embodied brain** 的五维认知诊断；与 CALVIN/LIBERO VLA 相关
- [HumanCLAW](../entities/paper-humanclaw.md) — 冻结 VLM 全身 egocentric action intelligence benchmark（HSSD 1,218 episodes；Apache 2.0 harness 已开源）
- [视觉–语言导航（VLN）](../tasks/vision-language-navigation.md) — 语言条件下的室内导航基准任务
- [SceneVerse++](../entities/sceneverse-pp.md) — 网页规模 3D 场景理解数据集与自动标注管线参照
- [Embodied Scaling Laws (具身规模法则)](../concepts/embodied-scaling-laws.md) — 数据规模与模型性能的关系
- [RynnBrain 1.1](../entities/paper-rynnbrain-1-1.md) — 具身预训练脑 + 跨本体统一动作空间 VLA
- [ACE-Brain-0.5](../entities/paper-ace-brain-0-5.md) — 统一具身脑：感知–规划–动作–进度闭环 + SSR+
- [PhysBrain 1.5](../entities/paper-sa-2512-16793-physbrain-human-egocentric-data-as-a-bridge-from.md) — 统一 token 具身理解 / ActionPiece / 未来态预测 + 28 benchmark EvalKit
- [Auto-labeling Pipelines (自动化标注)](./auto-labeling-pipelines.md) — 构建大规模 VLA 数据集的基石
- [Foundation Policy Alignment (策略对齐)](../formalizations/foundation-policy-alignment.md) — 跨形态知识共享的形式化
- [Unified Multimodal Tokens (统一 Token)](./unified-multimodal-tokens.md) — 现代 VLA 的架构趋势
- [Action Tokenization (动作分词)](../formalizations/vla-tokenization.md) — VLA 将动作离散化的数学过程
- [Cross-modal Attention (跨模态注意力)](../formalizations/cross-modal-attention.md) — VLA 实现视-语-控对齐的底层机制
- [Manipulation](../tasks/manipulation.md)
- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [DPC](../entities/paper-dpc.md) — 去掉冻结运动接口、直接输出 G1 关节 PD 的产业反对命题（未开源）
- [DyPES-VLA](../entities/paper-dypes-vla.md) — 共享动力学先验 + 本体特化 MoE 跨本体 VLA（arXiv:2608.06374）
- [ReflexVLA](../entities/paper-reflexvla.md) — 延迟感知动态操纵 1B VLA + ReflexBench；代码待开放（arXiv:2608.14379）
- [DeicticVLA](../entities/paper-deicticvla.md) — LI/VLI/VI 三模式 click→mask 统一 π₀ 策略；LIBERO 子集系统对照 VP/MP 与两阶段训练（arXiv:2608.28108；未开源）
- [ARLI](../entities/paper-arli.md) — 异步 VLA 延迟感知 RL 后训练；中间已承诺动作 + 中间观测条件 DSRL（arXiv:2608.23831；确认未开源）
- [SmoothRL](../entities/paper-smoothrl.md) — 异步 chunk 环内 value-gradient 在线 RL 微调 π₀.₅（arXiv:2608.29768；项目页 2026-09-04 已上线，仍未开源）
- [Real-Time EXPO-FT](../entities/paper-real-time-expo-ft.md) — EXPO-FT + 慢 VLA 提案 / 快 edit / Q 选 chunk 的实时 RL 微调（arXiv:2609.18207；待发布）
- [Universal Post-Training for Robotics](../concepts/universal-post-training-robotics.md) — Perry Dong 框架：VLA 预训练后需通用 RL 配方 + 标准协议（EXPO-FT 案例）
- [GR00T Drifting Action Head](../entities/paper-groot-drifting-action-head.md) — GR00T N1.7 单步 action head 速度–成功率审计（arXiv:2609.18108；LeRobot fork 已开源）
- [六条路线的窟窿](../queries/embodied-six-routes-holes.md) — VLA 的数据/实时/记忆/最后一毫米卡点与「RL 作后训练」坐标
- [AdvDex](../entities/paper-advdex.md) — 人手/灵巧手 JAAS 统一动作空间；确认未开源（arXiv:2608.14028）
- [PRM-as-a-Judge](../entities/paper-prm-as-a-judge.md) — 冻结 PRM 过程评测套件；工具仓已开源（arXiv:2608.14284）
- [Action Chunking](./action-chunking.md)
- [Diffusion Policy](./diffusion-policy.md)
- [Behavior Cloning](./behavior-cloning.md)
- [RoboTwin 2.0](../entities/robotwin.md) — 具身智能自动化数据生成平台
- [Lumina 具身智能社区](../entities/lumina-embodied.md) — Talks / Guide 社区雷达（与 Embodied-AI-Guide 同源）
- [LeRobot](../entities/lerobot.md) — Hugging Face 具身智能全栈框架
- [LLM 机器人控制接口](../concepts/llm-robotics-control-interfaces.md) — 通用 LLM 监督预训练 VLA 的评测结论（Embody）
- [Embody](../entities/anthropic-embody.md) — Anthropic 对 MolmoAct 的 LLM 监督评测床
- [LW BENCHHUB TOUR](../entities/lw-benchhub-tour.md) — EnvHub 把 SmolVLA 接到光轮双臂厨房仿真；自过滤飞轮对照
- [ROS2SmolVLA](../entities/paper-ros2smolvla.md) — ROS 2 本地 SmolVLA × UR10e；代码/数据/权重已开源（arXiv:2608.23320）
- [Indi](../entities/paper-indi.md) — 行为意图蒸馏进 VLA 解码器（arXiv:2608.23478；未开源）
- [GlanceWAM](../entities/paper-glancewam.md) — 异步 WAM 想象，动作头 48 ms（arXiv:2608.23927；已开源）
- [OpenWAM](../entities/paper-openwam.md) — 模块化 WAM 预训练栈与 OpenWAM-α（arXiv:2609.07398；已开源）
- [ECoT](../entities/paper-ecot.md) — 具身思维链奠基（CoRL 2024；arXiv:2407.08693；已开源）
- [Fast ECoT](../entities/paper-fast-ecot.md) — ECoT 推理加速（arXiv:2506.07639；已开源）
- [M3](../entities/paper-m3-modality-masking.md) — 双臂 VLA 训练期模态遮蔽（arXiv:2608.22419；未开源）
- [LD4WAM](../entities/paper-ld4wam.md) — 运动对齐潜动力学桥接人视频与 Joint WAM；确认未开源（arXiv:2608.22403）
- [LAWA](../entities/paper-lawa.md) — 潜动作作测试时未来意图；相对 Joint-WAM 延迟 −42.9%（arXiv:2608.24882；代码待发布）
- [LeTools](../entities/letools.md) — 乐聚 Kuavo 官方 LeRobot/VLA 胶水与技能编排
- [Gemini Robotics](../entities/gemini-robotics.md) — DeepMind 闭源全身 VLA + 可调用 ER 2（GR2）
- [OpenVLA](../entities/paper-openvla.md) — 开源 Prismatic VLA 与 LoRA/OFT 微调
- [Dita](../entities/paper-dita-scaling-diffusion-transformer-vla.md) — in-context 扩散 Transformer VLA；OXE + 10-shot Franka（RoboDita/Dita 已开源）
- [Arcadia](../entities/paper-arcadia.md) — 共享 VLN/VLA 骨干 + Sim-from-Real；G1 操作 27/100（部分开源）
- [NVIDIA SO-101 Sim2Real 实验 workflow](../entities/nvidia-so101-sim2real-lab-workflow.md) — GR00T N1.6 教程级 VLA + 四类 sim2real 策略对照
- [RLDX-1](../entities/rldx-1.md) — 多流扩散动作头 + 可选触觉/力矩与 RTC 推理栈的工程参考
- [RIO（Robot I/O）](../entities/robot-io-rio.md) — 跨形态实时采集与 VLA 闭环部署的模块化 I/O 栈（RSS 2026）
- [Xiaomi-Robotics-0](../entities/xiaomi-robotics-0.md) — 小米开源 VLA：异步 chunk 执行与后训练技巧的系统叙述
- [UCAG-P](../entities/paper-ucag-p.md) — 相机系腕/抓取锚点几何预训练；人手直接进共享动作空间（arXiv:2608.26058；代码待发布）
- [Xiaomi-Robotics-1](../entities/xiaomi-robotics-1.md) — 小米 **100k h UMI 预训练** 具身基座 VLA 与 scaling 实证
- [Query：VLA 真机部署指南](../queries/vla-deployment-guide.md)
- [Query：操作 VLA 与视频-动作架构选型](../queries/manipulation-vla-architecture-selection.md)
- [Query：VLA 与低级关节控制器融合架构](../queries/vla-with-low-level-controller.md)
- [Safety Filter](../concepts/safety-filter.md)
- [LWD（Learning while Deploying）](./lwd.md) — VLA generalist 策略的车队级 offline-to-online RL 后训练框架
- [ROVE（人形 VLA 干预后训练）](../entities/paper-rove-humanoid-vla-intervention.md) — 次优 MoCap 接管轨迹的 OVE + advantage conditioning（arXiv:2606.17011）
- [HAF（人形 VLA 层次 flow + 频谱 RL）](../entities/paper-haf-humanoid-vla-adaptation.md) — 三阶段 action flow + DCT 潜空间 SAC 适配天工 loco-manipulation（arXiv:2608.16837，未开源）
- [Green-VLA（分阶段 VLA 与人形部署）](../entities/paper-greenvla-staged-vla-humanoid.md) — DataQA + 语义统一动作 + IQL/噪声 RL 的 R2 对齐（arXiv:2602.00919）
- [JoyAI-RA 0.5（双动作对齐 VLWA）](../entities/paper-joyai-ra-05.md) — LAC-WM + 130-D 规范动作 + 内–外环 RL；AgiBot 真机人视频缩放（arXiv:2608.05674；未开源）
- [Harness VLA（冻结 VLA + 记忆增强 harness）](../entities/paper-harness-vla.md) — 固定原语库编排 `vla_act`；LIBERO-Pro / RoboCasa365 / RoboTwin C2R（arXiv:2607.08448v3，[RPent](https://github.com/RLinf/RPent)）
- [EmbodiedSkills（AgentLoop + skill contract）](../entities/paper-embodiedskills.md) — Qwen3-VL guarded runtime + OpenPI/π₀.₅；RoboTwin **86.20%**、LIBERO **97.40%**（arXiv:2609.01281，[已开源](https://github.com/DCDmllm/EmbodiedSkills)）
- [RoboFoundry（System-as-Policy 自进化）](../entities/paper-robofoundry.md) — 冻结 FM，演化 context+skill 支撑系统；EmbodiedBench Avg **78.0**、RoboMemArena **53.5/72.8**、LIBERO-PRO SOTA 级（arXiv:2609.32862；项目页截至入库日未列代码）
- [RoboDawn（冻结 VLM + 语义命令 ICL）](../entities/paper-robodawn.md) — **零 robot 训练**；RoboTwin C2R **73.6%** 1-shot、RoboDojo **47.17%**；710 episode 可回放（arXiv:2609.22966，[已开源](https://github.com/Hugo-AGI/RoboDawn)）
- [AtomicVLA（原子技能 SG-MoE）](../entities/paper-atomicvla.md) — 统一 plan/skill/action + routing 持续扩技能；LIBERO-LONG **+10%** vs π₀（arXiv:2603.07648，[已开源](https://github.com/zhanglk9/AtomicVLA)）
- [RoboHarness（异构策略编排）](../entities/paper-robo-harness.md) — VLA+RL+TAMP 能力边界路由与 Memory Bridge；LIBERO-LoHo 95.2%（arXiv:2607.18060；仓暂为项目页镜像）
- [FM-VLA（力觉长程记忆）](../entities/paper-fm-vla.md) — Force-VAE 压缩 wrench 历史注入 π₀.₅；接触计数任务平均 83.3%、+3.3 ms（arXiv:2607.18231）
- [KEMO（事件关键帧视觉记忆）](../entities/paper-kemo-event-driven-keyframe-memory-vla.md) — 运动学峰 + DINOv2 去重选帧插拔 π₀.₅（arXiv:2606.23589）
- [EventVLA（视觉证据记忆）](../entities/paper-eventvla-visual-evidence-memory.md) — 前瞻 KEM + 原始关键帧缓冲；RoboTwin-MeM（arXiv:2606.20092）
- [RePlanMem-VLA](../entities/paper-replanmem-vla.md) — 利用相邻重规划在重叠动作上的分歧，触发有界视觉关键帧记忆（arXiv:2610.22556）。
- [Chronos（全历史 SSM + 二阶动作桥）](../entities/paper-chronos.md) — 紧凑非马尔可夫策略；RMBench 73.6%、真机 78%（arXiv:2606.30318）
- [SimpleMemVLA（原生视频上下文记忆）](../entities/paper-simplememvla.md) — Qwen3.5 时间戳视频 + sub-task 条件 DiT；四套记忆基准 SOTA、LIBERO 97.5（arXiv:2609.05533，[已开源](https://github.com/OpenBMB/SimpleMemVLA)）
- [BridgeVLA++（3D heatmap + 时空记忆）](../entities/paper-bridgevla-plusplus.md) — 𝒯/𝒮 记忆；RMBench 96.0%、RLBench 93.7%（arXiv:2608.05042）
- [RTCF（免训练检索纠偏）](../entities/paper-rtcf.md) — PMA + 低频残差；LIBERO Long 61.6→68.6（arXiv:2608.04527；无公开代码）
- [DreamWAM（beyond-RGB Joint WAM）](../entities/paper-dreamwam.md) — 训练多视图未来、部署 RGB-only；LIBERO-Plus 75.47%（arXiv:2608.04996）
- [FACT（失败感知因果 WAM）](../entities/paper-fact.md) — 失败轨迹教后果；RoboTwin 87.5%、真机 +scoring 92%（arXiv:2608.10232；已开源）
- [Flex-π（多流算力柔性 WAM）](../entities/paper-flex-pi.md) — RGB/DINO/pointmap 联合；单 ckpt 56 组合 action-only↔full joint；真机 YAM ID 完成度 83.0%（arXiv:2608.10860；代码、权重与数据已公开）
- [Neural Introspection Gating](../entities/paper-neural-introspection-gating.md) — logit-margin 门控 VLA KV 缓存；LIBERO-Long 收回盲缓存掉点（arXiv:2608.10824；IROS 2026）
- [RoboInter1.5（中间表示套件）](../entities/paper-robointer-1-5.md) — Data/VQA/VLM/VLA + IR 条件 World；部分开源（arXiv:2607.18709）
- [Learning to Fold（LeHome 2026）](../entities/paper-lehome-learning-to-fold.md) — π₀.₅ + AWR/RECAP 异步 RL 与真机 DAgger；仿真 1st / 真机 2nd；全链路开源（arXiv:2606.27163）
- [DEED](../entities/paper-deed.md) — G1-Edu + GR00T N1.6 零售补货：Data-Efficient + RECAP（未开源，arXiv:2607.20345）
- [KinetIQ Ascend（真机 CFM-VLA PPO 后训练）](../entities/kinetiq-ascend.md) — 产线双臂人形操作 RL 工程栈与三项任务结果（Humanoid, 2026）
- [TEMPO（VLA 双频 RL 后训练）](../entities/paper-tempo.md) — 冻结 VLM + 语义/动作双 TD3 环；CALVIN SR5 81.7%（arXiv:2608.07314；未开源）
- [Prism-GRPO（同结果组 quality）](../entities/paper-prism-grpo.md) — execution quality 回收退化 GRPO 组；rollout −56%（arXiv:2608.17423）
- [Temporal GRPO（阶段条件信用）](../entities/paper-temporal-grpo.md) — 结果 GRPO 按阶段写回优势；RoboTwin 75.8%（arXiv:2608.13026；未开源）
- [AutoIntervene（Action Chunk 自动接管）](../entities/paper-autointervene.md) — 视觉–动作支持校准双向干预；双臂真机 R2 平均 80%（arXiv:2608.07065；未开源）
- [Being-H0.7](./being-h07.md) — 潜空间世界–动作模型与大规模 egocentric 视频训练
- [EgoScale](./egoscale.md) — 人视频规模预训练 + mid-training 对齐
- [EgoSteer](../entities/paper-egosteer.md) — EgoSmith + HITL DAgger + WM 增强 flow-VLA 全栈（arXiv:2607.09701）
- [HumanNet](../entities/humannet.md) — 百万小时人中心视频语料与管线级设计参照
- [World Action Models（WAM）](../concepts/world-action-models.md) — 联合未来–动作范式与 VLA/世界模型分界
- [Riemann-1.0](../entities/paper-riemann-1.md) — 闭源全因果动作优先 WAM；真机开源对照是 G0.5
- [World Action Planner](../entities/paper-world-action-planner.md) — 相对 π₀.₅ / cosmos-policy 的模型基规划对照（arXiv:2607.27599）
- [X-Foresight](../entities/paper-x-foresight.md) — 驾驶 VLA **内嵌** chunk-wise 预测式世界建模（小鹏；未开源）
- [S²-VLA](../entities/paper-s-squared-vla.md) — 驾驶 VLA **语义∥空间双流** 解耦（武汉理工；NAVSIM SFT PDMS 87.1；未开源）
- [X-Mind](../entities/paper-x-mind.md) — Visual CoT：PWM 压缩为 abstract sketch（小鹏；未开源）
- [TuringViT](../entities/paper-turingvit.md) — VLM-native 高效视觉编码器（小鹏；配方公开、资产未开源）
- [Pelican-Unified 1.0（UEI）](./pelican-unified-1.md) — Qwen3-VL 推理潜变量 + UFG 联合扩散（未来视频与动作）
- [mimic-video（Video-Action Model）](./mimic-video.md) — 视频潜计划 + 流匹配动作解码器相对 VLA 的先验分工
- [DeFI（解耦前向/逆动力学 VLA）](./defi-decoupled-dynamics-vla.md) — GFDM/GIDM 分阶段预训练 + 下游扩散耦合
- [LaST-HD（潜式物理推理 + 人手数据）](../entities/paper-last-hd-latent-physical-reasoning.md) — 世界模型对齐跨具身潜空间与 mixed-to-human 训练（arXiv:2606.23685）
- [Cyclo Intelligence（ROBOTIS Physical AI 栈）](../entities/cyclo-intelligence.md) — Docker 化数据/训练/推理 + BT 任务机
- [行为树 × VLA 编排](../concepts/behavior-tree-vla-orchestration.md) — BT 生命周期与 VLA chunk 分层模式
- [LimX COSA（人形大脑 OS）](../entities/limx-cosa.md) — S2/S1/S0 调度 V³-0 VLA + LimX WBT 的产业长程 loco-manipulation 栈（2026-07）
- [FluxVLA Engine](../entities/fluxvla-engine.md) — 逐际开源 VLA 工程平台（arXiv:2609.17210；配置驱动数据→RTC 推理→真机；π0.5/GR00T/Cosmos3/FastWAM 等）
- [OAT 有序动作 Tokenization](../entities/paper-oat-ordered-action-tokenization.md)
- [ActFovea](../entities/paper-actfovea.md) — 免训练的 VLA **运行时防护**：时空视觉–动作一致性检测 + 有界安全失败（arXiv:2607.29169）
- [Seeker](../entities/paper-seeker.md) — 无语言 IL 的动作监督视觉瓶颈；对照 VLA grounding 裁剪（arXiv:2608.13422；已开源）
- [WCM 世界模型 Critic](../entities/paper-wcm-world-critic-model.md) — VLA **RL 后训练**的 critic 换成 LeJEPA 世界模型，修单帧价值估计的错配（arXiv:2607.29613）
- [CLIFT 闭环迭代微调](../entities/paper-clift-closed-loop-iterative-finetuning.md) — 闭权重 VLA 只给托管 SFT API 时，把奖励反馈编码成 chunk 级优势 token（arXiv:2607.29172）
- [LIFT（Reactive Force · VLA Post-Training）](../entities/paper-lift-reactive-force-vla-posttrain.md) — π₀.₅ 上 late reactive expert + 6D 因果力记忆 + online DAgger 1:1 混合；Flexiv 三任务（arXiv:2607.14236；[部分开源](https://github.com/y-wng/lift)）
- [FlashVLA](../entities/paper-flashvla.md) — 流匹配 VLA 的流式 chunk 解码：交错噪声缓冲 + 因果注意力；LIBERO 异步 2.43×，真机 ≥30 Hz（arXiv:2608.27384，已开源）
- [GSR / ParaVLA](../entities/paper-gsr-paravla.md) — 改写指令崩溃来自 joint routing；冻结 T5 重绑（arXiv:2608.02497，已开源）
- [Ego2Robot](../entities/paper-ego2robot.md) — 第一人称人视频合成 15 形态 18,561 h 预训练数据（arXiv:2608.02580；管线未开源）
- [EATR-Stereo](../entities/paper-eatr-stereo.md) — 冻结 VLM + primary-aligned CVAT + 分段本体路由融合头载双目；33-DoF Omega 全流程 60%/抓取 100%（arXiv:2608.17453；未开源）
- [GIFT](../entities/paper-gift-intermediate-feature-training.md) — 动作足够用的中间特征监督；LIBERO-Plus 79.6/72.6/87.8%（arXiv:2609.04193；待发布）
- [THAW-VLA](../entities/paper-thaw-vla.md) — WAM 特征蒸馏进 0.8B QwenGR00T，零部署税；LIBERO 97.9%（arXiv:2609.24682；GitHub+HF 已开源）
- [RouteRLT](../entities/paper-routelt.md) — 冻结 VLA + 多 RL specialist 自动路由（arXiv:2609.26467；未列代码）
- [RoboTwin-Phys](../entities/paper-robotwin-phys.md) — 13 维物理参数多样性 benchmark（arXiv:2609.26292；数据待跟进）
- [FLUX 3 Action](../entities/flux-3-action.md) — BFL 7B WAM 训练/部署 + LeRobot SO-101 LoRA（已开源）
- [MINERVA](../entities/paper-minerva-libero.md) — 0.54M 闭集容量下限，标准 LIBERO 约 95%，CPU 5.1 ms/chunk（arXiv:2609.03715；已开源）
- [FWBC-VLA](../entities/paper-fwbc-vla.md) — 无传感器接触残差 + 轮足全身补偿（arXiv:2609.03889；未开源）
- [XR-2](../entities/paper-xr2-bimanual-household.md) — 1500 小时双臂家务 + DAgger 修正（arXiv:2609.03591；数据已开）
- [开源可复现性 9 篇技术地图](../overview/open-source-reproducibility-9-papers-technology-map.md) — 2026-09-04 九篇盘点横切面
- [Qwen-Drive-1.0](../entities/paper-qwen-drive-1-0.md) — 驾驶域：共享 Qwen3.5-4B VLM 外接 BEV 感知头与 flow-matching 规划专家，统一 3D 感知、驾驶问答与轨迹生成（arXiv:2609.00111；推理/权重已开源）
- [EmbodiedRSI](../entities/paper-embodiedrsi.md) — 冻结 VLA 权重，只在外层 Harness 用假设图、实验选择与代码-技能联合进化做持续学习（arXiv:2610.10498）
- [Ego Guidance（arXiv:2611.13685）](../entities/paper-ego-guidance.md) — 训练期使用无动作标签 Ego 视频的未来表征监督，真机汇总结果不能只报优势任务
- [SO-101 光照基准（arXiv:2611.13810）](../entities/paper-so101-lighting.md) — 自动曝光掩盖环境照度变化，应同时测量摄像头真实输入的亮度分布

## 推荐继续阅读

- 延伸阅读：[DiffGR00T: Execution-Aware Differentiable Training for Humanoid Whole-Body Vision-Language-Action Models](../entities/paper-diffgroot.md)。用可微的动作条件世界模型替代训练期不可微仿真，将真实执行意图对应的身体误差反传给高层 VLA。
- 延伸阅读：[Escaping the Instruction Black Hole of Vision-Language-Action Policies via Optimal-Transport Wormholes](../entities/paper-wormhole-instruction-black-hole.md)。当固定策略被当前物理状态锁在旧任务时，不仅换文字，还把末端转移到新任务可接管的状态。

- [RoboHarn-Evo](../entities/paper-roboharn-evo.md) — 双层外置物理知识随交互反馈演化；RMBench 主表最高提升 24.2 个百分点（arXiv:2609.37583；代码已开源）
- [William Theisen AI 学习枢纽](../entities/williamtheisen-ai-learning.md) — 浏览器交互可视化补课 Transformer/RL/CNN 等 ML 基础（非机器人专用）
- [POT-VLA](../entities/paper-pot-vla.md) — Persistent Object Tokenization：共享角色化 3D 对象记忆条件化 GR00T-N1.7 并做几何谓词验收；G1 **39/80→71/80**（arXiv:2607.18016）
- [πR²](../entities/paper-pi-r2.md) — GR00T-N1.7 反应式实时 flow 闭环部署（约 25 Hz；代码已开，arXiv:2607.26055）
- [HiFi-UMI](../entities/paper-hifi-umi.md) — 高保真 UMI-only 后训练匹配 teleop；HiFi-UMI-2K 2000 h（arXiv:2607.25895）
- [Patch Policy](../entities/paper-patch-policy.md) — 直接消费密集 ViT patch token 的轻量高频控制策略
- RT-2 / π₀ 原论文或项目博客
- [OpenVLA](../entities/paper-openvla.md) / Octo 开源实现
- [Query：如何在真机上部署 VLA 策略？](../queries/vla-deployment-guide.md)
- [Query：VLA 与低级关节控制器融合架构](../queries/vla-with-low-level-controller.md)


## 物理状态转移监督：VLA-Δ

- [VLA-Δ](../entities/paper-vla-delta.md)（arXiv:2610.21306）用未来状态差异文本、九类结构化槽与稠密光流监督 Query 表征；下游仅动作损失、推理不解码辅助目标。LIBERO 98.4%、RoboTwin Clean/Random 90.06%/89.74%；开源训练、仿真评测和权重，484h 物理标注全集开放范围待核实。

## 近期轻量化实例：FastOPD

- [FastOPD](../entities/paper-fastopd.md)（arXiv:2610.02832）在单个学生 on-policy 状态上匹配教师速度，再用有限区间 self-consistency 蒸馏少步 flow policy；LIBERO 2-step 81.8%、推理延迟 301→66 ms。官方代码截至 2026-10-06 待发布。

## 新近双臂长时程实例：FineART-VLA

- [FineART-VLA](../entities/paper-fineart-vla.md) — FineART 细粒度语言子任务标注支持下一子任务规划与子任务条件双臂动作生成（arXiv:2609.36416）。


## 动态操作的时间上下文：TEMPO

- [TEMPO: Learning Temporal Context for Dynamic Robot Manipulation](../entities/paper-tempo-dynamic-manipulation.md) — 给单帧 VLA 补充场景运动 token 与本体感知动作历史；分别处理移动目标运动歧义和多阶段任务状态混淆。与 RTC/VLASH 异步推理互补，重点不在单纯降低策略延迟。

## 主动视角后的状态对齐

- [ActiveAlign](../entities/paper-activealign.md) — 用主动相机轨迹终点续接示范并微调 VLA，处理“视角更好但首帧分布改变”的操作性能下降。

## 人形 VLA 的物体历史记忆

- [WholeBodyMem](../entities/paper-wholebodymem.md) — 由物体事件筛选目标前历史关键帧，并将关键帧与物体 token 输入人形全身动作专家（arXiv:2610.31166）。

## 主动探索与执行框架演化

- [VISTA](../entities/paper-vista-active-exploration.md) — 固定模型，通过仿真主动诊断和自主评估改进技能与决策框架。

- [Liber-0：从人类经验学习机器人操作](../entities/liber-0.md) — 联合视觉预测与动作监督的世界动作模型。

## 故障监测与控制先验补充

[Cairn](../entities/paper-cairn-frozen-vla-object-trajectory.md) 将物体中心三维轨迹重投影给冻结 VLA，用于几何绕障；分别核对已抓住物体和完整抓放的结果。

- [VLA-Tug](../entities/paper-vla-tug.md)：从骨干特征预测故障起点与模式；分开评估 early detection、校准和干预能力。
- [Latent RL Priors](../entities/paper-latent-rl-priors.md)：把特权 RL 经验蒸馏为冻结动作先验，以动作监督适配视觉接口；仿真中的示范效率提升不代表总计算效率或真机验证。


## BEHAVIOR 2026：单 VLA 覆盖 100 项家务任务

- [One Policy for 100 Household Tasks](../entities/paper-behavior-2026-one-policy-100-tasks.md)（arXiv:2611.14432）使用共享约 2.9B VLA checkpoint 覆盖 100 项 OmniGibson 家务任务；纯 VLA 本地 Q-score 为 0.392，公开榜 0.446 则包含额外 14 项任务的 LLM Agent，不能直接视作同一纯策略性能。
- [Phi-WM 1.0 ActEffect](../entities/paper-phi-wm-acteffect.md)：将受控世界模型用作训练期后果反馈（三档 MIP 提案在冻结 DINOv3 隐空间排序，部署时卸掉 WM 与未来观测支路）。

- [GeoAct](../entities/paper-geoact.md)：把目标位置用于几何解码，而不只作为动作专家输入。

## 互联网视频中的显式动作监督

- [Web-VLA](../entities/paper-web-vla.md)：从开放网络视频重建手腕与手部动作，再用带有效位的共享接口适配机器人。缺失相机视角直接不拼接，缺失本体状态则补零并保留有效位。

Warning: truncated output (original token count: 28705)
Total output lines: 919

---
type: method
tags: [vla, vision-language-action, foundation-policy, manipulation, rt2, pi0, pi07, vam]
status: complete
updated: 2026-12-10
summary: "VLA（Vision-Language-Action）把语言、视觉和动作统一进一个多模态策略模型，是 manipulation、loco-manipulation 与端到端驾驶等任务上最具代表性的 foundation policy 实例化路径，使机器人能够直接从自然语言与图像条件生成控制动作；真机部署受推理延迟约束，常以 action chunk 异步执行衔接低层控制器。"
related:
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
- **MotionWAM vs VLA（Mondo / HKUS…16205 tokens truncated…A](../concepts/3d-spatial-vqa.md) — 视觉–语言模型的度量空间推理任务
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

## 用预测帧对齐动作块

[WM4VLA](../entities/paper-wm4vla.md) 根据已提交的动作预测下一动作块生效时的画面，再从预测帧规划。比较异步方案时，把世界模型图像预测、VLA 规划和机器人执行分开计时；论文的 31.3 ms 不是整条链的时延。

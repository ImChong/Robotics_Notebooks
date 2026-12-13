# 具身智能从入门到精通 Day 5：世界模型与决策

- **作者：** Yuanxq（具身智能研究室）
- **发表：** 2026-10-06
- **文章：** <https://mp.weixin.qq.com/s/_a3NsB4PTQW1gYVdyg857A>
- **原项目：** <https://github.com/RealXiaoze/humanoid-motion-intelligence>
- **归档依据：** 用户提供的 27 页 PDF；仅整理索引，不转录原文。
- **核对范围：** 对照 27 页原刊打印版的标题、作者、日期、页序及首末正文。核对的是这篇公众号原文，不是系列 GitHub 首页或文中所引论文的全文。
- **通读：** 已完成
- **正文定位：** 第 1–3 页从预测误差与规划成本切入，并以 PlaNet、Dreamer 区分用潜状态搜索和用潜想象学习策略；第 18–20 页讨论失败恢复与执行修正；第 25–26 页收束到运行时决策，第 27 页为打印尾页。
- **独立文章节点：** [Day 5 导读](../../wiki/overview/humanoid-motion-intelligence-day5-world-models-decision.md)

以下各项均链接至唯一详情节点；已有实体复用，不重复建页。

| 工作 | 独立详情 | 作用 |
|---|---|---|
| Learning Latent Dynamics for Planning from Pixels | [Learning Latent Dynamics for Planning from Pixels](../../wiki/entities/paper-planet-latent-dynamics.md) | latent dynamics for planning |
| Dream to Control | [Dream to Control](../../wiki/entities/paper-dreamer-latent-imagination.md) | behavior learning through latent imagination |
| Learning Universal Policies via Text-Guided Video Generation | [Learning Universal Policies via Text-Guided Video Generation](../../wiki/entities/paper-rcl-2302-00111-learning-universal-policies-via-text-guided-vide.md) | text-guided video policy transfer |
| Unleashing Large-Scale Video Generative Pre-training for Visual Robot Manipulation | [Unleashing Large-Scale Video Generative Pre-training for Visual Robot Manipulation](../../wiki/entities/paper-shenlan-wm-09-gr1.md) | large-scale video pretraining |
| Video Prediction Policy | [Video Prediction Policy](../../wiki/entities/paper-shenlan-wm-02-vpp.md) | predictive visual representations |
| Unified World Models | [Unified World Models](../../wiki/entities/paper-shenlan-wm-08-uwm.md) | joint video and action diffusion |
| Cosmos Policy | [Cosmos Policy](../../wiki/entities/paper-shenlan-wm-11-cosmos-policy.md) | video-model fine-tuning for control |
| DreamZero | [DreamZero](../../wiki/entities/paper-notebook-dreamzero-world-action-models-are-zero-shot-poli.md) | joint action and future-video generation |
| Causal World Modeling for Robot Control | [Causal World Modeling for Robot Control](../../wiki/entities/paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md) | causal video-action world model |
| Being-H0.7 | [Being-H0.7](../../wiki/entities/paper-rcl-2605-00078-being-h0-7-a-latent-world-action-model-from-egoc.md) | egocentric latent world-action pretraining |
| IronMind | [IronMind](../../wiki/entities/paper-ironmind.md) | camera-space humanoid pretraining |
| RoboAssist | [RoboAssist](../../wiki/entities/paper-roboassist.md) | interactive long-horizon planning |
| ASENA: Self-evolving Agents for Embodied Navigation | [ASENA: Self-evolving Agents for Embodied Navigation](../../wiki/entities/paper-asena-self-evolving-agents.md) | self-evolving embodied navigation |
| Systematically Exploring the Capabilities of GPT-6 Astra as Embodied Policies | [Systematically Exploring the Capabilities of GPT-6 Astra as Embodied Policies](../../wiki/entities/paper-gpt-6-astra-embodied-policy.md) | foundation-agent embodiment study |
| WB-WAM | [WB-WAM](../../wiki/entities/paper-wb-wam.md) | heterogeneous body-hand pretraining |
| Humanoid Loco-Manipulation With Discrete VLA Model | [Humanoid Loco-Manipulation With Discrete VLA Model](../../wiki/entities/paper-holo-m.md) | discrete body-part action tokenization |
| DualManip: Agentic Dynamic Manipulation via Dual-Path Semantic Reasoning and Geometric Adaptation | [DualManip: Agentic Dynamic Manipulation via Dual-Path Semantic Reasoning and Geometric Adaptation](../../wiki/entities/paper-dualmanip.md) | semantic reasoning plus geometric adaptation |
| InternW0-Δ | [InternW0-Δ](../../wiki/entities/paper-internw0-delta.md) | mixture-of-transformers world-action model |
| DyMD | [DyMD](../../wiki/entities/paper-dymd.md) | few-step interaction-preserving video distillation |
| VLaRL | [VLaRL](../../wiki/entities/paper-vlarl.md) | simulation-trained residual reinforcement learning |
| Kintsugi-VLA | [Kintsugi-VLA](../../wiki/entities/paper-kintsugi-vla.md) | interventional recovery data |
| Causeway | [Causeway](../../wiki/entities/paper-causeway.md) | task re-entry for instruction switching |
| Imp-ACT | [Imp-ACT](../../wiki/entities/paper-imp-act.md) | adaptive impedance with action chunking |
| Interaction-Centric Two-Finger Manipulation | [Interaction-Centric Two-Finger Manipulation](../../wiki/entities/paper-interaction-centric-gripper.md) | cross-domain gripper representation |
| Fast Plans, Faithful Actions | [Fast Plans, Faithful Actions](../../wiki/entities/paper-fast-plans-faithful-actions.md) | reducing hierarchical planning-execution gap |
| Linear Representation Hypothesis for VLA | [Linear Representation Hypothesis for VLA](../../wiki/entities/paper-linear-representation-vla.md) | linear structure in VLA representations |
| StarWM | [StarWM](../../wiki/entities/paper-starwm.md) | attention routing for robust world models |
| Rolling-WAM | [Rolling-WAM](../../wiki/entities/paper-rolling-wam.md) | reusing denoising state across replanning |
| Streaming-WAM | [Streaming-WAM](../../wiki/entities/paper-streaming-wam.md) | asynchronous action-conditioned world-action model |
| RACaP | [RACaP](../../wiki/entities/paper-racap.md) | evolvable typed robot skills |

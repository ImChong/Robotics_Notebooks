---
type: overview
tags: [agentic-robots, literature-index]
status: complete
updated: 2026-12-01
summary: "Awesome Agentic Robots 固定快照 330 条记录的独立节点导航；按四域十七类组织阅读；索引核读不等于全部论文已读。"
original:
  - ../../sources/repos/awesome-agentic-robots-survey-index.md
sources:
  - ../../sources/repos/awesome-agentic-robots-survey-index.md
---

# Awesome Agentic Robots：独立项目节点导航

*Awesome Agentic Robots: Canonical Research Node Index*

## 一句话定义

把作者固定快照的 330 条记录映射到 Robotics Notebooks 的独立详情页，并将文献入口覆盖和逐篇内容核读分开。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 清单涉及的语言模型 |
| VLA | Vision-Language-Action | 清单涉及的机器人策略 |
| arXiv | arXiv preprint repository | 论文编号与版本来源 |

## 覆盖范围

固定 Awesome 提交 `56f77326c08b9cc5918d50d379f2c35955bcc2a5`，同时读取 `papers.yaml` 的 307 条与 `additional_papers.yaml` 的 23 条，共 **330 条**。之前 307 条计数仅覆盖主清单，现已修正。

## 为什么重要

作者在原目录中允许一项工作跨类别出现。本页按作品保留单一详情入口，适合从论文、项目地址或研究主题定位同一工作，避免把类别表重复展示、不同论文版本和实际作品数混为一谈。

## 核心原理

| 功能域 | 原目录的非互斥分类 | 选读时先问 |
|---|---|---|
| Model（模型） | 训练、感知、规划、机器人控制、适配 | 输出是计划、约束、位姿还是可执行动作？ |
| Data（数据） | 采集、标注、精炼 | 数据来源和验证条件是否与部署任务一致？ |
| Environment（环境） | 重建、任务生成、基准评测 | 场景、任务分布、终局指标和扰动是否可重建？ |
| Harness（执行框架） | 编排、记忆、监控与恢复、技能、基础设施、分层系统 | 何时调用策略，失败由谁检测和恢复？ |

作者验证器对本快照报告 **330 项作品、17 张类别列表、410 个展示条目**。410 包含跨类别重复展示，以作品 ID 计数仍为 330。此处的目标是核实作者清单到本地详情的映射，而非复制上游展示表。

## 工程实践

1. 从[综述](../entities/paper-towards-agentic-robots-survey.md)找功能域，再用[作者的分类导航](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/56f77326c08b9cc5918d50d379f2c35955bcc2a5/README.md#taxonomy)缩小范围；回本页查独立详情。
2. 比较方法时分别读论文原文、官方项目页和代码入口；项目页链接存在，不代表训练、评测代码或权重可取得。
3. 更新条目先按规范 arXiv、DOI 或官方项目身份查重，再就地补已有节点。缺少独立项目页时保留「待核实」，不把论文地址重复列成项目页。

**2026-12-01 核对：** 上游 YAML 的 330 个唯一 ID 与覆盖台账顺序一致，台账和本页的 330 个独立详情路径逐项一致且文件均存在；本页仍有 86 条独立项目/发布入口待核实。所链接详情在本次检查的仓库快照中，运行站点同一评分函数得 **215 页 3/3、14 页 2/3、101 页 1/3**。这是详情页各自的分数，不是本索引的健康度，也不等同台账的历史深读批次。

## 项目节点

| 项目 | 独立节点 | 论文入口 | 项目页 / 官方发布入口 |
|---|---|---|---|
| Policy Adaptation from Foundation Model Feedback | [详情](../entities/paper-paff-2212-07398.md) | [arXiv:2212.07398](https://arxiv.org/abs/2212.07398) | [入口](https://geyuying.github.io/PAFF/) |
| TidyBot: Personalized Robot Assistance with Large Language Models | [详情](../entities/paper-tidybot-2305-05658.md) | [arXiv:2305.05658](https://arxiv.org/abs/2305.05658) | [入口](https://tidybot.cs.princeton.edu) |
| Interactive Robot Learning from Verbal Correction | [详情](../entities/paper-olaf-verbal-correction.md) | [arXiv:2310.17555](https://arxiv.org/abs/2310.17555) | [入口](https://ut-austin-rpl.github.io/olaf/) |
| Learning to Learn Faster from Human Feedback with Language Model Predictive Control | [详情](../entities/paper-lmpc-2402-11450.md) | [arXiv:2402.11450](https://arxiv.org/abs/2402.11450) | [入口](https://robot-teaching.github.io/) |
| Yell At Your Robot: Improving On-the-Fly from Language Corrections | [详情](../entities/paper-agentic-2403-12910.md) | [arXiv:2403.12910](https://arxiv.org/abs/2403.12910) | [入口](https://yay-robot.github.io/) |
| π*₀.₆: A VLA That Learns From Experience | [详情](../entities/paper-rcl-2511-14759-0-6-a-vla-that-learns-from-experience.md) | [arXiv:2511.14759](https://arxiv.org/abs/2511.14759) | [入口](https://www.pi.website/blog/pistar06) |
| PhysMem: Scaling Test-Time Memory for Embodied Physical Reasoning | [详情](../entities/paper-agentic-2602-20323.md) | [arXiv:2602.20323](https://arxiv.org/abs/2602.20323) | [入口](https://github.com/haoyangli16/PhysMem) |
| Do As I Can, Not As I Say: Grounding Language in Robotic Affordances | [详情](../entities/paper-saycan.md) | [arXiv:2204.01691](https://arxiv.org/abs/2204.01691) | [入口](https://say-can.github.io/) |
| Code as Policies: Language Model Programs for Embodied Control | [详情](../entities/paper-pai-2209-07753-codeaspolicies.md) | [arXiv:2209.07753](https://arxiv.org/abs/2209.07753) | [入口](https://code-as-policies.github.io) |
| ProgPrompt: Generating Situated Robot Task Plans using Large Language Models | [详情](../entities/paper-agentic-2209-11302.md) | [arXiv:2209.11302](https://arxiv.org/abs/2209.11302) | [入口](http://progprompt.github.io) |
| Instruct2Act: Mapping Multi-modality Instructions to Robotic Actions with Large Language Model | [详情](../entities/paper-instruction2act.md) | [arXiv:2305.11176](https://arxiv.org/abs/2305.11176) | [入口](https://github.com/OpenGVLab/Instruct2Act) |
| Voyager: An Open-Ended Embodied Agent with Large Language Models | [详情](../entities/paper-agentic-2305-16291.md) | [arXiv:2305.16291](https://arxiv.org/abs/2305.16291) | [入口](https://voyager.minedojo.org/) |
| LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning | [详情](../entities/libero-benchmark.md) | [arXiv:2306.03310](https://arxiv.org/abs/2306.03310) | [入口](https://libero-project.github.io) |
| RoboCat: A Self-Improving Generalist Agent for Robotic Manipulation | [详情](../entities/paper-agentic-2306-11706.md) | [arXiv:2306.11706](https://arxiv.org/abs/2306.11706) | 待核实 |
| REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction | [详情](../entities/paper-agentic-2306-15724.md) | [arXiv:2306.15724](https://arxiv.org/abs/2306.15724) | [入口](https://robot-reflect.github.io/) |
| DoReMi: Grounding Language Model by Detecting and Recovering from Plan-Execution Misalignment | [详情](../entities/paper-agentic-2307-00329.md) | [arXiv:2307.00329](https://arxiv.org/abs/2307.00329) | [入口](https://sites.google.com/view/doremi-paper) |
| Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners | [详情](../entities/paper-agentic-2307-01928.md) | [arXiv:2307.01928](https://arxiv.org/abs/2307.01928) | [入口](https://robot-help.github.io) |
| RoCo: Dialectic Multi-Robot Collaboration with Large Language Models | [详情](../entities/paper-agentic-2307-04738.md) | [arXiv:2307.04738](https://arxiv.org/abs/2307.04738) | [入口](https://project-roco.github.io) |
| VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models | [详情](../entities/paper-voxposer.md) | [arXiv:2307.05973](https://arxiv.org/abs/2307.05973) | [入口](https://voxposer.github.io) |
| SayPlan: Grounding Large Language Models using 3D Scene Graphs for Scalable Robot Task Planning | [详情](../entities/paper-sayplan-llm-scene-graph-planning.md) | [arXiv:2307.06135](https://arxiv.org/abs/2307.06135) | [入口](https://sayplan.github.io) |
| Plug in the Safety Chip: Enforcing Constraints for LLM-driven Robot Agents | [详情](../entities/paper-agentic-2309-09919.md) | [arXiv:2309.09919](https://arxiv.org/abs/2309.09919) | [入口](https://github.com/YzyLmc/ltl_safety) |
| GenSim: Generating Robotic Simulation Tasks via Large Language Models | [详情](../entities/paper-agentic-2310-01361.md) | [arXiv:2310.01361](https://arxiv.org/abs/2310.01361) | [入口](https://liruiw.github.io/gensim) |
| Eureka: Human-Level Reward Design via Coding Large Language Models | [详情](../entities/paper-eureka-llm-reward-design.md) | [arXiv:2310.12931](https://arxiv.org/abs/2310.12931) | [入口](https://eureka-research.github.io/) |
| RoboGen: Towards Unleashing Infinite Data for Automated Robot Learning via Generative Simulation | [详情](../entities/robogen.md) | [arXiv:2311.01455](https://arxiv.org/abs/2311.01455) | [入口](https://github.com/Genesis-Embodied-AI/RoboGen) |
| Distilling and Retrieving Generalizable Knowledge for Robot Manipulation via Language Corrections | [详情](../entities/paper-agentic-2311-10678.md) | [arXiv:2311.10678](https://arxiv.org/abs/2311.10678) | [入口](https://sites.google.com/stanford.edu/droc) |
| SpatialVLM: Endowing Vision-Language Models with Spatial Reasoning Capabilities | [详情](../entities/paper-agentic-2401-12168.md) | [arXiv:2401.12168](https://arxiv.org/abs/2401.12168) | [入口](https://spatial-vlm.github.io/) |
| OK-Robot: What Really Matters in Integrating Open-Knowledge Models for Robotics | [详情](../entities/paper-agentic-2401-12202.md) | [arXiv:2401.12202](https://arxiv.org/abs/2401.12202) | [入口](https://ok-robot.github.io) |
| Introspective Planning: Aligning Robots' Uncertainty with Inherent Task Ambiguity | [详情](../entities/paper-agentic-2402-06529.md) | [arXiv:2402.06529](https://arxiv.org/abs/2402.06529) | [入口](https://introplan.github.io) |
| RoboCodeX: Multimodal Code Generation for Robotic Behavior Synthesis | [详情](../entities/paper-agentic-2402-16117.md) | [arXiv:2402.16117](https://arxiv.org/abs/2402.16117) | [入口](https://sites.google.com/view/robocodexplus) |
| MOKA: Open-World Robotic Manipulation through Mark-Based Visual Prompting | [详情](../entities/paper-agentic-2403-03174.md) | [arXiv:2403.03174](https://arxiv.org/abs/2403.03174) | [入口](https://github.com/moka-manipulation/moka) |
| Agentic Skill Discovery | [详情](../entities/paper-agentic-2405-15019.md) | [arXiv:2405.15019](https://arxiv.org/abs/2405.15019) | [入口](https://agentic-skill-discovery.github.io) |
| RoboCoder: Robotic Learning from Basic Skills to General Tasks with Large Language Models | [详情](../entities/paper-agentic-2406-03757.md) | [arXiv:2406.03757](https://arxiv.org/abs/2406.03757) | 待核实 |
| Lifelong Robot Library Learning: Bootstrapping Composable and Generalizable Skills for Embodied Control with Language Models | [详情](../entities/paper-agentic-2406-18746.md) | [arXiv:2406.18746](https://arxiv.org/abs/2406.18746) | [入口](https://gtziafas.github.io/LRLL_project) |
| Robotic Control via Embodied Chain-of-Thought Reasoning | [详情](../entities/paper-ecot.md) | [arXiv:2407.08693](https://arxiv.org/abs/2407.08693) | [入口](https://embodied-cot.github.io) |
| Autonomous Improvement of Instruction Following Skills via Foundation Models | [详情](../entities/paper-agentic-2407-20635.md) | [arXiv:2407.20635](https://arxiv.org/abs/2407.20635) | [入口](https://github.com/rail-berkeley/soar) |
| ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation | [详情](../entities/paper-aff-2409-01652-rekep-spatio-temporal-reasoning-of-relational-keypoint-c.md) | [arXiv:2409.01652](https://arxiv.org/abs/2409.01652) | [入口](https://rekep-robot.github.io/) |
| CurricuLLM: Automatic Task Curricula Design for Learning Complex Robot Skills using Large Language Models | [详情](../entities/paper-as-2409-18382-curricullm-automatic-task-curricula-design-for-l.md) | [arXiv:2409.18382](https://arxiv.org/abs/2409.18382) | [入口](https://iconlab.negarmehr.com/CurricuLLM/) |
| AHA: A Vision-Language-Model for Detecting and Reasoning Over Failures in Robotic Manipulation | [详情](../entities/paper-agentic-2410-00371.md) | [arXiv:2410.00371](https://arxiv.org/abs/2410.00371) | [入口](https://aha-vlm.github.io/) |
| HiRT: Enhancing Robotic Control with Hierarchical Robot Transformers | [详情](../entities/paper-agentic-2410-05273.md) | [arXiv:2410.05273](https://arxiv.org/abs/2410.05273) | 待核实 |
| Towards Synergistic, Generalized, and Efficient Dual-System for Robotic Manipulation | [详情](../entities/paper-agentic-2410-08001.md) | [arXiv:2410.08001](https://arxiv.org/abs/2410.08001) | [入口](https://opendrivelab.com/RoboDual/) |
| Jailbreaking LLM-Controlled Robots | [详情](../entities/paper-agentic-2410-13691.md) | [arXiv:2410.13691](https://arxiv.org/abs/2410.13691) | [入口](https://robopair.org) |
| Articulate-Anything: Automatic Modeling of Articulated Objects via a Vision-Language Foundation Model | [详情](../entities/paper-agentic-2410-13882.md) | [arXiv:2410.13882](https://arxiv.org/abs/2410.13882) | [入口](https://articulate-anything.github.io/) |
| Scaling Robot Policy Learning via Zero-Shot Labeling with Foundation Models | [详情](../entities/paper-agentic-2410-17772.md) | [arXiv:2410.17772](https://arxiv.org/abs/2410.17772) | [入口](http://robottasklabeling.github.io) |
| EMOS: Embodiment-aware Heterogeneous Multi-robot Operating System with LLM Agents | [详情](../entities/paper-agentic-2410-22662.md) | [arXiv:2410.22662](https://arxiv.org/abs/2410.22662) | [入口](https://emos-project.github.io/) |
| PARTNR: A Benchmark for Planning and Reasoning in Embodied Multi-agent Tasks | [详情](../entities/paper-agentic-2411-00081.md) | [arXiv:2411.00081](https://arxiv.org/abs/2411.00081) | [入口](https://github.com/facebookresearch/partnr-planner) |
| RoboSpatial: Teaching Spatial Understanding to 2D and 3D Vision-Language Models for Robotics | [详情](../entities/robospatial.md) | [arXiv:2411.16537](https://arxiv.org/abs/2411.16537) | [入口](https://chanh.ee/RoboSpatial) |
| NaVILA: Legged Robot Vision-Language-Action Model for Navigation | [详情](../entities/paper-notebook-navila-legged-robot-vision-language-action-model.md) | [arXiv:2412.04453](https://arxiv.org/abs/2412.04453) | [入口](https://navila-bot.github.io/) |
| Code-as-Monitor: Constraint-aware Visual Programming for Reactive and Proactive Robotic Failure Detection | [详情](../entities/paper-agentic-2412-04455.md) | [arXiv:2412.04455](https://arxiv.org/abs/2412.04455) | [入口](https://zhoues.github.io/Code-as-Monitor/) |
| HAMSTER: Hierarchical Action Models For Open-World Robot Manipulation | [详情](../entities/paper-agentic-2502-05485.md) | [arXiv:2502.05485](https://arxiv.org/abs/2502.05485) | [入口](https://hamster-robot.github.io/) |
| EmbodiedBench: Comprehensive Benchmarking Multi-modal Large Language Models for Vision-Driven Embodied Agents | [详情](../entities/paper-agentic-2502-09560.md) | [arXiv:2502.09560](https://arxiv.org/abs/2502.09560) | [入口](https://embodiedbench.github.io) |
| Video2Policy: Scaling up Manipulation Tasks in Simulation through Internet Videos | [详情](../entities/paper-agentic-2502-09886.md) | [arXiv:2502.09886](https://arxiv.org/abs/2502.09886) | 待核实 |
| SoFar: Language-Grounded Orientation Bridges Spatial Reasoning and Object Manipulation | [详情](../entities/paper-agentic-2502-13143.md) | [arXiv:2502.13143](https://arxiv.org/abs/2502.13143) | [入口](https://github.com/qizekun/SoFar) |
| Hi Robot: Open-Ended Instruction Following with Hierarchical Vision-Language-Action Models | [详情](../entities/paper-hi-robot.md) | [arXiv:2502.19417](https://arxiv.org/abs/2502.19417) | [入口](https://www.pi.website/research/hirobot) |
| Safety Guardrails for LLM-Enabled Robots | [详情](../entities/paper-agentic-2503-07885.md) | [arXiv:2503.07885](https://arxiv.org/abs/2503.07885) | [入口](https://robo-guard.github.io/) |
| GR00T N1: An Open Foundation Model for Generalist Humanoid Robots | [详情](../entities/paper-hrl-stack-34-gr00t-n1.md) | [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) | [入口](https://developer.nvidia.com/isaac/gr00t) |
| RoboFactory: Exploring Embodied Agent Collaboration with Compositional Constraints | [详情](../entities/paper-agentic-2503-16408.md) | [arXiv:2503.16408](https://arxiv.org/abs/2503.16408) | [入口](https://iranqin.github.io/robofactory/) |
| Gemini Robotics: Bringing AI into the Physical World | [详情](../entities/gemini-robotics.md) | [arXiv:2503.20020](https://arxiv.org/abs/2503.20020) | [入口](https://deepmind.google/models/gemini-robotics/) |
| π₀.₅: a Vision-Language-Action Model with Open-World Generalization | [详情](../entities/paper-pi05-open-world-vla.md) | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) | [入口](https://www.pi.website/blog/pi05) |
| From Seeing to Doing: Bridging Reasoning and Decision for Robotic Manipulation | [详情](../entities/paper-agentic-2505-08548.md) | [arXiv:2505.08548](https://arxiv.org/abs/2505.08548) | [入口](https://embodied-fsd.github.io/) |
| SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics | [详情](../entities/paper-smolvla.md) | [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) | [入口](https://github.com/huggingface/lerobot) |
| Real-Time Execution of Action Chunking Flow Policies | [详情](../entities/paper-real-time-chunking.md) | [arXiv:2506.07339](https://arxiv.org/abs/2506.07339) | [入口](https://pi.website/research/real_time_chunking) |
| BitVLA: 1-bit Vision-Language-Action Models for Robotics Manipulation | [详情](../entities/paper-agentic-2506-07530.md) | [arXiv:2506.07530](https://arxiv.org/abs/2506.07530) | [入口](https://github.com/ustcwhy/BitVLA) |
| VLA-OS: Structuring and Dissecting Planning Representations and Paradigms in Vision-Language-Action Models | [详情](../entities/paper-agentic-2506-17561.md) | [arXiv:2506.17561](https://arxiv.org/abs/2506.17561) | [入口](https://github.com/HeegerGao/VLA-OS) |
| HumanoidGen: Data Generation for Bimanual Dexterous Manipulation via LLM Reasoning | [详情](../entities/paper-notebook-humanoidgen-data-generation-for-bimanual-dextero.md) | [arXiv:2507.00833](https://arxiv.org/abs/2507.00833) | [入口](https://openhumanoidgen.github.io) |
| ROVER: Recursive Reasoning Over Videos with Vision-Language Models for Embodied Tasks | [详情](../entities/paper-agentic-2508-01943.md) | [arXiv:2508.01943](https://arxiv.org/abs/2508.01943) | [入口](https://rover-vlm.github.io) |
| Self-Improving Embodied Foundation Models | [详情](../entities/paper-sa-2509-15155-self-improving-embodied-foundation-models.md) | [arXiv:2509.15155](https://arxiv.org/abs/2509.15155) | [入口](https://self-improving-efms.github.io) |
| Robotic Ultra-Long-Horizon Manipulation Skills via Human-guided Lifelong Code Generation | [详情](../entities/paper-agentic-2509-18597.md) | [arXiv:2509.18597](https://arxiv.org/abs/2509.18597) | [入口](https://github.com/Ghiara/LYRA) |
| Gemini Robotics 1.5: Pushing the Frontier of Generalist Robots with Advanced Embodied Reasoning, Thinking, and Motion Transfer | [详情](../entities/paper-agentic-2510-03342.md) | [arXiv:2510.03342](https://arxiv.org/abs/2510.03342) | 待核实 |
| LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization | [详情](../entities/paper-agentic-2510-03827.md) | [arXiv:2510.03827](https://arxiv.org/abs/2510.03827) | [入口](https://github.com/Zxy-MLlab/LIBERO-PRO) |
| Running VLAs at Real-time Speed | [详情](../entities/paper-agentic-2510-26742.md) | [arXiv:2510.26742](https://arxiv.org/abs/2510.26742) | [入口](https://github.com/Dexmal/realtime-vla) |
| VLASH: Real-Time VLAs via Future-State-Aware Asynchronous Inference | [详情](../entities/paper-agentic-2512-01031.md) | [arXiv:2512.01031](https://arxiv.org/abs/2512.01031) | [入口](https://github.com/mit-han-lab/vlash) |
| Training-Time Action Conditioning for Efficient Real-Time Chunking | [详情](../entities/paper-training-time-real-time-chunking.md) | [arXiv:2512.05964](https://arxiv.org/abs/2512.05964) | 待核实 |
| Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation | [详情](../entities/paper-rcl-2512-08186-ground-slow-move-fast-a-dual-system-foundation-m.md) | [arXiv:2512.08186](https://arxiv.org/abs/2512.08186) | [入口](https://github.com/InternRobotics/InternNav) |
| RoboNeuron: A Middle-Layer Infrastructure for Agent-Driven Orchestration in Embodied AI | [详情](../entities/paper-agentic-2512-10394.md) | [arXiv:2512.10394](https://arxiv.org/abs/2512.10394) | [入口](https://github.com/guanweifan/RoboNeuron) |
| A4-Agent: An Agentic Framework for Zero-Shot Affordance Reasoning | [详情](../entities/paper-aff-2512-14442-a4-agent-an-agentic-framework-for-zero-shot-affordance-r.md) | [arXiv:2512.14442](https://arxiv.org/abs/2512.14442) | [入口](https://github.com/EnVision-Research/A4-Agent) |
| RoboSafe: Safeguarding Embodied Agents via Executable Safety Logic | [详情](../entities/paper-agentic-2512-21220.md) | [arXiv:2512.21220](https://arxiv.org/abs/2512.21220) | 待核实 |
| Genie Sim 3.0 : A High-Fidelity Comprehensive Simulation Platform for Humanoid Robot | [详情](../entities/paper-agentic-2601-02078.md) | [arXiv:2601.02078](https://arxiv.org/abs/2601.02078) | [入口](https://github.com/AgibotTech/genie_sim) |
| EmboTeam: Grounding LLM Reasoning into Reactive Behavior Trees via PDDL for Embodied Multi-Robot Collaboration | [详情](../entities/paper-agentic-2601-11063.md) | [arXiv:2601.11063](https://arxiv.org/abs/2601.11063) | 待核实 |
| FARE: Fast-Slow Agentic Robotic Exploration | [详情](../entities/paper-agentic-2601-14681.md) | [arXiv:2601.14681](https://arxiv.org/abs/2601.14681) | 待核实 |
| DextER: Language-driven Dexterous Grasp Generation with Embodied Reasoning | [详情](../entities/paper-agentic-2601-16046.md) | [arXiv:2601.16046](https://arxiv.org/abs/2601.16046) | [入口](https://junha-l.github.io/dexter/) |
| DV-VLN: Dual Verification for Reliable LLM-Based Vision-and-Language Navigation | [详情](../entities/paper-agentic-2601-18492.md) | [arXiv:2601.18492](https://arxiv.org/abs/2601.18492) | [入口](https://github.com/PlumJun/DV-VLN) |
| Demonstration-Free Robotic Control via LLM Agents | [详情](../entities/paper-agentic-2601-20334.md) | [arXiv:2601.20334](https://arxiv.org/abs/2601.20334) | [入口](https://github.com/robiemusketeer/faea-sim) |
| MeCo: Enhancing LLM-Empowered Multi-Robot Collaboration via Similar Task Memoization | [详情](../entities/paper-agentic-2601-20577.md) | [arXiv:2601.20577](https://arxiv.org/abs/2601.20577) | [入口](https://github.com/TomWang-NPU/MeCo) |
| APEX: A Decoupled Memory-based Explorer for Asynchronous Aerial Object Goal Navigation | [详情](../entities/paper-agentic-2602-00551.md) | [arXiv:2602.00551](https://arxiv.org/abs/2602.00551) | [入口](https://github.com/4amGodvzx/apex) |
| A2Eval: Agentic and Automated Evaluation for Embodied Brain | [详情](../entities/paper-agentic-2602-01640.md) | [arXiv:2602.01640](https://arxiv.org/abs/2602.01640) | 待核实 |
| A Modern System Recipe for Situated Embodied Human-Robot Conversation with Real-Time Multimodal LLMs and Tool-Calling | [详情](../entities/paper-agentic-2602-04157.md) | [arXiv:2602.04157](https://arxiv.org/abs/2602.04157) | 待核实 |
| SceneSmith: Agentic Generation of Simulation-Ready Indoor Scenes | [详情](../entities/paper-agentic-2602-09153.md) | [arXiv:2602.09153](https://arxiv.org/abs/2602.09153) | [入口](https://scenesmith.github.io/) |
| SAGE: Scalable Agentic 3D Scene Generation for Embodied AI | [详情](../entities/paper-agentic-2602-10116.md) | [arXiv:2602.10116](https://arxiv.org/abs/2602.10116) | [入口](https://research.nvidia.com/labs/dir/sage/) |
| VLAW: Iterative Co-Improvement of Vision-Language-Action Policy and World Model | [详情](../entities/paper-rcl-2602-12063-vlaw-iterative-co-improvement-of-vision-language.md) | [arXiv:2602.12063](https://arxiv.org/abs/2602.12063) | [入口](https://sites.google.com/view/vlaw-arxiv) |
| Scene2Demo: Self-Evolving Embodied Data Generation via Object-Action Graph | [详情](../entities/paper-agentic-2602-12065.md) | [arXiv:2602.12065](https://arxiv.org/abs/2602.12065) | [入口](https://scene2demo-anon.github.io/) |
| Scaling Verification Can Be More Effective than Scaling Policy Learning for Vision-Language-Action Alignment | [详情](../entities/paper-agentic-2602-12281.md) | [arXiv:2602.12281](https://arxiv.org/abs/2602.12281) | [入口](https://github.com/cover-vla/cover-vla) |
| Agentic AI for Robot Control: Flexible but still Fragile | [详情](../entities/paper-agentic-2602-13081.md) | [arXiv:2602.13081](https://arxiv.org/abs/2602.13081) | 待核实 |
| Steerable Vision-Language-Action Policies for Embodied Reasoning and Hierarchical Control | [详情](../entities/paper-agentic-2602-13193.md) | [arXiv:2602.13193](https://arxiv.org/abs/2602.13193) | [入口](http://steerable-policies.github.io) |
| AgentRob: From Virtual Forum Agents to Hijacked Physical Robots | [详情](../entities/paper-agentic-2602-13591.md) | [arXiv:2602.13591](https://arxiv.org/abs/2602.13591) | [入口](https://github.com/PKU-LLM-DS-LAB/AgentRob) |
| How Fast Can I Run My VLA? Demystifying VLA Inference Performance with VLA-Perf | [详情](../entities/paper-agentic-2602-18397.md) | [arXiv:2602.18397](https://arxiv.org/abs/2602.18397) | [入口](https://github.com/NVlabs/vla-perf) |
| RoboCurate: Harnessing Diversity with Action-Verified Neural Trajectory for Robot Learning | [详情](../entities/paper-agentic-2602-18742.md) | [arXiv:2602.18742](https://arxiv.org/abs/2602.18742) | [入口](https://seungkukim.github.io/robocurate/) |
| Contextual Safety Reasoning and Grounding for Open-World Robots | [详情](../entities/paper-agentic-2602-19983.md) | [arXiv:2602.19983](https://arxiv.org/abs/2602.19983) | [入口](https://zacravichandran.github.io/CORE) |
| Learning from Trials and Errors: Reflective Test-Time Planning for Embodied LLMs | [详情](../entities/paper-agentic-2602-21198.md) | [arXiv:2602.21198](https://arxiv.org/abs/2602.21198) | [入口](https://github.com/Reflective-Test-Time-Planning/Reflective-Test-Time-Planning) |
| Hierarchical LLM-Based Multi-Agent Framework with Prompt Optimization for Multi-Robot Task Planning | [详情](../entities/paper-agentic-2602-21670.md) | [arXiv:2602.21670](https://arxiv.org/abs/2602.21670) | 待核实 |
| When to Act, Ask, or Learn: Uncertainty-Aware Policy Steering | [详情](../entities/paper-agentic-2602-22474.md) | [arXiv:2602.22474](https://arxiv.org/abs/2602.22474) | [入口](https://jessie-yuan.github.io/ups/) |
| LeRobot: An Open-Source Library for End-to-End Robot Learning | [详情](../entities/lerobot.md) | [arXiv:2602.22818](https://arxiv.org/abs/2602.22818) | [入口](https://github.com/huggingface/lerobot) |
| FATE: Closed-Loop Feasibility-Aware Task Generation with Active Repair for Physically Grounded Robotic Curricula | [详情](../entities/paper-agentic-2603-01505.md) | [arXiv:2603.01505](https://arxiv.org/abs/2603.01505) | 待核实 |
| Robometer: Scaling General-Purpose Robotic Reward Models via Trajectory Comparisons | [详情](../entities/paper-robometer.md) | [arXiv:2603.02115](https://arxiv.org/abs/2603.02115) | [入口](https://robometer.github.io/) |
| Uni-Skill: Building Self-Evolving Skill Repository for Generalizable Robotic Manipulation | [详情](../entities/paper-agentic-2603-02623.md) | [arXiv:2603.02623](https://arxiv.org/abs/2603.02623) | 待核实 |
| IMR-LLM: Industrial Multi-Robot Task Planning and Program Generation using Large Language Models | [详情](../entities/paper-agentic-2603-02669.md) | [arXiv:2603.02669](https://arxiv.org/abs/2603.02669) | 待核实 |
| Self-Evolutionary Replanning for Failure-Aware Motion Planning | [详情](../entities/paper-agentic-2603-02772.md) | [arXiv:2603.02772](https://arxiv.org/abs/2603.02772) | 待核实 |
| From Language to Action: Can LLM-Based Agents Be Used for Embodied Robot Cognition? | [详情](../entities/paper-agentic-2603-03148.md) | [arXiv:2603.03148](https://arxiv.org/abs/2603.03148) | [入口](https://github.com/ShinasShaji/llm-robot-cognition) |
| Tether: Autonomous Functional Play with Correspondence-Driven Trajectory Warping | [详情](../entities/paper-agentic-2603-03278.md) | [arXiv:2603.03278](https://arxiv.org/abs/2603.03278) | [入口](https://tether-research.github.io) |
| Act-Observe-Rewrite: Multimodal Coding Agents as In-Context Policy Learners for Robot Manipulation | [详情](../entities/paper-agentic-2603-04466.md) | [arXiv:2603.04466](https://arxiv.org/abs/2603.04466) | 待核实 |
| Critic in the Loop: A Tri-System VLA Framework for Robust Long-Horizon Manipulation | [详情](../entities/paper-agentic-2603-05185.md) | [arXiv:2603.05185](https://arxiv.org/abs/2603.05185) | 待核实 |
| OpenFrontier: General Navigation with Visual-Language Grounded Frontiers | [详情](../entities/paper-agentic-2603-05377.md) | [arXiv:2603.05377](https://arxiv.org/abs/2603.05377) | [入口](https://github.com/cvg/OpenFrontier) |
| RoboRouter: Training-Free Policy Routing for Robotic Manipulation | [详情](../entities/paper-agentic-2603-07892.md) | [arXiv:2603.07892](https://arxiv.org/abs/2603.07892) | 待核实 |
| CMMR-VLN: Vision-and-Language Navigation via Continual Multimodal Memory Retrieval | [详情](../entities/paper-agentic-2603-07997.md) | [arXiv:2603.07997](https://arxiv.org/abs/2603.07997) | 待核实 |
| OnFly: Onboard Zero-Shot Aerial Vision-Language Navigation toward Safety and Efficiency | [详情](../entities/paper-agentic-2603-10682.md) | [arXiv:2603.10682](https://arxiv.org/abs/2603.10682) | [入口](https://github.com/Robotics-STAR-Lab/OnFly) |
| RoboClaw: An Agentic Framework for Scalable Long-Horizon Robotic Tasks | [详情](../entities/paper-agentic-2603-11558.md) | [arXiv:2603.11558](https://arxiv.org/abs/2603.11558) | [入口](https://github.com/RoboClaw-Robotics/RoboClaw) |
| RoboStream: Weaving Spatio-Temporal Reasoning with Memory in Vision-Language Models for Robotics | [详情](../entities/paper-agentic-2603-12939.md) | [arXiv:2603.12939](https://arxiv.org/abs/2603.12939) | [入口](https://github.com/yu2hi13/RoboStream) |
| Learning Actionable Manipulation Recovery via Counterfactual Failure Synthesis | [详情](../entities/paper-agentic-2603-13528.md) | [arXiv:2603.13528](https://arxiv.org/abs/2603.13528) | 待核实 |
| OxyGen: Unified KV Cache Management for VLA Inference under Multi-Task Parallelism | [详情](../entities/paper-agentic-2603-14371.md) | [arXiv:2603.14371](https://arxiv.org/abs/2603.14371) | [入口](https://github.com/air-embodied-brain/OxyGen) |
| GoalVLM: VLM-driven Object Goal Navigation for Multi-Agent System | [详情](../entities/paper-agentic-2603-18210.md) | [arXiv:2603.18210](https://arxiv.org/abs/2603.18210) | 待核实 |
| V-Dreamer: Automating Robotic Simulation and Trajectory Synthesis via Video Generation Priors | [详情](../entities/paper-agentic-2603-18811.md) | [arXiv:2603.18811](https://arxiv.org/abs/2603.18811) | [入口](https://jia-handsome.github.io/v-Dreamer/) |
| RoboECC: Multi-Factor-Aware Edge-Cloud Collaborative Deployment for VLA Models | [详情](../entities/paper-agentic-2603-20711.md) | [arXiv:2603.20711](https://arxiv.org/abs/2603.20711) | [入口](https://github.com/zhengzihaoPKU/RoboECC) |
| CaP-X: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation | [详情](../entities/paper-agentic-2603-22435.md) | [arXiv:2603.22435](https://arxiv.org/abs/2603.22435) | [入口](https://capgym.github.io) |
| ROSClaw: An OpenClaw ROS 2 Framework for Agentic Robot Control and Interaction | [详情](../entities/paper-agentic-2603-26997.md) | [arXiv:2603.26997](https://arxiv.org/abs/2603.26997) | [入口](https://anonymous.4open.science/r/ROSCLAW-IROS26-4B2C/) |
| Agent-Driven Autonomous Reinforcement Learning Research: Iterative Policy Improvement for Quadruped Locomotion | [详情](../entities/paper-agentic-2603-27416.md) | [arXiv:2603.27416](https://arxiv.org/abs/2603.27416) | 待核实 |
| Stop Wandering: Efficient Vision-Language Navigation via Metacognitive Reasoning | [详情](../entities/paper-agentic-2604-02318.md) | [arXiv:2604.02318](https://arxiv.org/abs/2604.02318) | 待核实 |
| RoboPlayground: Democratizing Robotic Evaluation through Structured Physical Domains | [详情](../entities/paper-agentic-2604-05226.md) | [arXiv:2604.05226](https://arxiv.org/abs/2604.05226) | [入口](https://roboplayground.github.io) |
| Pre-Execution Safety Gate & Task Safety Contracts for LLM-Controlled Robot Systems | [详情](../entities/paper-agentic-2604-05427.md) | [arXiv:2604.05427](https://arxiv.org/abs/2604.05427) | 待核实 |
| A Physical Agentic Loop for Language-Guided Grasping with Execution-State Monitoring | [详情](../entities/paper-agentic-2604-07395.md) | [arXiv:2604.07395](https://arxiv.org/abs/2604.07395) | [入口](https://wenzewwz123.github.io/Agentic-Loop/) |
| GenPHRI: Agentic Generative Simulation for Physical Human-Robot Interaction | [详情](../entities/paper-agentic-2604-08664.md) | [arXiv:2604.08664](https://arxiv.org/abs/2604.08664) | [入口](https://rchi-lab.github.io/gen_phri/) |
| RoboLab: A High-Fidelity Simulation Benchmark for Analysis of Task Generalist Policies | [详情](../entities/robolab.md) | [arXiv:2604.09860](https://arxiv.org/abs/2604.09860) | [入口](https://research.nvidia.com/labs/srl/projects/robolab/) |
| M2HRI: An LLM-Driven Multimodal Multi-Agent Framework for Personalized Human-Robot Interaction | [详情](../entities/paper-agentic-2604-11975.md) | [arXiv:2604.11975](https://arxiv.org/abs/2604.11975) | [入口](https://project-m2hri.github.io/) |
| OVAL: Open-Vocabulary Augmented Memory Model for Lifelong Object Goal Navigation | [详情](../entities/paper-agentic-2604-12872.md) | [arXiv:2604.12872](https://arxiv.org/abs/2604.12872) | 待核实 |
| Evolvable Embodied Agent for Robotic Manipulation via Long Short-Term Reflection and Optimization | [详情](../entities/paper-agentic-2604-13533.md) | [arXiv:2604.13533](https://arxiv.org/abs/2604.13533) | 待核实 |
| Goal2Skill: Long-Horizon Manipulation with Adaptive Planning and Reflection | [详情](../entities/paper-agentic-2604-13942.md) | [arXiv:2604.13942](https://arxiv.org/abs/2604.13942) | 待核实 |
| EmbodiedLGR: Integrating Lightweight Graph Representation and Retrieval for Semantic-Spatial Memory in Robotic Agents | [详情](../entities/paper-agentic-2604-18271.md) | [arXiv:2604.18271](https://arxiv.org/abs/2604.18271) | 待核实 |
| KinDER: A Physical Reasoning Benchmark for Robot Learning and Planning | [详情](../entities/paper-agentic-2604-25788.md) | [arXiv:2604.25788](https://arxiv.org/abs/2604.25788) | [入口](https://prpl-group.com/kinder-site/) |
| Robot Planning and Situation Handling with Active Perception | [详情](../entities/paper-vap-tamp.md) | [arXiv:2604.26988](https://arxiv.org/abs/2604.26988) | [入口](https://vap-tamp.github.io/vap-tamp/) |
| Learning While Deploying: Fleet-Scale Reinforcement Learning for Generalist Robot Policies | [详情](../entities/paper-lwd-fleet-scale-rl.md) | [arXiv:2605.00416](https://arxiv.org/abs/2605.00416) | [入口](https://learning-while-deploying.github.io/) |
| Thinking in Text and Images: Interleaved Vision–Language Reasoning Traces for Long-Horizon Robot Manipulation | [详情](../entities/paper-agentic-2605-00438.md) | [arXiv:2605.00438](https://arxiv.org/abs/2605.00438) | 待核实 |
| Affordance Agent Harness: Verification-Gated Skill Orchestration | [详情](../entities/paper-aff-2605-00663-affordance-agent-harness-verification-gated-skill-orches.md) | [arXiv:2605.00663](https://arxiv.org/abs/2605.00663) | [入口](https://tenplusgood.github.io/a-harness-page/) |
| CoRAL: Contact-Rich Adaptive LLM-based Control for Robotic Manipulation | [详情](../entities/paper-agentic-2605-02600.md) | [arXiv:2605.02600](https://arxiv.org/abs/2605.02600) | [入口](https://sites.google.com/view/lira-coral) |
| DexSim2Real: Foundation Model-Guided Sim-to-Real Transfer for Generalizable Dexterous Manipulation | [详情](../entities/paper-agentic-2605-05241.md) | [arXiv:2605.05241](https://arxiv.org/abs/2605.05241) | 待核实 |
| SimWorld Studio: Automatic Environment Generation with Evolving Coding Agent for Embodied Agent Learning | [详情](../entities/paper-agentic-2605-09423.md) | [arXiv:2605.09423](https://arxiv.org/abs/2605.09423) | [入口](https://github.com/SimWorld-AI/SimWorld-Studio) |
| RoboMemArena: A Comprehensive and Challenging Robotic Memory Benchmark | [详情](../entities/paper-agentic-2605-10921.md) | [arXiv:2605.10921](https://arxiv.org/abs/2605.10921) | [入口](https://robomemarena.github.io) |
| Nautilus: From One Prompt to Plug-and-Play Robot Learning | [详情](../entities/paper-agentic-2605-11665.md) | [arXiv:2605.11665](https://arxiv.org/abs/2605.11665) | [入口](https://yufengjin.github.io/nautilus/) |
| EvoNav: Evolutionary Reward Function Design for Robot Navigation with Large Language Models | [详情](../entities/paper-agentic-2605-11859.md) | [arXiv:2605.11859](https://arxiv.org/abs/2605.11859) | 待核实 |
| From Reaction to Anticipation: Proactive Failure Recovery through Agentic Task Graph for Robotic Manipulation | [详情](../entities/paper-agentic-2605-11951.md) | [arXiv:2605.11951](https://arxiv.org/abs/2605.11951) | [入口](https://shengxu.net/AgentChord/) |
| Towards Long-horizon Embodied Agents with Tool-Aligned Vision-Language-Action Models | [详情](../entities/paper-agentic-2605-13119.md) | [arXiv:2605.13119](https://arxiv.org/abs/2605.13119) | 待核实 |
| ChronoAgentic: A Code-based Multi-Agent World Simulator for Physically Grounded Simulation Construction | [详情](../entities/paper-sa-2605-14398-coding-agent-is-good-as-world-simulator.md) | [arXiv:2605.14398](https://arxiv.org/abs/2605.14398) | [入口](https://uwsbel.github.io/chrono-agentic-website/) |
| Articraft: An Agentic System for Scalable Articulated 3D Asset Generation | [详情](../entities/paper-agentic-2605-15187.md) | [arXiv:2605.15187](https://arxiv.org/abs/2605.15187) | [入口](https://articraft3d.github.io/) |
| Robo-Cortex: A Self-Evolving Embodied Agent via Dual-Grain Cognitive Memory and Autonomous Knowledge Induction | [详情](../entities/paper-agentic-2605-18729.md) | [arXiv:2605.18729](https://arxiv.org/abs/2605.18729) | 待核实 |
| Closing the Loop in Teleoperation: Episode-Level Data Quality Assessment and Feedback for High-Quality Demonstration Collection | [详情](../entities/paper-agentic-2605-26349.md) | [arXiv:2605.26349](https://arxiv.org/abs/2605.26349) | 待核实 |
| Enabling Extensible Embodied Capabilities with Tools | [详情](../entities/paper-agentic-2605-26637.md) | [arXiv:2605.26637](https://arxiv.org/abs/2605.26637) | [入口](https://racingemperor.github.io/manip-tool-hub/) |
| From Demonstrations to Rewards: Test-Time Prompt Optimization for VLM Reward Models | [详情](../entities/paper-agentic-2606-00083.md) | [arXiv:2606.00083](https://arxiv.org/abs/2606.00083) | [入口](https://github.com/cgumbsch/Demo2Reward) |
| PEACE: A Planner-Executor Agent with Constraint Enforcement for UAVs | [详情](../entities/paper-agentic-2606-00104.md) | [arXiv:2606.00104](https://arxiv.org/abs/2606.00104) | [入口](https://github.com/erdemuysalx/PEACE) |
| Reward Design Agent for Reinforcement Learning | [详情](../entities/paper-agentic-2606-01672.md) | [arXiv:2606.01672](https://arxiv.org/abs/2606.01672) | [入口](https://nitinkamra1992.github.io/reward-design-agent) |
| Affordance2Action: Task-Conditioned Scene-level Affordance Grounding for Real-Time Manipulation | [详情](../entities/paper-aff-2606-04172-affordance2action-task-conditioned-scene-level-affordanc.md) | [arXiv:2606.04172](https://arxiv.org/abs/2606.04172) | [入口](https://github.com/arc-l/a2a) |
| VASO: Formally Verifiable Self-Evolving Skills for Physical AI Agents | [详情](../entities/paper-agentic-2606-05395.md) | [arXiv:2606.05395](https://arxiv.org/abs/2606.05395) | [入口](https://languagegroundedriskdetection.github.io/ProjectPage/vaso-webpage/) |
| A Conversational Framework for Human-Robot Collaborative Manipulation with Distributed Generative AI models | [详情](../entities/paper-agentic-2606-06061.md) | [arXiv:2606.06061](https://arxiv.org/abs/2606.06061) | [入口](http://github.com/cogrob-tuni/franka-llm) |
| VoLo: A Physical Orchestrator for Open-Vocabulary Long-Horizon Manipulation | [详情](../entities/paper-agentic-2606-07723.md) | [arXiv:2606.07723](https://arxiv.org/abs/2606.07723) | [入口](https://chicychen.github.io/VoLo/) |
| vla.cpp: A Unified Inference Runtime for Vision-Language-Action Models | [详情](../entities/paper-agentic-2606-08094.md) | [arXiv:2606.08094](https://arxiv.org/abs/2606.08094) | [入口](https://github.com/VinRobotics/vla.cpp) |
| HARBOR: A Harness Framework for Agentic Robot Reinforcement Learning | [详情](../entities/paper-harbor.md) | [arXiv:2606.08610](https://arxiv.org/abs/2606.08610) | [入口](https://github.com/supersglzc/harbor-rl) |
| ReCoVLA: VLM-Guided Reward Compilation for Failure Recovery in Vision-Language-Action Policies | [详情](../entities/paper-agentic-2606-09630.md) | [arXiv:2606.09630](https://arxiv.org/abs/2606.09630) | 待核实 |
| What Matters in Orchestrating Robot Policies: A Systematic Study of Hierarchical VLA Agents | [详情](../entities/paper-agentic-2606-10267.md) | [arXiv:2606.10267](https://arxiv.org/abs/2606.10267) | [入口](http://jiahenghu.github.io/hi-vla) |
| AgenticNav: Zero-Shot Vision-and-Language Navigation as a Tool-Calling Harness | [详情](../entities/paper-agentic-2606-10577.md) | [arXiv:2606.10577](https://arxiv.org/abs/2606.10577) | 待核实 |
| Learning What to Say to Your VLA: Mostly Harmless Vision Language Action Model Steering | [详情](../entities/paper-lfp-vla-language-steering.md) | [arXiv:2606.12299](https://arxiv.org/abs/2606.12299) | [入口](https://hyunjoe.xyz/LanguagePolicy) |
| SPARC: Reliable Spatial Annotations from Robot Demonstrations at Scale | [详情](../entities/paper-agentic-2606-13497.md) | [arXiv:2606.13497](https://arxiv.org/abs/2606.13497) | [入口](http://intuitive-robots.github.io/sparc-labeling) |
| LabVLA: Grounding Vision-Language-Action Models in Scientific Laboratories | [详情](../entities/paper-agentic-2606-13578.md) | [arXiv:2606.13578](https://arxiv.org/abs/2606.13578) | [入口](https://zjunlp.github.io/LabVLA/) |
| RHO: Your Coding Agent is Secretly a Roboticist | [详情](../entities/paper-agentic-2606-16458.md) | [arXiv:2606.16458](https://arxiv.org/abs/2606.16458) | [入口](https://rho-robotics.github.io) |
| AnnotateAnything: Automatic Annotation of 3D Assets for Robot Manipulation | [详情](../entities/paper-agentic-2606-17446.md) | [arXiv:2606.17446](https://arxiv.org/abs/2606.17446) | [入口](https://tourmaline-caramel-169490.netlify.app) |
| Visual Verification Enables Inference-time Steering and Autonomous Policy Improvement | [详情](../entities/paper-agentic-2606-18247.md) | [arXiv:2606.18247](https://arxiv.org/abs/2606.18247) | [入口](https://veritas-improvement.github.io) |
| Guava: Distilling Frontier VLMs into a Compact Agent through a Robotic Manipulation Harness | [详情](../entities/paper-guava-harness.md) | [arXiv:2606.18363](https://arxiv.org/abs/2606.18363) | [入口](https://guava-harness.github.io/) |
| Playful Agentic Robot Learning | [详情](../entities/paper-agentic-2606-19419.md) | [arXiv:2606.19419](https://arxiv.org/abs/2606.19419) | [入口](https://playful-rats.github.io/) |
| ENPIRE: Agentic Robot Policy Self-Improvement in the Real World | [详情](../entities/paper-enpire.md) | [arXiv:2606.19980](https://arxiv.org/abs/2606.19980) | [入口](https://github.com/NVlabs/ENPIRE) |
| Wh0: Generative World Models as Scalable Sources of Egocentric Human Hand Manipulation Data | [详情](../entities/paper-sa-2606-22136-wh0-generative-world-models-as-scalable-sources.md) | [arXiv:2606.22136](https://arxiv.org/abs/2606.22136) | [入口](https://chenyt31.github.io/wh0.github.io/) |
| RoboLineage: Agent-Native Data Lifecycle Governance Across Robot Policy Iterations | [详情](../entities/paper-robolineage.md) | [arXiv:2606.22142](https://arxiv.org/abs/2606.22142) | [入口](https://robolineage.github.io/) |
| Causal Reward World Models: Zero-shot Reward Design for Automated Skill Generation | [详情](../entities/paper-agentic-2606-23280.md) | [arXiv:2606.23280](https://arxiv.org/abs/2606.23280) | [入口](https://yy12136.github.io/CRWM) |
| HoloAgent-0: A Unified Embodied Agent Framework with 3D Spatial Memory | [详情](../entities/paper-agentic-2606-23565.md) | [arXiv:2606.23565](https://arxiv.org/abs/2606.23565) | [入口](https://horizonrobotics.github.io/robot_lab/holoagent) |
| LocalNav: Distilling Frontier VLMs and Embodied RL for On-Device Object Goal Navigation | [详情](../entities/paper-agentic-2606-27871.md) | [arXiv:2606.27871](https://arxiv.org/abs/2606.27871) | 待核实 |
| SimFoundry: Modular and Automated Scene Generation for Policy Learning and Evaluation | [详情](../entities/paper-simfoundry-real2sim-scene-generation.md) | [arXiv:2606.28276](https://arxiv.org/abs/2606.28276) | [入口](https://research.nvidia.com/labs/gear/simfoundry/) |
| ASPIRE: Agentic /Skills Discovery for Robotics | [详情](../entities/paper-agentic-2607-00272.md) | [arXiv:2607.00272](https://arxiv.org/abs/2607.00272) | [入口](https://research.nvidia.com/labs/gear/aspire/) |
| ROSA: A Robotics Foundation Model Serving System for Robot Factories | [详情](../entities/paper-agentic-2607-01088.md) | [arXiv:2607.01088](https://arxiv.org/abs/2607.01088) | 待核实 |
| HiMe: Hierarchical Embodied Memory for Long-Horizon Vision-Language-Action Control | [详情](../entities/paper-agentic-2607-03449.md) | [arXiv:2607.03449](https://arxiv.org/abs/2607.03449) | [入口](https://github.com/HappyWaterXP/HiMe) |
| ACE: Agentic Control for Embodied Manipulation via Zero-shot Workflow Reasoning | [详情](../entities/paper-agentic-2607-04162.md) | [arXiv:2607.04162](https://arxiv.org/abs/2607.04162) | 待核实 |
| RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies | [详情](../entities/robodojo.md) | [arXiv:2607.04434](https://arxiv.org/abs/2607.04434) | [入口](http://robodojo-benchmark.com/) |
| RoboVista: Evaluating Vision Language Models for Diverse Robot Applications | [详情](../entities/paper-agentic-2607-04610.md) | [arXiv:2607.04610](https://arxiv.org/abs/2607.04610) | [入口](https://berkeleyautomation.github.io/robovista/) |
| GaP: A Graph-as-Policy Multi-Agent Self-Learning Harness For Variational Automation Tasks | [详情](../entities/paper-gap-graph-as-policy.md) | [arXiv:2607.05369](https://arxiv.org/abs/2607.05369) | [入口](https://graph-robots.github.io/gap) |
| Cortex: A Bidirectionally Aligned Embodied Agent Framework for Long-horizon Manipulation | [详情](../entities/paper-agentic-2607-05377.md) | [arXiv:2607.05377](https://arxiv.org/abs/2607.05377) | [入口](https://steinate.github.io/cortex.github.io/) |
| Diagnosing Semantic Handoff Failures in Agent-Orchestrated Vision-Language-Action Skill Composition | [详情](../entities/paper-agentic-2607-06256.md) | [arXiv:2607.06256](https://arxiv.org/abs/2607.06256) | 待核实 |
| Hypothesis-driven Model Expansion under Uncertainty for Open-World Robot Planning | [详情](../entities/paper-agentic-2607-06501.md) | [arXiv:2607.06501](https://arxiv.org/abs/2607.06501) | [入口](https://github.com/threefruits/HUME) |
| A Closed-Loop Multi-Agent Framework for Robust Multi-Robot Manipulation | [详情](../entities/paper-agentic-2607-06990.md) | [arXiv:2607.06990](https://arxiv.org/abs/2607.06990) | 待核实 |
| EmbodiedGen V2: An Agentic, Simulation-Ready 3D World Engine for Embodied AI | [详情](../entities/paper-embodiedgen-v2-sim-ready-world-engine.md) | [arXiv:2607.07459](https://arxiv.org/abs/2607.07459) | [入口](http://horizonrobotics.github.io/EmbodiedGen) |
| Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents | [详情](../entities/paper-harness-vla.md) | [arXiv:2607.08448](https://arxiv.org/abs/2607.08448) | [入口](https://github.com/RLinf/RPent) |
| ABot-AgentOS: A General Robotic Agent OS with Lifelong Multi-modal Memory | [详情](../entities/paper-pai-2607-10350-abotagentos.md) | [arXiv:2607.10350](https://arxiv.org/abs/2607.10350) | [入口](https://amap-cvlab.github.io/ABot-AgentOS) |
| ABot-N1: Toward a General Visual Language Navigation Foundation Model | [详情](../entities/paper-abot-n1.md) | [arXiv:2607.10383](https://arxiv.org/abs/2607.10383) | [入口](https://amap-cvlab.github.io/ABot-Navigation/ABot-N1/) |
| VIA: Visual Interface Agent for Robot Control | [详情](../entities/paper-agentic-2607-11119.md) | [arXiv:2607.11119](https://arxiv.org/abs/2607.11119) | [入口](https://github.com/hengyuan-hu/via) |
| SPINE: Bridging the Cyber-Physical Gap with Agentic AI | [详情](../entities/paper-agentic-2607-13049.md) | [arXiv:2607.13049](https://arxiv.org/abs/2607.13049) | 待核实 |
| Exploratory, Communicative, and Deployable: Vision-Driven Embodied Agents for Open-World Mobile Manipulation | [详情](../entities/paper-agentic-2607-13653.md) | [arXiv:2607.13653](https://arxiv.org/abs/2607.13653) | [入口](https://github.com/InternRobotics/REAL) |
| Zero2Skill: Bootstrapping Robot Skills through Autonomous Data Collection, Training, and Deployment | [详情](../entities/paper-agentic-2607-14047.md) | [arXiv:2607.14047](https://arxiv.org/abs/2607.14047) | [入口](https://open-gigaai.github.io/Zero2Skill) |
| MEMORA: Embodied Action Memory from Egocentric Videos for Reasoning and Planning | [详情](../entities/paper-agentic-2607-14252.md) | [arXiv:2607.14252](https://arxiv.org/abs/2607.14252) | [入口](https://github.com/yuzihaowashu/MEMORA) |
| PhyAgentOS: A Self-Evolving Operating System for Embodied Agents with Decoupled Cognitive Planning and Physical Execution | [详情](../entities/paper-agentic-2607-16636.md) | [arXiv:2607.16636](https://arxiv.org/abs/2607.16636) | [入口](https://github.com/PhyAgentOS/PhyAgentOS-core) |
| Retriever: Composing the Perception-Reasoning-Action Loop for Long-Horizon Manipulation | [详情](../entities/paper-agentic-2607-17213.md) | [arXiv:2607.17213](https://arxiv.org/abs/2607.17213) | [入口](http://retriever.systems) |
| RoboHarness: Memory-Driven Orchestration of Heterogeneous Robot Policies for Long-Horizon Planning | [详情](../entities/paper-robo-harness.md) | [arXiv:2607.18060](https://arxiv.org/abs/2607.18060) | [入口](https://www.robo-harness.com/) |
| Agentic Real2Sim: Physics-based World Modeling with Vision-Language Agents | [详情](../entities/paper-agentic-real2sim.md) | [arXiv:2607.19190](https://arxiv.org/abs/2607.19190) | [入口](https://agentic-real2sim.github.io) |
| Addressing the Orchestration Gap in Generalist Robots via Physical Agency | [详情](../entities/paper-agentic-2607-21725.md) | [arXiv:2607.21725](https://arxiv.org/abs/2607.21725) | [入口](https://github.com/lianegalanti/Pigey) |
| Zero-Shot Mission-Level Evaluation for Aerial MLLM Agents | [详情](../entities/paper-agentic-2607-22014.md) | [arXiv:2607.22014](https://arxiv.org/abs/2607.22014) | [入口](https://github.com/FraunhoferIVI/MissionBench) |
| MEMENTO: Memory-Guided Memetic Code-as-Policy Evolution | [详情](../entities/paper-agentic-2607-22832.md) | [arXiv:2607.22832](https://arxiv.org/abs/2607.22832) | [入口](https://github.com/sygkounas/MEMENTO) |
| WCM: World-Cognition Model for Generalizable Human-Robot Interaction | [详情](../entities/paper-agentic-2607-22999.md) | [arXiv:2607.22999](https://arxiv.org/abs/2607.22999) | 待核实 |
| Mission-Level Runtime Assurance for LLM-Assisted ISR Swarms over a Verification-Aware Fabric | [详情](../entities/paper-agentic-2607-23532.md) | [arXiv:2607.23532](https://arxiv.org/abs/2607.23532) | 待核实 |
| A Few Words Go a Long Way: Language Guided Robot Policy Synthesis | [详情](../entities/paper-agentic-2607-23784.md) | [arXiv:2607.23784](https://arxiv.org/abs/2607.23784) | [入口](https://robo-architect.github.io/) |
| Practice Makes Policies: Bootstrapping and Consolidating Robotic Capabilities from Zero Human Demonstrations | [详情](../entities/paper-agentic-2607-26809.md) | [arXiv:2607.26809](https://arxiv.org/abs/2607.26809) | [入口](https://hero-agent.github.io/) |
| HAM-VLN: Harnessing Hierarchical Agentic Memory for Zero-Shot Vision-and-Language Navigation | [详情](../entities/paper-agentic-2607-29600.md) | [arXiv:2607.29600](https://arxiv.org/abs/2607.29600) | 待核实 |
| Action Chunk Scheduling for Batched Robot Policy Serving | [详情](../entities/paper-agentic-2608-00337.md) | [arXiv:2608.00337](https://arxiv.org/abs/2608.00337) | [入口](https://gatech-rl2.github.io/actionchunkscheduling) |
| ETA: A New Agentic Paradigm for Embodied Tasks | [详情](../entities/paper-agentic-2608-03924.md) | [arXiv:2608.03924](https://arxiv.org/abs/2608.03924) | [入口](https://github.com/OpenMOSS/OpenETA) |
| Mimir: A Neuro-Symbolic Memory System with Dynamic Grounding for Embodied Agents in Interactive Environments | [详情](../entities/paper-agentic-2608-04933.md) | [arXiv:2608.04933](https://arxiv.org/abs/2608.04933) | 待核实 |
| You Don't Need To Stay in The Loop: An Agentic Robotics Loop for Robot-Policy Improvement | [详情](../entities/paper-agentic-2608-07555.md) | [arXiv:2608.07555](https://arxiv.org/abs/2608.07555) | [入口](https://github.com/HangYu8123/AgenticRobotics/tree/af89f02d8f886946b1870b75c166e514b75d7cc5) |
| Compiling and Benchmarking Task-State Horizons for Embodied Agents | [详情](../entities/paper-agentic-2608-08036.md) | [arXiv:2608.08036](https://arxiv.org/abs/2608.08036) | 待核实 |
| Skills in Weights, Memory in Code: Hybrid Learning for Memory-Dependent Robot Manipulation | [详情](../entities/paper-hymes-hybrid-memory-manipulation.md) | [arXiv:2608.09410](https://arxiv.org/abs/2608.09410) | 待核实 |
| HarnessWAM: Bridging Prediction and Deliberation in World Action Models | [详情](../entities/paper-rcl-2608-09516-harnesswam-bridging-prediction-and-deliberation.md) | [arXiv:2608.09516](https://arxiv.org/abs/2608.09516) | 待核实 |
| Towards the Harness of Embodied Agents | [详情](../entities/paper-agentic-2608-11246.md) | [arXiv:2608.11246](https://arxiv.org/abs/2608.11246) | [入口](https://eit-hai.github.io/thea) |
| Self-Evolving Embodied Agents via Skill-Harness Evolution | [详情](../entities/paper-agentic-2608-11350.md) | [arXiv:2608.11350](https://arxiv.org/abs/2608.11350) | 待核实 |
| Evolve Vision-Language-Action Model into an Agent with On-the-fly Tool-use | [详情](../entities/paper-art-vla-on-the-fly-tool-use.md) | [arXiv:2608.14047](https://arxiv.org/abs/2608.14047) | 待核实 |
| SkillComposer: Learning Reusable Skills for Natural-Language Robot Programming | [详情](../entities/paper-agentic-2608-14944.md) | [arXiv:2608.14944](https://arxiv.org/abs/2608.14944) | 待核实 |
| MistyPilot: Enabling Social-Robot Control through Multi-Agent LLM Skill Orchestration | [详情](../entities/paper-mistypilot.md) | [arXiv:2608.15549](https://arxiv.org/abs/2608.15549) | [入口](https://wangxiaoshawn.github.io/MistyPilot.html) |
| Zetta ζ: An Efficient Closed-Loop Embodied Harness for Self-Evolving Physical Intelligence | [详情](../entities/paper-zetta.md) | [arXiv:2608.16590](https://arxiv.org/abs/2608.16590) | [入口](https://air-embodied-brain.github.io/zetta/) |
| Don't Drop the BATON: Long-Horizon Robot Manipulation via Agentic Subtask Exploration and Transition-aware Memory | [详情](../entities/paper-baton-long-horizon-manipulation.md) | [arXiv:2608.16889](https://arxiv.org/abs/2608.16889) | 待核实 |
| MG-VQA: Manipulation Grounded Visual Question Answering with VLMs | [详情](../entities/paper-agentic-2608-17129.md) | [arXiv:2608.17129](https://arxiv.org/abs/2608.17129) | [入口](https://github.com/vineet2104/MG-VQA) |
| Teach and Grow: An Agent-Centered Architecture for General Robot Learning | [详情](../entities/paper-rcl-2608-17209-teach-and-grow-an-agent-centered-architecture-fo.md) | [arXiv:2608.17209](https://arxiv.org/abs/2608.17209) | [入口](https://tgl.changnie.top) |
| ManiGuard: A Benchmark and Data Suite for Specification-Grounded Safety Evaluation and Improvement of Robotic Manipulation | [详情](../entities/paper-maniguard.md) | [arXiv:2608.17386](https://arxiv.org/abs/2608.17386) | 待核实 |
| Physical Agentic AI: An Architecture for Orchestrating a Robot Crew with LLMs | [详情](../entities/paper-physical-agentic-ai.md) | [arXiv:2608.22657](https://arxiv.org/abs/2608.22657) | [入口](https://github.com/Liuuuxy/physical-agentic-ai) |
| FLARE: A Failure-Aware Framework for Autonomous Correction and Recovery in Visual-Language Robotic Manipulation | [详情](../entities/paper-agentic-2608-26645.md) | [arXiv:2608.26645](https://arxiv.org/abs/2608.26645) | 待核实 |
| MaCoPlanner: LLM-Assisted Manual-Compiled Task Planning with Proactive Safety Verification for Robotic Industrial Panel Operation | [详情](../entities/paper-agentic-2608-28300.md) | [arXiv:2608.28300](https://arxiv.org/abs/2608.28300) | [入口](https://github.com/XinGP/MaCoPlanner) |
| Bridging Semantics and Physics with Constrained LLMs for Safe and Trustworthy Robotic Manipulation | [详情](../entities/paper-agentic-2608-29379.md) | [arXiv:2608.29379](https://arxiv.org/abs/2608.29379) | 待核实 |
| Scaffolding Foundation Models into Physical-World Agents Pushes the Frontier of Long-Horizon Navigation | [详情](../entities/paper-navmcp-long-horizon-navigation.md) | [arXiv:2608.30396](https://arxiv.org/abs/2608.30396) | 待核实 |
| EmbodiedSkills: A Unified Framework for Orchestrating, Training, and Deploying VLA Agents | [详情](../entities/paper-embodiedskills.md) | [arXiv:2609.01281](https://arxiv.org/abs/2609.01281) | [入口](https://github.com/DCDmllm/EmbodiedSkills) |
| HINT: Human-Intent Inception for Long-Horizon Robot Manipulation | [详情](../entities/paper-hint-robot-manipulation.md) | [arXiv:2609.02653](https://arxiv.org/abs/2609.02653) | [入口](https://robot-hint.github.io/) |
| LIBERO-RECOVER: Beyond Task Success Towards Failure Recovery in Robotic Manipulation Models | [详情](../entities/paper-libero-recover.md) | [arXiv:2609.05178](https://arxiv.org/abs/2609.05178) | [入口](https://liulin815.github.io/LIBERO-Recovery/) |
| GIF: Agentic Generation of Interactive and Functional Object Compositions for Robot Learning | [详情](../entities/paper-agentic-2609-05927.md) | [arXiv:2609.05927](https://arxiv.org/abs/2609.05927) | 待核实 |
| A Brain-inspired Hierarchical Framework for Zero-Shot Robot Task Reasoning and Execution | [详情](../entities/paper-agentic-2609-05985.md) | [arXiv:2609.05985](https://arxiv.org/abs/2609.05985) | 待核实 |
| VLA-Corrector: Stage-Aware Observable State Understanding for Prompt-Based Closed-Loop Recovery of Vision-Language-Action Policies | [详情](../entities/paper-agentic-2609-06508.md) | [arXiv:2609.06508](https://arxiv.org/abs/2609.06508) | 待核实 |
| MEMOBench: A Process Level Memory Benchmark for Robotic Manipulation | [详情](../entities/paper-agentic-2609-07047.md) | [arXiv:2609.07047](https://arxiv.org/abs/2609.07047) | [入口](https://github.com/Collab-Gen/MEMOBench) |
| EvoNav-Bench: Benchmarking Lifelong Navigation in Evolving Environments | [详情](../entities/paper-agentic-2609-08292.md) | [arXiv:2609.08292](https://arxiv.org/abs/2609.08292) | 待核实 |
| Towards Embodied Air-Ground Cooperative Object Search: Benchmark, Dataset and Agentic Method | [详情](../entities/paper-agentic-2609-08402.md) | [arXiv:2609.08402](https://arxiv.org/abs/2609.08402) | 待核实 |
| Safe Task Planning with Long-Term Graph Memory for Embodied Agents | [详情](../entities/paper-agentic-2609-08444.md) | [arXiv:2609.08444](https://arxiv.org/abs/2609.08444) | [入口](https://sites.google.com/view/safemem) |
| Show-Harness: Just a VLM Agent Can Play Robots | [详情](../entities/paper-show-harness.md) | [arXiv:2609.10522](https://arxiv.org/abs/2609.10522) | [入口](https://showlab.github.io/Show-Harness) |
| ReactHuman: A Physics-Grounded Benchmark for Human-Like Reactive Decision-Making in Embodied Multimodal LLMs | [详情](../entities/paper-reacthuman.md) | [arXiv:2609.10895](https://arxiv.org/abs/2609.10895) | [入口](https://huggingface.co/datasets/Alan123/reacthuman-benchmark-scaled) |
| Harness Robotic OS: A Unified Embodied-Agent Runtime for Closed-Loop Quadruped Inspection | [详情](../entities/paper-harness-robotic-os-quadruped-inspection.md) | [arXiv:2609.11225](https://arxiv.org/abs/2609.11225) | 待核实 |
| 2AM: Grounding Agent-Side Memory as Guidance for Steerable Action Models in Long-Horizon Manipulation | [详情](../entities/paper-agentic-2609-11308.md) | [arXiv:2609.11308](https://arxiv.org/abs/2609.11308) | [入口](http://agent-mem-action-model.github.io) |
| Memory as Plans: World-Action Modeling with Memory-Grounded Planning | [详情](../entities/paper-map-wam.md) | [arXiv:2609.11561](https://arxiv.org/abs/2609.11561) | [入口](https://sizhezhao.github.io/projects/MaP-WAM/) |
| Efficient Vision-Language-Action Management and Serving for Robot Factories | [详情](../entities/paper-agentic-2609-12075.md) | [arXiv:2609.12075](https://arxiv.org/abs/2609.12075) | 待核实 |
| AnchorVLN: Geometry-Anchored Vision-Language Grounding Reasoning for Open-Vocabulary Navigation | [详情](../entities/paper-agentic-2609-12285.md) | [arXiv:2609.12285](https://arxiv.org/abs/2609.12285) | [入口](https://github.com/aryanmangal769/embodied-nav-mcp) |
| Agent as Policy for Robotic Manipulation | [详情](../entities/paper-agentic-2609-12541.md) | [arXiv:2609.12541](https://arxiv.org/abs/2609.12541) | 待核实 |
| Embodied-BenchForge: A Closed-Loop Agentic Workflow for Embodied Benchmark Construction | [详情](../entities/paper-agentic-2609-13082.md) | [arXiv:2609.13082](https://arxiv.org/abs/2609.13082) | 待核实 |
| Bridging Thought and Action: Taming Long-Horizon Instability in Open-Source LLM Agents with a MetaTool-Enhanced ROS Framework | [详情](../entities/paper-agentic-2609-13335.md) | [arXiv:2609.13335](https://arxiv.org/abs/2609.13335) | [入口](https://anonymous.4open.science/r/uh_bot_v1_sim-BDB1/README.md) |
| HarnessVLN: Unifying Training-Free Embodied Navigation through an Agent Harness | [详情](../entities/paper-agentic-2609-15195.md) | [arXiv:2609.15195](https://arxiv.org/abs/2609.15195) | [入口](https://agibot-harnessvln.netlify.app/) |
| MessyMem: Learning-from-Doing Memory for Mobile Manipulation | [详情](../entities/paper-agentic-2609-15976.md) | [arXiv:2609.15976](https://arxiv.org/abs/2609.15976) | [入口](https://messymem.github.io) |
| ManiSkillFormer: Demonstration-Free Compositional Manipulation via Geometric Contracts and Agentic Skill Graph | [详情](../entities/paper-maniskillformer.md) | [arXiv:2609.16331](https://arxiv.org/abs/2609.16331) | [入口](https://patricia1019.github.io/ManiSkillFormer/) |
| FluxVLA Engine: A One-Stop VLA Engineering Platform for Embodied Intelligence | [详情](../entities/fluxvla-engine.md) | [arXiv:2609.17210](https://arxiv.org/abs/2609.17210) | [入口](https://github.com/FluxVLA/FluxVLA) |
| AeroWeaver: An Embodied-Agent Harness for Weaving Aerial Skills into Distributed, Adaptive Swarm Execution | [详情](../entities/paper-agentic-2609-18520.md) | [arXiv:2609.18520](https://arxiv.org/abs/2609.18520) | [入口](https://github.com/Admire-ljb/AeroWeaver) |
| KINO: A Keyframe Interface for VLM Planning and Whole-Body Control in Humanoid Loco-Manipulation | [详情](../entities/paper-kino.md) | [arXiv:2609.18869](https://arxiv.org/abs/2609.18869) | 待核实 |
| In-Context Robot Learning with VLM Agents | [详情](../entities/paper-gpt-policy.md) | [arXiv:2609.19138](https://arxiv.org/abs/2609.19138) | [入口](https://cheng-haha.github.io/GPT-Policy) |
| GAVEL: Graph World Models for Verified and Efficient Long-Horizon LLM Task Planning | [详情](../entities/paper-agentic-2609-19315.md) | [arXiv:2609.19315](https://arxiv.org/abs/2609.19315) | 待核实 |
| Kinematics-Grounded Agentic AI for Robotic Additive Manufacturing Process Planning | [详情](../entities/paper-agentic-2609-19347.md) | [arXiv:2609.19347](https://arxiv.org/abs/2609.19347) | 待核实 |
| From Rollout to Reset: A Graph-Based Harness for Autonomous Long-Horizon Manipulation Evaluation | [详情](../entities/paper-agentic-2609-19413.md) | [arXiv:2609.19413](https://arxiv.org/abs/2609.19413) | [入口](https://yy-gx.github.io/HALTER/) |
| VABench: Measuring Embodied Spatial Intelligence through Visual Demonstrations, Active Perception, and Metric Control | [详情](../entities/paper-agentic-2609-19554.md) | [arXiv:2609.19554](https://arxiv.org/abs/2609.19554) | [入口](https://github.com/zhangzhongbo2213/VABench) |
| Learning and Transferring Closed-Loop Robot Software | [详情](../entities/paper-agentic-2609-19906.md) | [arXiv:2609.19906](https://arxiv.org/abs/2609.19906) | 待核实 |
| INSPECT: Learning Robot View Selection from Assistant Use | [详情](../entities/paper-inspect-view-selection.md) | [arXiv:2609.20615](https://arxiv.org/abs/2609.20615) | [入口](https://github.com/Kratos-Wen/INSPECT) |
| Coding Agents with Harness for Safe Robot Control | [详情](../entities/paper-agentic-2609-20822.md) | [arXiv:2609.20822](https://arxiv.org/abs/2609.20822) | 待核实 |
| Transferring the Intelligence of VLMs to Robotic Control | [详情](../entities/paper-robodawn.md) | [arXiv:2609.22966](https://arxiv.org/abs/2609.22966) | [入口](https://robodawn.top/) |
| DiagGen: Agentic Generation of Deformable Assets with Sim-based Diagnostics for Robotic Simulation | [详情](../entities/paper-agentic-2609-23103.md) | [arXiv:2609.23103](https://arxiv.org/abs/2609.23103) | [入口](https://diaggen.github.io/) |
| RoboTalk: Learning Multi-Robot Communication and Coordination from Multimodal Demonstrations | [详情](../entities/paper-agentic-2609-23997.md) | [arXiv:2609.23997](https://arxiv.org/abs/2609.23997) | [入口](https://github.com/DorianAtSchool/robotalk) |
| ActiveArena: Benchmarking and Understanding Active Perception in Robotic Manipulation | [详情](../entities/paper-agentic-2609-24124.md) | [arXiv:2609.24124](https://arxiv.org/abs/2609.24124) | [入口](https://leeibo.github.io/ActiveArena) |
| ARSTAG: An Agentic Real2Sim2Real System for Task-Specific Robot Data Generation | [详情](../entities/paper-arstag.md) | [arXiv:2609.24563](https://arxiv.org/abs/2609.24563) | [入口](https://boweili666.github.io/ARSTAG/) |
| Hierarchical Floorplan-Guided Vision-Language Exploration for Embodied Question Answering | [详情](../entities/paper-agentic-2609-26360.md) | [arXiv:2609.26360](https://arxiv.org/abs/2609.26360) | [入口](https://github.com/ntnu-arl/hflex_eqa) |
| EmbodiedSWE: Coding Agents for Long Horizon Dexterous Robotics | [详情](../entities/paper-embodiedswe.md) | [arXiv:2609.27308](https://arxiv.org/abs/2609.27308) | [入口](https://embodiedswe.github.io/) |
| NavProbe: Evidence-Grounded Reasoning with Active Memory Retrieval for Zero-Shot Navigation | [详情](../entities/paper-agentic-2609-27526.md) | [arXiv:2609.27526](https://arxiv.org/abs/2609.27526) | [入口](https://github.com/liujy25/NavProbe) |
| CoRelNav: Collaborative Relational Navigation for Multi-Robot Spatially Constrained Semantic Navigation | [详情](../entities/paper-agentic-2609-27720.md) | [arXiv:2609.27720](https://arxiv.org/abs/2609.27720) | 待核实 |
| Controlling Collectives of AI Agents in Reasoning Space with Spatial Transformers | [详情](../entities/paper-agentic-2609-28247.md) | [arXiv:2609.28247](https://arxiv.org/abs/2609.28247) | 待核实 |
| Watch, Recall, Act: Always-On Robots in Concurrent Embodied Streams | [详情](../entities/paper-watch-recall-act-concurrent-streams.md) | [arXiv:2609.28429](https://arxiv.org/abs/2609.28429) | 待核实 |
| HarnessPAI: An Evolving Harness for Physical AI | [详情](../entities/paper-harnesspai.md) | [arXiv:2609.29166](https://arxiv.org/abs/2609.29166) | [入口](https://darwin-agent.github.io/HarnessPAI) |
| Robo-Harness K1: Harnessing Robot-Use Agents via Perception Augmentation | [详情](../entities/paper-agentic-2609-29389.md) | [arXiv:2609.29389](https://arxiv.org/abs/2609.29389) | [入口](https://github.com/Robo-Harness/k1) |
| RACaP: Agentic Reasoning, Acting, and Coding as Policies for Evolvable Robot Learning | [详情](../entities/paper-racap.md) | [arXiv:2609.29394](https://arxiv.org/abs/2609.29394) | [入口](https://github.com/Robo-Harness/racap) |
| World Action Agent: Harnessing VLMs for Robot Manipulation via World Action Rehearsal | [详情](../entities/paper-world-action-agent-rehearsal.md) | [arXiv:2609.29964](https://arxiv.org/abs/2609.29964) | 待核实 |
| RAPID: Robot Agentic Programming from Demonstrations | [详情](../entities/paper-rapid-agentic-programming.md) | [arXiv:2609.30249](https://arxiv.org/abs/2609.30249) | [入口](https://yuyaoliu.me/projects/rapid) |
| What Stops Recursive Self-Improvement in Robotics? Lessons from 123 Rounds of Agentic Skill Discovery | [详情](../entities/paper-agentic-2609-31760.md) | [arXiv:2609.31760](https://arxiv.org/abs/2609.31760) | 待核实 |
| Find Something You Can't Do: Agentic Real-World Reinforcement Learning for Self-Improving VLA Models | [详情](../entities/paper-agentic-2609-32069.md) | [arXiv:2609.32069](https://arxiv.org/abs/2609.32069) | [入口](http://FIND.github.io) |
| ARS: Agentic Reward System for Robot Learning | [详情](../entities/paper-agentic-2609-34484.md) | [arXiv:2609.34484](https://arxiv.org/abs/2609.34484) | [入口](https://github.com/midea-ai/ars) |
| DexAgent: An Agentic Human2Sim2Robot Framework for Dexterous Manipulation with Self-Evolving Tool Library | [详情](../entities/paper-agentic-2609-35318.md) | [arXiv:2609.35318](https://arxiv.org/abs/2609.35318) | [入口](https://dexagent1.github.io/) |
| CoDimRecon: Agentic Reconstruction of Sim-Ready 3D Scenes with Deformable Curves, Surfaces, and Volumes | [详情](../entities/paper-agentic-2609-36024.md) | [arXiv:2609.36024](https://arxiv.org/abs/2609.36024) | [入口](https://shuzhaoxie.github.io/CoDimRecon/) |
| LEGO-Anything: Coding Agents for 3D Scene Reconstruction | [详情](../entities/paper-agentic-2609-36380.md) | [arXiv:2609.36380](https://arxiv.org/abs/2609.36380) | [入口](https://lego-anything.com) |
| Code4Scene: Benchmarking Coding Agents for Constructing and Editing 3D Scenes | [详情](../entities/paper-agentic-2609-36777.md) | [arXiv:2609.36777](https://arxiv.org/abs/2609.36777) | 待核实 |
| Exemplar2VQA: A Scalable Exemplar-Driven Visual Question Answering Generation Framework via Multi-Agent Coding | [详情](../entities/paper-agentic-2609-37655.md) | [arXiv:2609.37655](https://arxiv.org/abs/2609.37655) | [入口](https://github.com/yingjiayu12/Exemplar2VQA) |
| Explore, Execute, Evolve: A Skill Acquisition and Reuse Loop for Embodied Agents | [详情](../entities/paper-roboskill.md) | [arXiv:2609.37810](https://arxiv.org/abs/2609.37810) | [入口](https://github.com/SII-dannyXSC/RoboSkill) |
| EmbodiRSI: Recursive Self-Improvement for Data-Efficient Robot Adaptation | [详情](../entities/paper-agentic-2609-38905.md) | [arXiv:2609.38905](https://arxiv.org/abs/2609.38905) | 待核实 |
| EgoTools: Towards Tool-Centric Reasoning in Real-World Egocentric Videos | [详情](../entities/paper-agentic-2609-39378.md) | [arXiv:2609.39378](https://arxiv.org/abs/2609.39378) | [入口](https://ropedia.github.io/egotools) |
| Are Frontier VLM Agents Ready to Be Robot Generalists? An Empirical Study with the Embodied Agent Arena | [详情](../entities/paper-agentic-2610-00854.md) | [arXiv:2610.00854](https://arxiv.org/abs/2610.00854) | [入口](https://embodied-agent-arena.github.io/embodied-agent-arena/) |
| Reconstruct, Practice, Go Real: Guided Self-Improvement for Embodied Agents | [详情](../entities/paper-agentic-2610-02204.md) | [arXiv:2610.02204](https://arxiv.org/abs/2610.02204) | [入口](https://rpg-robot.github.io/) |
| Awomo-SimDataEngine: Agentic Simulation-Ready World Generation | [详情](../entities/paper-agentic-2610-02274.md) | [arXiv:2610.02274](https://arxiv.org/abs/2610.02274) | 待核实 |
| 4DCodeBench: Benchmarking Agents on Inverse Graphics of Dynamic Scenes | [详情](../entities/paper-agentic-2610-03715.md) | [arXiv:2610.03715](https://arxiv.org/abs/2610.03715) | [入口](https://4dcodebench.com/) |
| Video2World: Benchmarking Coding Agents for Interactive World Modeling from Embodied Videos | [详情](../entities/paper-video2world-coding-agents-benchmark.md) | [arXiv:2610.04432](https://arxiv.org/abs/2610.04432) | [入口](https://aetherlabsai.github.io/Video2World) |
| EmbodiedSmith: Scaling Embodied Data through Recursive Self-Improvement Flywheel in Simulation | [详情](../entities/paper-agentic-2610-07969.md) | [arXiv:2610.07969](https://arxiv.org/abs/2610.07969) | 待核实 |
| RobotWorld: Benchmarking Multimodal Agents for Robot Use Across Diverse Tasks and Embodiments | [详情](../entities/paper-agentic-2610-10409.md) | [arXiv:2610.10409](https://arxiv.org/abs/2610.10409) | 待核实 |
| Adaptive Task Planning for Long-Horizon Robotic Manipulation Based on Video Priors and Dynamic Scene Graphs | [详情](../entities/paper-agentic-survey-doi-07c1d81a50e5849a.md) | [原始入口](https://www.mdpi.com/1424-8220/26/17/5595) | 待核实 |
| SCOPE: Real-Time Natural Language Camera Agent at the Edge | [详情](../entities/paper-agentic-survey-doi-353abec881f4d997.md) | [原始入口](https://doi.org/10.1145/3757279.3785641) | [入口](https://github.com/HindsboNikolaj/SCOPE) |
| STARS: extending interactive task learning with large language models | [详情](../entities/paper-agentic-survey-doi-ddc6fc88fa219f08.md) | [原始入口](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2026.1848830/full) | [入口](https://github.com/Center-for-Integrated-Cognition/STARS) |
| ManipEvalAgent: Promptable and Efficient Evaluation Framework for Robotic Manipulation Policies | [详情](../entities/paper-agentic-survey-iclr-2026-8833c8aa.md) | [原始入口](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8833c8aa10542d24d693bbaf6a4598f5-Abstract-Conference.html) | 待核实 |
| Reflective Planning: Vision-Language Models for Multi-Stage Long-Horizon Robotic Manipulation | [详情](../entities/paper-agentic-survey-pmlr-v305-feng25b.md) | [原始入口](https://proceedings.mlr.press/v305/feng25b.html) | [入口](https://github.com/yunhaif/reflect-vlm) |
| DynaHarness: A Dynamic Physical Harness for Self-Evolving Robot Agents | [详情](../entities/paper-agentic-2609-40306.md) | [arXiv:2609.40306](https://arxiv.org/abs/2609.40306) | [入口](https://denghaoyuan123.github.io/Dynaharness_page/) |
| UniIntervene: Agentic Intervention for Efficient Real-World Reinforcement Learning | [详情](../entities/paper-agentic-2606-12372.md) | [arXiv:2606.12372](https://arxiv.org/abs/2606.12372) | [入口](https://denghaoyuan123.github.io/UniIntervene-project/) |
| DexHoldem: An Agentic Robotics Benchmark for Dexterous Manipulation in Texas Hold'em | [详情](../entities/paper-dexholdem.md) | [arXiv:2605.18727](https://arxiv.org/abs/2605.18727) | [入口](https://dexholdem.github.io/Dexholdem/) |
| SEES: A Self-Evolving Embodied System via Failure-Guided VLA Policy Adaptation | [详情](../entities/paper-agentic-2609-32698.md) | [arXiv:2609.32698](https://arxiv.org/abs/2609.32698) | 待核实 |
| Embodied First Exam | [详情](../entities/embodied-first-exam.md) | [arXiv:2611.12177](https://arxiv.org/abs/2611.12177) | [入口](https://www.embodied-first-exam.ai/) |
| Has GPT-6-Astra Achieved Embodied Intelligence? | [详情](../entities/paper-gpt-6-astra-embodied-intelligence.md) | [arXiv:2610.22471](https://arxiv.org/abs/2610.22471) | [入口](https://sensenova.ai/has-gpt-6-astra-achieved-embodied-intelligence) |
| Embodied Playground: A Long-Horizon Agentic Robotics Benchmark for Physical, Strategic, and Spatial Reasoning | [详情](../entities/paper-embodied-playground.md) | [arXiv:2610.27039](https://arxiv.org/abs/2610.27039) | [入口](https://winniechen2002.github.io/Agent-bench-website/) |
| Agentic World Action Models | [详情](../entities/paper-aw-0-agentic-world-action-models.md) | [arXiv:2610.30136](https://arxiv.org/abs/2610.30136) | [入口](https://agentic-wam.github.io/) |
| Scaling Online Exploration for Robot Agents | [详情](../entities/rax-scaling-online-exploration.md) | [arXiv:2610.22496](https://arxiv.org/abs/2610.22496) | [入口](https://robot-agent-exploration.com/) |
| Flora: An Open Model Suite for Scaling Robotics Data Engines | [详情](../entities/flora-robotics-data-engine.md) | [arXiv:2610.31779](https://arxiv.org/abs/2610.31779) | [入口](https://research.nvidia.com/labs/gear/flora/) |
| LiteReality-Agent: An Agentic System for Interactable 3D Indoor Scene Reconstruction | [详情](../entities/litereality-agent.md) | [arXiv:2610.01863](https://arxiv.org/abs/2610.01863) | [入口](http://Room.py) |
| EmbodiedEvo: Self-Evolving Coding Agent For Physical Intelligence | [详情](../entities/paper-embodied-evo-coding-agent.md) | [arXiv:2610.18867](https://arxiv.org/abs/2610.18867) | [入口](https://lab.einsia.ai/embodiedevo/) |
| RobotAgentBench: Towards Open-world Robot Autonomy | [详情](../entities/paper-open-world-robot-autonomy.md) | [arXiv:2610.34649](https://arxiv.org/abs/2610.34649) | [入口](https://aetherlabsai.github.io/RobotAgentBench/) |
| Profiling a Frontier Agent with EBench: From Direct Control to Harness with Policy | [详情](../entities/paper-ebench-frontier-agent-profiling.md) | [arXiv:2610.35832](https://arxiv.org/abs/2610.35832) | [入口](https://internrobotics.github.io/EBench-Astra-Tech-Report/) |
| EmbodiedLab: Benchmarking Embodied Agents That Act to Know | [详情](../entities/paper-embodiedlab.md) | [arXiv:2610.35385](https://arxiv.org/abs/2610.35385) | [入口](https://hexafuture.ai/benchmarks/embodiedlab/) |
| How High Can GPT-6 Astra Climb in Contact-Rich Manipulation? PhysLadder: A Hierarchical, Matched Sim-Real Benchmark for Physical Interaction | [详情](../entities/paper-agentic-2610-34527.md) | [arXiv:2610.34527](https://arxiv.org/abs/2610.34527) | [入口](https://github.com/PhysLadder-Benchmark/PhysLadder) |
| Physical RSI on RoboCasa | [详情](../entities/project-agentic-project-physical-rsi-robocasa.md) | [原始入口](https://stacx-lab.github.io/physical-rsi/) | [入口](https://stacx-lab.github.io/physical-rsi/) |
| Spotter: Let the Embodied Model Lead, and the VLM Reflect for It | [详情](../entities/paper-spotter.md) | [arXiv:2609.36808](https://arxiv.org/abs/2609.36808) | [入口](https://zqc3117.github.io/Spotter/) |
| Democratizing Robot-Use Agents: A Unified Harness with Open Models | [详情](../entities/paper-uni-robot-agent.md) | [arXiv:2611.01560](https://arxiv.org/abs/2611.01560) | [入口](https://uni-robot-agent.com) |
| Embodied Agents Take Control: Minimal-Interface Zero-Shot Agents Rival Industrial-Scale Policies in Vision-and-Language Navigation | [详情](../entities/paper-agentic-2607-26148.md) | [arXiv:2607.26148](https://arxiv.org/abs/2607.26148) | [入口](https://github.com/jianzhou0420/MIP) |
| MJev-Spatial: System One Spatial Intelligence via Native Attention Matching | [详情](../entities/paper-agentic-2610-22276.md) | [arXiv:2610.22276](https://arxiv.org/abs/2610.22276) | [入口](https://github.com/Fr0zenCrane/MJev-Spatial) |
| D&A: Decoupling Description and Assessment Enables VLMs as Zero-Shot Robotic Reward Models | [详情](../entities/paper-dna.md) | [arXiv:2611.03622](https://arxiv.org/abs/2611.03622) | [入口](https://weirdlabuw.github.io/dna) |
| ASENA: Self-evolving Agents for Embodied Navigation | [详情](../entities/paper-asena-self-evolving-agents.md) | [arXiv:2609.39207](https://arxiv.org/abs/2609.39207) | [入口](https://research.nvidia.com/labs/gear/asena) |

## 局限与待办

没有 arXiv 编号的条目保留 DOI、出版方、报告或项目原始地址；未找到独立项目入口的条目标为待核实，不能将论文地址冒充项目页。清单题名和后续 arXiv 标题可能存在差异。索引原文通读仅指固定版本的目录与分类，不表示已逐一验证外链、逐篇通读或复现；具体证据以对应详情和论文为准。

## 流程总览

```mermaid
flowchart LR
    Repo["Awesome-Agentic-Robots 快照 (56f7732)"] --> P1["papers.yaml (307 条)"]
    Repo --> P2["additional_papers.yaml (23 条)"]
    P1 --> Merge["合并与身份去重 · 330 条记录"]
    P2 --> Merge
    Merge --> Reuse["复用已有详情节点 (保持原状态)"]
    Merge --> Stub["复用或补建独立入口"]
    Reuse --> Audit["逐项核对论文、实验与源码"]
    Stub --> Audit
```

## 关联页面

- [Agentic Robots 综述](../entities/paper-towards-agentic-robots-survey.md)
- [VLA](../methods/vla.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md)：对照策略接口、编排与恢复边界。

## 参考来源

- [官方清单来源归档](../../sources/repos/awesome-agentic-robots-survey-index.md)
- [固定快照](https://github.com/chonghanqin/Awesome-Agentic-Robots/tree/56f77326c08b9cc5918d50d379f2c35955bcc2a5)

## 推荐继续阅读

- [综述 arXiv v1 全文](https://arxiv.org/html/2610.20442v1)：引用原论文定义、分类与结论，不把动态清单新条目追溯为论文引用。
- [作者仓库的贡献与元数据约定](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/56f77326c08b9cc5918d50d379f2c35955bcc2a5/CONTRIBUTING.md)：核对首次公开日期、分类与代码入口的标记规则。

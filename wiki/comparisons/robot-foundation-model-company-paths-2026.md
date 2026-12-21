---
type: comparison
tags: [embodied-ai, vla, world-action-model, humanoid, whole-body-control, sim2real]
status: complete
updated: 2026-12-21
related:
  - ../entities/robotera.md
  - ../entities/rai-institute.md
  - ../concepts/world-action-models.md
  - ../methods/vla.md
  - ../concepts/embodied-three-layer-control-architecture.md
  - ../overview/vla-evolution-lineage.md
  - ../overview/wam-motion-control-five-paths.md
  - ../entities/delta-0-humanoid-foundation-model.md
  - ../entities/reward-ai-robotics.md
  - ../entities/paper-dpc.md
  - ../entities/roboparty.md
  - ../overview/xpeng-iron-54-patents-technology-map.md
  - ../overview/li-auto-machembodied-4-papers-technology-map.md
  - ../entities/xiaomi-robotics-1.md
  - ../entities/generalist-ai-robotics.md
  - ../entities/beingbeyond.md
  - ../entities/rhoda-ai.md
  - ../entities/motphys.md
  - ../entities/noitom-robotics.md
  - ../entities/gamma-robotics.md
  - ../entities/spirit-ai.md
  - ../entities/agility-robotics.md
  - ../entities/agility-wbc-foundation-model.md
  - ../entities/sunday-robotics.md
  - ../entities/alibaba.md
  - ../entities/joyai.md
  - ./autonomous-driving-embodied-intelligence-2013-2026.md
original:
  - ../../sources/papers/gr00t_n1_reading_arxiv_2503_14734_company_paths.md
  - ../../sources/papers/pi05_reading_arxiv_2504_16054.md
sources:
  - ../../sources/sites/spirit-ai.md
  - ../../sources/blogs/spirit_ai_spirit_v1_5_blog_2026-01-11.md
  - ../../sources/sites/motphys.md
  - ../../sources/sites/noitom-robotics.md
  - ../../sources/sites/gamma-robotics.md
  - ../../sources/sites/rhoda-ai.md
  - ../../sources/sites/amazon-far.md
  - ../../sources/sites/company-roadmap-date-audit-2026-10-08.md
  - ../../sources/sites/robotera.md
  - ../../sources/sites/rai-institute.md
  - ../../sources/sites/robot-foundation-model-company-research-2026.md
  - ../../sources/sites/deltai-com.md
  - ../../sources/sites/rewardai.md
  - ../../sources/sites/symbiosis-robotics-dpc.md
  - ../../sources/repos/party_os.md
  - ../../sources/sites/xpeng-robotics-unit.md
  - ../../sources/blogs/wechat_li_auto_me_brain_vlm_u0_dex_2026-09-25.md
  - ../../sources/sites/research-beingbeyond-com.md
  - ../../sources/sites/agility-robotics.md
  - ../../sources/sites/sunday-robotics.md
  - ../../sources/sites/alibaba-robotics.md
  - ../../sources/sites/joyai-embodied-ai.md
summary: "按世界/动作基础模型、通用人形整机、强全身控制三种阅读视角，对照多家团队的公开技术路线与复现边界。"
---

# 机器人基础模型与通用人形：公司技术路线对照（2026）

## 一句话定义

把公司技术分享按**世界与动作建模、整机层级控制、全身技能与仿真迁移**三种阅读视角组织，可以更快找到训练目标、动作接口和真机闭环的不同答案；一家公司可以同时出现在几条路线中。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 由视觉和语言条件生成机器人动作 |
| WAM | World-Action Model | 联合或级联建模世界后果与动作的模型族；须逐项目检验推理接口 |
| WBC | Whole-Body Control | 全身运动与接触约束的协调控制 |
| RTC | Real-Time Action Chunking | 在执行中衔接新旧动作块以减小推理停顿 |
| RL | Reinforcement Learning | 用交互反馈优化策略 |

## 为什么重要

各家公司的发布材料用词相近（VLA、世界模型、全身控制），但训练目标、动作接口和开放范围差别很大。若不先按阅读视角拆开，容易把演示当成可复现资产，或把不同本体、任务的成功率放在一起排名。本页给出一个统一的追问框架，帮助判断「某条路线究竟公开了什么、哪一层靠什么闭环」。

延伸产业视角：从 **2013–2026 智能驾驶发展史**比较算法、数据闭环、Tier 1 / 全栈分工和商业化边界，请读 [智能驾驶四时代 → 具身智能六维映射](./autonomous-driving-embodied-intelligence-2013-2026.md)。该页区分一手事实与产业预测，不把 Mobileye/Cruise 个案当成机器人赛道的确定性终局。

## 30 秒读懂

- **三种视角对应机器人栈的三层**：上层“看懂世界、生成动作”（VLA / WAM），中层“大小脑怎么接”（整机接口），下层“身体怎么稳稳做出来”（WBC、仿真迁移）。见下方分层图。
- **公司不是互斥赛道**：1X、NVIDIA、Galbot、LimX、Unitree、德塔智能、小鹏机器人在矩阵里都横跨两列以上。
- **“有模型名” ≠ “能复现”**：开放程度差异很大，从“代码 + 权重”到“只有博客叙述”都有；复现前逐项核对代码、权重、数据、真机接口。
- **不能排名**：各家任务、本体、频率、测评环境不同，本页只做路线对照，不是基准测试。

## 一张图：三种视角落在机器人栈的哪一层

```mermaid
flowchart TB
  subgraph L1 ["① 世界与动作基础模型 / VLA"]
    direction LR
    IN["相机图像 + 语言指令<br/>（+ 人类视频 / 机器人数据预训练）"]
    WM["世界预测<br/>未来观测 / 视频"]
    ACT["动作生成<br/>动作块 chunk / Flow"]
    IN --> ACT
    IN -.->|"部分路线"| WM
    WM -.->|"推理时是否真的运行？须逐项核查"| ACT
  end
  subgraph L2 ["② 整机与大小脑接口"]
    IF["输出什么给下层？<br/>关节目标 / 运动 latent / 高层指令"]
  end
  subgraph L3 ["③ 强全身技能 / Real2Sim2Real"]
    direction LR
    SIM["仿真训练<br/>接触、跌倒、扰动覆盖"]
    WBC["全身控制 WBC<br/>高频低层执行"]
    SIM -->|"sim2real"| WBC
  end
  ACT --> IF
  IF --> WBC
  WBC --> ROBOT["人形真机"]
```

读图要点：

- **虚线是最常被宣传混淆的地方**：“有世界模型”不代表推理时走了“世界预测 → 动作”这条边；读每个项目时确认它实际用了哪条边。
- **第 ② 层决定延迟闭环**：上层模型慢、下层控制快，中间接口的形式决定谁负责高频稳定。
- **第 ③ 层的难点在仿真覆盖**：接触、跌倒、损伤能否在仿真中出现，决定策略能否上真机。

## 公司 × 视角矩阵

● = 本页主要代表作品落在此列；○ = 公开材料有涉及、可作补充对照；空 = 本页未归入该视角。依据为已收录的官方入口，**非完整业务盘点**。

| 公司 / 团队 | ① 世界与动作 / VLA | ② 整机与接口 | ③ 全身技能 / 仿真 | 代表作品 |
| --- | :---: | :---: | :---: | --- |
| [Physical Intelligence](../../sources/sites/pi-website-technical-articles.md) | ● |  |  | π₀→π₀.₇、FAST、Hi Robot、KI、RTC、π*₀.₆、MEM |
| [1X](../entities/1x-technologies.md) | ● | ● |  | [Redwood 策略](../entities/1x-redwood-policy.md)、World Model、NEO |
| Google DeepMind | ● |  |  | Gemini Robotics |
| [星动纪元 ROBOTERA](../entities/robotera.md) | ● | ● | ● | [VPP](../entities/paper-shenlan-wm-02-vpp.md)、ERA-42、L7 / M7 / XHAND、[Humanoid-Gym](../entities/humanoid-gym.md)、控制与数采接口 |
| Galaxea 星海图 | ● |  |  | G0、Fast-WAM |
| [AgiBot 智元](../../sources/sites/agibot-world.md) | ● |  |  | GO 系列、AgiBot World 数据 |
| [Galbot 银河通用](../entities/galbot-astrabrain.md) | ● |  | ● | AstraBrain-WAM、[WBC 0.5 / Humanoid-GPT](../entities/paper-humanoid-gpt.md)、GraspVLA |
| [Figure](../entities/figure-ai.md) |  | ● |  | Helix → [Helix 02](../entities/helix-02.md) → Helix 2.5 |
| [Skild AI](../entities/skild-ai.md) |  | ● | ● | Skild Brain / LocoFormer / S1 / 自博弈 |
| [NVIDIA](../entities/isaac-gr00t.md) | ○ | ● | ● | GR00T、Cosmos、Isaac Lab、GR00T Control |
| [Amazon FAR](../../sources/sites/amazon-far.md) | ○ | ● | ● | [OmniRetarget](../entities/paper-hrl-stack-03-omniretarget.md)、[ResMimic](../entities/paper-resmimic.md)、[TWIST2](../entities/paper-twist2.md)、[RPL](../entities/paper-rpl-robust-humanoid-perceptive-locomotion.md)、[PHP](../entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md)、[LadderMan](../entities/paper-ladderman-humanoid-perceptive-ladder-climbing.md)、[holosoma](../entities/holosoma.md) |
| LimX 逐际动力 |  | ● | ● | COSA、FluxVLA、腿足技能 |
| Unitree 宇树 |  | ● | ● | G1、UnifoLM、控制生态 |
| [Light Origins 亮源新创](../entities/light-o1.md) | ○ |  | ● | Light-O1、REACT、Parkour、Nav |
| [Delta Intelligence 德塔智能](../entities/delta-0-humanoid-foundation-model.md) | ● | ● | ○ | Δ₀（潜空间 world–action brain + 69-DoF 全身控制器） |
| [Robbyant 蚂蚁灵波](../entities/robbyant.md) | ● |  |  | LingBot-VLA 2.0、LingBot-VA、LingBot-World（另有 Vision / Depth / Map / Video 感知与预训练层） |
| [Reward AI 励元智能](../entities/reward-ai-robotics.md) | ● | ○ |  | OM-1（仅人类穿戴示范的通才操作策略 + Control Any Body 高频控制层） |
| [共生知行（Symbiosis Robotics）](../entities/paper-dpc.md) |  | ● | ○ | DPC（去掉运动 latent 接口，视觉 / 语言 / 本体直出 G1 关节 PD 目标） |
| [RAI Institute](../entities/rai-institute.md) |  |  | ● | [ZEST](../entities/paper-zest.md)、[Sumo](../methods/sumo.md)、[AthenaZero](../entities/paper-athenazero.md)、Robot Juggling、SMPC-to-RL、[Exploy](../entities/exploy.md) |
| [RoboParty 萝博派对](../entities/roboparty.md) | ○ | ● | ● | [Roboto Origin](../entities/roboto-origin.md)、Party OS、hhtools、MimicLite、UFO / TeCH、INTACT |
| [BeingBeyond 智在无界](../entities/beingbeyond.md) | ● |  | ● | [Being-H0](../entities/paper-notebook-being-h0-vision-language-action-pretraining-from.md) → [H0.5](../entities/cn-os-being-h.md) → [H0.7](../methods/being-h07.md) → H0.8、[Being-M0.7](../entities/paper-being-m07-humanoid-latent-wam.md)、[BumbleBee](../entities/paper-notebook-from-experts-to-a-generalist.md)、[FAST](../entities/cn-os-fast.md)、[DemoHLM](../entities/paper-loco-manip-161-136-demohlm.md) |
| [XPENG Robotics 小鹏机器人](../overview/xpeng-iron-54-patents-technology-map.md) | ● | ● | ● | [XPACE](../entities/paper-xpace.md)、[AnyWorld](../entities/paper-anyworld.md)、[UniT](../entities/paper-unit-unified-physical-language.md)、[ROVE](../entities/paper-rove-humanoid-vla-intervention.md)、[IronMind](../entities/paper-ironmind.md)、IRON 专利、[DeepInsight](../entities/deepinsight.md)、[Athena-WBC](../entities/paper-athena-wbc-humanoid-longtail.md)、[R2S-EGO](../entities/paper-r2s-ego.md) |
| [Xiaomi Robotics 小米机器人](../entities/xiaomi-robotics-1.md) | ● |  |  | [Xiaomi-Robotics-0](../entities/xiaomi-robotics-0.md)、[Xiaomi-Robotics-1](../entities/xiaomi-robotics-1.md)、[U0](../entities/xiaomi-robotics-u0.md)、[UCAG-P](../entities/paper-ucag-p.md)、[TacRefineNet](../entities/paper-tacrefinenet-tactile-grasp-refinement.md)、[ViTacPhys](../entities/paper-vitacphys.md) |
| [X Square Robot 自变量机器人](../entities/cn-os-wall-x.md) | ● |  |  | [WALL-OSS](../entities/cn-os-wall-x.md) → [WALL-OSS-0.5](../entities/paper-wall-oss-0-5.md)、[X-Tokenizer](../entities/cn-os-x-tokenizer.md)、[WALL-WM](../entities/paper-rcl-2606-01955-wall-wm-carving-world-action-modeling-at-the-eve.md)、[WALL-SS](../entities/paper-wall-ss.md)、[HOST](../entities/paper-host-one-shot-human-video.md)；数采 [XRZero-G0](../entities/xrzero-g0.md)、[TwinDEX](../entities/twindex.md) |
| [Generalist AI](../entities/generalist-ai-robotics.md) | ● |  |  | [GEN-0](../entities/generalist-gen0.md) → [GEN-1](../entities/generalist-gen1.md) → [千手](../entities/generalist-gen1-thousand-hands.md) → [GEN-1.5](../entities/generalist-gen15-one-shot.md)、[物理常识](../entities/physical-commonsense-generalist.md) |
| [Rhoda AI](../entities/rhoda-ai.md) | ● |  |  | [DVA](../entities/rhoda-direct-video-action.md) → [网络视频预训练 scaling](../entities/rhoda-scaling-web-video-pretraining.md) → [触觉 + DVA](../entities/rhoda-dva-tactile-sensing.md) |
| [Simate 硅基伙伴](../entities/simate.md) | ● |  |  | [Simate-beta](../entities/simate-beta.md)、Sinfra / Sipai / AutoResearch / RoboScientist |
| [Aether AI](../entities/aether-ai.md) | ● | ● |  | [CausalWM](../entities/paper-causalwm.md)、[CD-LAM](../entities/paper-cd-lam.md)、[RSIAgent](../entities/aether-rsiagent.md)、[CRIS-0](../entities/aether-cris-0.md) |
| [Motphys 谋先飞](../entities/motphys.md) |  |  | ○ | [MotrixSim / MotrixLab](../entities/motrix.md)、[GS-Playground](../entities/gs-playground.md)、[UniLab](../entities/unilab.md) |
| [诺亦腾机器人（Noitom Robotics）](../entities/noitom-robotics.md) |  | ○ | ○ | Adam-U 联合遥操作平台、ModalityNet、[HiPHI](../entities/paper-hiphi.md)、[UMR](../entities/paper-umr-unified-motion-retargeting.md) |
| [光轮智能 Lightwheel](../entities/lightwheel.md) |  | ○ | ● | [SimReady](../entities/lightwheel-simready.md) / [SimReadyGen](../entities/lightwheel-simreadygen.md)、[RoboFinals](../entities/lightwheel-robofinals.md)、[LW-BenchHub](../entities/cn-os-lw-benchhub.md)、[EgoSuite](../entities/lightwheel-egosuite.md) |
| [西湖机器人 Westlake Robotics](../entities/westlake-robotics.md) | ○ | ● | ● | [GAE](../entities/paper-gae-general-action-expert.md)、[TITAN O1](../entities/westlake-titan-o1.md)、[傲天 U1](../entities/westlake-aotian-u1.md)、LM-VLM |
| [源策未来 Archon Robotics](../entities/archon-robotics.md) | ○ | ● | ● | [Whole-Body Intelligence](../entities/archon-whole-body-intelligence.md)、[RoboNaldo](../entities/paper-robonaldo-humanoid-soccer-shooting.md)、[EgoHumanoid-V2](../entities/paper-egohumanoid-v2.md) |
| [伽马智能 Gamma Robotics](../entities/gamma-robotics.md) | ○ | ● | ● | [NEXUS](../entities/paper-nexus-terrain-adaptive-teleoperation.md)、[TTCO](../entities/paper-ttco-test-time-compute-humanoid-bfm.md)、[GR-BC](../entities/paper-gr-bc.md)、[KODA](../entities/paper-koda-egocentric-vla.md)、[LocoManiLab](../entities/paper-locomanilab.md)、GBot-W / GData |
| [Li Auto 理想汽车（具身）](../overview/li-auto-machembodied-4-papers-technology-map.md) | ● |  |  | MachEmbodied：[ME-Brain 1.0](../entities/paper-me-brain-1-0.md)、[ME-VLM](../entities/paper-me-vlm.md)、[ME-U0](../entities/paper-me-u0.md)、[ME-Dex 1.0](../entities/paper-me-dex-1-0.md) |
| [Spirit AI 千寻智能](../entities/spirit-ai.md) | ● | ○ |  | [Spirit-v1.5](../entities/cn-os-spirit-v1-5.md)、Spirit v1.6 / Omni、[Legato](../entities/paper-legato.md)、[HuMI](../entities/paper-notebook-humanoid-manipulation-interface.md)、[OpenHLM](../entities/paper-loco-manip-161-154-openhlm.md)、[Emergent Transfer](../entities/paper-emergent-transfer-cross-config.md)、[VGE](../entities/paper-vge-2611-22625.md)、Moz1 / Moz2 / uDAS |
| [Agility Robotics 敏捷机器人](../entities/agility-robotics.md) | ○ | ● | ● | Digit 1–5 整机与[硬件第一性](../entities/paper-physical-ai-mechanical-hardware.md)、[WBC Motor Cortex & Isaac Lab Sim2Real](../entities/agility-wbc-foundation-model.md)、Cognition/Skills/Controls 三层栈、IGX Thor + Halos 协作安全与 CAP/RaaS |
| [Sunday Robotics 周日机器人](../entities/sunday-robotics.md) | ● | ○ |  | [ACT-1](../entities/sunday-robotics-act1.md)（1:1 Skill Capture Glove + Skill Transform）、[ACT-2](../entities/sunday-robotics-act2.md)、[Solve 标准](../concepts/robotics-solve-standard.md)、Memo 27-DoF 轮式整机与[家庭 Beta](../entities/sunday-memo-home-beta.md) |
| [阿里巴巴（Alibaba）](../entities/alibaba.md) | ● |  | ○ | 达摩院 Rynn 系列（`WorldVLA`、`RynnVLA-002`、`RynnUnify`、`RynnWorld-Latent`）、高德 `ABot`/`DreamX-World`、通义 `Wan`/`Qwen-Robot`、端侧引擎 `MNN` 与 `EgoAlign`/`λ₀` 第一视角人机对齐与全身预训练（与蚂蚁集团 Robbyant 独立建档） |
| [京东探索研究院（JoyAI）](../entities/joyai.md) | ● |  |  | [EgoLive](../entities/paper-ego-02-egolive.md) 记录人类示范，[JoyAI-Sim](../entities/paper-joyai-sim.md) 检查轨迹与筛选策略，[JoyAI-RA 0.5](../entities/paper-joyai-ra-05.md) 同时利用视频动态与动作标签。仿真案例聚焦桌面操作。 |

NVIDIA 的 ○ 对应 Cosmos 世界生成；Light Origins 的 ○ 对应 Light-O1 的视觉语言动作预训练（见[来源索引](../../sources/sites/robot-foundation-model-company-research-2026.md)）；德塔智能的 ○ 对应 Δ₀ 全身控制器的人体动作跟踪训练与 real-to-sim-to-real 评测（见 [deltai.com 归档](../../sources/sites/deltai-com.md)）；Reward AI 的 ○ 对应 OM-1 与仿真 RL 训练的异步高频控制层跨工业臂 / 人形部署（见 [rewardai.com 归档](../../sources/sites/rewardai.md)）；Symbiosis 的 ● 对应 DPC 对「VLA/WAM → 冻结全身跟踪器」接口的替代主张，○ 对应 DriftDistill 闭环恢复蒸馏（见 [DPC 项目页归档](../../sources/sites/symbiosis-robotics-dpc.md)）。千寻智能（Spirit AI）的 ① 对应 Diverse Collection、Spirit-v1.5 / 闭源 Spirit v1.6（VLA + 世界模型）与 Legato / Emergent Transfer / VGE 等基础模型研究，② 的 ○ 对应 Moz1 / Moz2 全力控轮式人形、`MozRobot SDK`、STO 安全阻抗控制、Agent 模糊指令翻译及 OpenHLM 全身 VLA（另注：uDAS 数据金字塔与 v1.6 模型闭源，RoboArena 2026 年 6–8 月登顶与榜单改版撤榜口径见[官网归档](../../sources/sites/spirit-ai.md)）。

智在无界（BeingBeyond）的 ① 对应 Being-H 灵巧操作线（H0 人类视频 VLA → H0.5 统一动作空间 → H0.7 潜空间 WAM → H0.8 触觉 WAM）与 VIPA-VLA、JALA 等 VLA 预训练研究，③ 对应 BumbleBee / FAST / RLPF 全身控制、DemoHLM 与 Being-M0.7 人形移动操作；官网有 D1 桌面灵巧臂与 U1 数采设备，但未发布人形整机，② 留空。2024 年的 Being-M0 / Being-VL-0 早于公司成立，按官网 Research 页收录（[Research 站核查](../../sources/sites/research-beingbeyond-com.md)）。

RoboParty 的 ○ 对应 Lab 联署 [INTACT](../entities/paper-intact.md)世界模型研究；工程重心是整机与运控基础设施。hhtools 动作准备之后，MimicLite 监督跟踪与 UFO 无监督运控是并行分支；VLA / Agent 仍按官方路线规划读取，见[技术地图](../overview/roboparty-lab-party-os-technology-map.md)。

小鹏机器人的三列分别对应 XPACE / AnyWorld / UniT / ROVE / IronMind 的世界–动作与 VLA 研究、IRON 整机专利与 S2/S1/S0 统一评测、Athena-WBC 长尾全身控制与 R2S-EGO Real2Sim；均为独立论文，不假定已集成为同一产品栈。源策未来的 ② 对应「全身智能」栈里的原生人形模型 S1，③ 对应 S0.5 / S0 动作生成与全身控制及 RoboNaldo、EgoHumanoid-V2，○ 对应 S2 任务语义层；目前只有路线博客与两篇署名论文，无公司自有模型发布（[官网归档](../../sources/sites/archon-tech.md)）。伽马智能的 ② 对应 GBot-W 轮式双臂人形与 GData 数采套件，③ 对应 NEXUS、TTCO、KODA、LocoManiLab，○ 对应 GR-BC 的 VLA 后训练与官网自报的 PRTS 操作模型；官网 Research 页另列的 TextOp、HUSKY 等多早于公司成立，按 TeleAI 团队成果处理，不计为公司作品（[官网归档](../../sources/sites/gamma-robotics.md)）。西湖机器人的 ② 对应 TITAN O1 / 傲天 U1 整机与「大脑 + 小脑」分层，③ 对应 GAE 实时全身遥操作与运控，○ 对应只在官网露出名称与演示的 LM-VLM 大脑；创始人王东林所在西湖大学 MiLAB 的论文不计为公司成果（[官网归档](../../sources/sites/wlrobo-com.md)）。光轮智能不训练自有基础模型：③ 的 ● 对应 SimReady 物理资产、RoboFinals / LW-BenchHub 仿真评测与 Newton / Isaac Lab-Arena 合作，○ 对应 GR00T N1 人形进汽车产线等部署案例；EgoSuite 人类数据服务于各家 ① 的训练（[博客索引](../../sources/sites/lightwheel-blog-index.md)）。Aether AI 的 ● 对应 CausalWM / CD-LAM 等因果世界模型与潜动作研究，② 对应 CRIS-0「因果智能体 + 世界模型 + 工具接口」的真机系统；CRIS-0 的世界模型是否就是 CausalWM，官方文章未写明。博客上的 TC-WM、Geometry of Contact、SCAR 论文署名为 UCSD 等，不算公司论文（[博客索引](../../sources/sites/aetherlabs-blog-index.md)）。Simate 只归入 ①：唯一模型 Simate-beta 是 RoboDojo 上标为 VLA 的快系统策略，其余为平台与自动化研究工具；名次与成绩以 RoboDojo 仿真榜日期为准，媒体材料多为公司披露。Generalist AI 只归入 ①：官网 10 篇博文围绕从零训练的具身基础模型（GEN 系列）、预训练 scaling 与跨末端泛化；公开材料未发布整机或独立全身控制，数字均为公司自报（[博文索引](../../sources/sites/generalistai-blog-index.md)）。自变量机器人只归入 ①：官网 8 篇技术博文以 VLA、动作分词与世界模型为主；XRZero-G0 / TwinDEX 属数据采集设备，Quanta 系列整机在本库暂无详情，不据此填 ② / ③（[官网列表核查](../../sources/sites/x2robot-blog-research-index.md)）。小米机器人只归入 ①：已收录作品集中在 VLA、世界基础模型与视触觉灵巧操作；CyberDog / CyberOne 整机在本库暂无独立详情，不据此填 ② / ③。理想汽车只归入 ①：四篇 MachEmbodied 论文覆盖记忆、认知、理解–生成与触觉 WAM，已归档材料未见人形整机或全身控制发布；ME-Dex 1.0 论文署名为 "Foundation Model, Li Auto Inc."，见[四篇地图](../overview/li-auto-machembodied-4-papers-technology-map.md)。

星动纪元的三列分别对应 VPP 视频预测表征、L7 / M7 / XHAND 与数据/控制接口、Humanoid-Gym 人形 RL；研究和产品属于不同节点，不假定一个统一模型已贯通且完整开放，见[公司与日期核查](../../sources/sites/robotera.md)。

RAI Institute 是研究机构，本轮主视角为全身技能、动态操作与仿真迁移。官网也研究物理交互基础模型；不据此将已收录项目判为通用 VLA / WAM，或视作统一人形整机产品，见[机构与路线](../entities/rai-institute.md)。

Amazon FAR 是 Amazon 内部的 Frontier AI & Robotics 研究与工程团队；按企业团队收录到公司路线。当前代表作品重点是全身数据、遥操作与感知控制，基础模型方向见官方招聘说明；不据此认定已公开统一 WAM 或完整人形产品。2024 年仅用作团队扩充事件的排序锚点，确切成立日未确认，见[官方来源核查](../../sources/sites/amazon-far.md)。

Motphys 是仿真与训练基础设施公司，不训练机器人基础模型，三列均不填 ●：③ 记 ○ 仅表示其仿真引擎与训练框架服务于全身控制 RL 训练。成立时间取 36氪报道的 2020 年 10 月（官网关于页只写「自 2021 年起」）；GS-Playground 与 UniLab 为多机构联合署名，不算公司单独成果（[官网归档](../../sources/sites/motphys.md)）。

Rhoda AI 只归入 ①：官网 3 篇研究博文围绕「互联网规模视频预训练 + 逆动力学模型把预测画面转成动作」的闭环视频预测控制（DVA），依次给出数据效率、真机 scaling 与触觉扩展；公开材料未发布整机或独立全身控制，不据此填 ② / ③。成立时间官方未写，只在新闻稿称公开亮相前隐身 18 个月，2024 年仅为排序锚点；4.5 亿美元 A 轮为公司公告，17 亿美元估值只见媒体标题；数字均为公司自报（[官网归档](../../sources/sites/rhoda-ai.md)）。

Agility Robotics 以 ②（Digit 1–5 被动动力学、摆线分级柔顺与 IGX Thor + NVIDIA Halos 孤岛协作安全整机，[公司档案](../entities/agility-robotics.md)）和 ③（Isaac Lab 六个月闭链脚尖 Sim2Real 对齐 + `<1M` LSTM Motor Cortex + Min-Step MPC，[WBC 专页](../entities/agility-wbc-foundation-model.md)）为主路线；① 记 ○ 表示其 Cognition 慢层集成第三方 VLM/LLM 与 3D 开放词表状态机（例如 Gemini 预览与 GTC 演示），而非自建自研万亿参数 VLA/WAM 主力模型，且官方*ChatGPT 时刻*署名文章明确主张多专门模型 Agentic 协同路线（[官网归档](../../sources/sites/agility-robotics.md)）。

阿里巴巴以 ①（通义 `Wan`、达摩院 `WorldVLA`/`RynnVLA-002`/`RynnUnify`/`RynnWorld-*`、高德 `ABot`/`DreamX-World`、Qwen `Qwen-VLA`/`Qwen-Robot*` 四支并行研发与 `MNN` 端侧部署，[公司总览](../entities/alibaba.md)）为主路线；③ 记 ○ 表示 `EgoAlign` 与 `λ₀` 面向异构人形遥操作/全身控制对齐，而非自研商业人形整机硬件；同时与蚂蚁集团独立研发线 `Robbyant`（蚂蚁灵波科技）分立建档（[官网与多团队核查](../../sources/sites/alibaba-robotics.md)）。

Sunday Robotics（2024 年成立，见 `/company` 载 Tony Zhao 2024 年退学创业与 `github.com/sunday-robotics` 2024-04-28 创建日）归入 ① ●（[ACT-1](../entities/sunday-robotics-act1.md) 零遥操作预训练 → [ACT-2](../entities/sunday-robotics-act2.md) 泛化可靠性与 [Solve 标准](../concepts/robotics-solve-standard.md)）并在 ② 记 ○（自研 27-DoF **轮式**移动家用整机 Memo 与 1:1 Skill Capture Glove，并非双足人形；与 [Memo 家庭 Beta](../entities/sunday-memo-home-beta.md) 20 户试点共同区分「99.1% 规则叠衣成功率」和「99.8% 任务时长非遥操作占比」，全部数字均为公司自报且全栈闭源，见[官网归档](../../sources/sites/sunday-robotics.md)）。

## 三种视角各自追问什么

| 阅读视角 | 核心追问 | 读完应能回答 |
| --- | --- | --- |
| ① 世界与动作基础模型 / VLA | 预测的是未来观测、未来动作还是二者？推理时真的运行世界预测吗？数据、权重和训练代码开放到哪一层？ | 训练目标是什么、动作以何种形式输出 |
| ② 整机与大小脑接口 | 视觉语言模块输出关节目标、运动 latent 还是高层指令？高频低层由谁执行？不同模块延迟如何闭环？ | 系统分几层、每层频率和接口 |
| ③ 强全身技能 / Real2Sim2Real | 人视频/动作先验如何变成可执行参考？仿真如何覆盖接触、跌倒、损伤？真机部署观察和动作频率是什么？ | 从动作先验到真机的完整链路 |

## 四组容易误读的对照

| 对照 | 左边公开的重点 | 右边公开的重点 | 常见误读 → 正确做法 |
| --- | --- | --- | --- |
| π 系 vs 1X 世界模型 | VLA 动作生成、动作块执行、记忆等多个独立研究问题 | 动作条件下未来视频/行为的建模 | “有世界模型” ⇒ “已公开 World Model→Policy 部署” ✗ → 查推理时是否运行世界预测 |
| Figure vs NVIDIA | Helix 在 Figure 机器人上的多系统全身闭环 | Cosmos、仿真、GR00T、端侧平台等多层资产 | 把两者当同类产品比较 ✗ → Figure 追系统接口，NVIDIA 追数据生成→训练→部署的模块边界 |
| Light Origins vs Galbot | 人类动作预训练、Real2Sim2Real、韧性控制 | 区分 AstraBrain-WAM 与 AstraBrain-WBC | “做 WBC” ⇒ “端到端 WAM” ✗ → 观察世界侧与执行侧如何连接 |
| 有 GitHub vs 真开放 | openpi、Light-O1 推理代码/预览权重、Isaac-GR00T 提供复现入口 | Figure / Skild 公开博客主要是方法与实验叙述 | “公司有 GitHub 账号” ⇒ “模型开源” ✗ → 以各项目资源页为准 |

## 开放程度速览

按[来源索引](../../sources/sites/robot-foundation-model-company-research-2026.md)“开放程度及核查入口”一列整理；✅ 有公开入口，🟡 部分公开，❌ 技术发布页未见，❓ 需逐项目核查。

| 公司 | 代码 | 权重 | 数据 | 备注 |
| --- | :---: | :---: | :---: | --- |
| Physical Intelligence | ✅ | ✅ | ❓ | [openpi](https://github.com/Physical-Intelligence/openpi)；不代表后续所有版本开放 |
| Light Origins | 🟡 | 🟡 | ❌ | [Light-O1](https://github.com/lightorigins/Light-O1) 推理代码与预览权重；完整预训练资产未公开 |
| NVIDIA | ✅ | ✅ | 🟡 | Isaac-GR00T N1.7 与多种 Cosmos 权重公开；数据/许可按模块核查，见 [GR00T 平台](../entities/isaac-gr00t.md) |
| AgiBot | ✅ | ✅ | ✅ | [Colosseo / GO-1](../entities/paper-sa-2503-06669-agibot-world-colosseo-a-large-scale-manipulation.md)、[Envisioner V1](../entities/paper-sa-2508-05635-genie-envisioner-a-unified-world-foundation-plat.md) 已有资产；不代表 GO-2、BFM-2、GE-Act 2 均完整开放 |
| 1X | 🟡 | ❓ | 🟡 | 早期 World Model 部分资产；[Redwood 策略](../entities/1x-redwood-policy.md)官方页未列代码/权重，不能混用同名模型状态 |
| Galaxea | ✅ | ✅ | 🟡 | [G0.5](../entities/paper-galaxea-g05.md)、[FastWAM](../entities/paper-fast-wam.md) 有代码/权重；全量预训练池与许可仍按项目核查 |
| 星动纪元 | 🟡 | 🟡 | 🟡 | [VPP](../entities/paper-shenlan-wm-02-vpp.md) 代码/部分权重与 latent 数据；Humanoid-Gym 训练公开；M7 π₀.₅ 示例和 SDK 依赖配套服务；ERA-42 完整产品资产未列入口 |
| LimX | 🟡 | ❓ | ❓ | FluxVLA 文档有可操作入口；COSA 以各发布页为准 |
| Unitree | ✅ | 🟡 | 🟡 | SDK、遥操作/仿真/LeRobot、部分 UnifoLM 资产公开；模型训练与全部数据不等于完整开放 |
| Figure | ❌ | ❌ | ❌ | [Helix / Helix 02 核查](../../sources/sites/figure-helix-models.md)：技术发布页未列模型代码、权重与数据 |
| Skild AI | ❓ | ❓ | ❓ | 以公开说明为主 |
| Google DeepMind | 🟡 | ❌ | ❓ | [Gemini Robotics](../entities/gemini-robotics.md)：编排样例开源，ER 提供 API；VLA 权重与训练代码未开放，API 不等于开源 |
| Galbot | 🟡 | 🟡 | 🟡 | [GraspVLA](../entities/cn-os-graspvla.md) 有代码/权重/合成数据；WBC 0.5 有推理/部署与 checkpoint，训练/数据待发布；WAM 完整资产未确认 |
| Delta Intelligence | ❌ | ❌ | ❌ | [Δ₀ 博客](https://deltai.com/en/blog/delta-0) 未列 GitHub / HF / 论文链接（[核查](../../sources/sites/deltai-com.md)） |
| Robbyant | ✅ | 🟡 | 🟡 | [github.com/robbyant](https://github.com/robbyant) 9 个模型仓；VA 2.0 仅技术报告、权重未确认；公开 LingBot-Depth 300 万 RGB-D 与 GM-100，VLA 预训练池未公开（[核查](../../sources/sites/robbyant_github.md)） |
| Reward AI | ❌ | ❌ | ❌ | [OM-1 博客](https://www.rewardai.com/blog/OM-1/) 未列 GitHub / HF / 数据下载；前序 DexCap 代码与数据开源，但非同一发布物（[核查](../../sources/sites/rewardai.md)） |
| Symbiosis Robotics | ❌ | ❌ | ❌ | [DPC 项目页](https://symbiosis-robotics.com/research/dpc/en/) 未列 GitHub / HF / 数据集 / arXiv，仅联系邮箱（[核查](../../sources/sites/symbiosis-robotics-dpc.md)） |
| RAI Institute | 🟡 | ❓ | 🟡 | [Sumo](../methods/sumo.md) / [Exploy](../entities/exploy.md) 有代码；AthenaZero 部分分析与实验数据公开；其他研究栈按[各项目核查](../../sources/sites/rai-institute.md)读取 |
| XPENG Robotics | 🟡 | 🟡 | ❓ | [UniT](../entities/paper-unit-unified-physical-language.md) 代码与 VLA-UniT 权重开源；XPACE、AnyWorld、R2S-EGO 核查时未开源，IronMind 开放状态未核验 |
| Xiaomi Robotics | ✅ | ✅ | 🟡 | [Xiaomi-Robotics-0](../entities/xiaomi-robotics-0.md) 权重、推理与后训练管线（2026-04-27）公开；XR-1 / U0 有官方仓；TacRefineNet、ViTacPhys、UCAG-P 代码待发布 |
| X Square Robot | ✅ | ✅ | 🟡 | [WALL-X](https://github.com/X-Square-Robot/wall-x) 有 WALL-OSS / 0.5 代码与权重，X-Tokenizer 推理库与权重、HOST 代码与权重公开；WALL-WM 仅代码；WALL-SS、TwinDEX 未开源；数据仅 XRZero-G0-3K 子集 |
| Generalist AI | ❌ | ❌ | ❌ | [GEN-0](../entities/generalist-gen0.md) / [GEN-1](../entities/generalist-gen1.md) 博文未列代码、权重与数据；无技术报告，仅合作方早期访问 |
| Rhoda AI | ❌ | ❌ | ❌ | [DVA](../entities/rhoda-direct-video-action.md) / [scaling](../entities/rhoda-scaling-web-video-pretraining.md) / [触觉](../entities/rhoda-dva-tactile-sensing.md) 三篇官网博文及研究页、新闻稿均未列 GitHub / HF / arXiv 与数据（[核查](../../sources/sites/rhoda-ai.md)）；参数量、训练数据规模也未公开 |
| Simate | ❌ | ❌ | ❌ | [Simate-beta](../entities/simate-beta.md) 无技术报告、代码与权重；Sinfra / AutoResearch 为申请制内测，公司称将分阶段开源 |
| Aether AI | 🟡 | 🟡 | ❌ | [CausalWM](../entities/paper-causalwm.md) 推理代码与门控权重、[CD-LAM](../entities/paper-cd-lam.md) 代码与 2B 权重、[RSIAgent](../entities/aether-rsiagent.md) 代码公开；训练代码、数据与 [CRIS-0](../entities/aether-cris-0.md) 未公开 |
| Motphys | ❌ | ❌ | ❓ | 官网只给 [GitHub 组织](https://github.com/Motphys)链接，未说明开源项目与许可证；MotrixLab 仓库已归档，MotrixSim 核心引擎开放状态未确认；GS-Playground / UniLab 为多机构联合论文（[核查](../../sources/sites/motphys.md)） |
| 诺亦腾机器人 | 🟡 | 🟡 | 🟡 | PNDbotics 仓提供部分 Adam-U 动捕与重定向实现；HiPHI Viewer 源码公开，数据门控；AdaPT、OmniContact 提供部分联合研究实现与策略权重。访问与许可按项目核对。[官方资料归档](../../sources/sites/noitom-robotics.md) |
| 光轮智能 | 🟡 | ❌ | 🟡 | [LW-BenchHub](../entities/cn-os-lw-benchhub.md)、LeIsaac、AutoDataGen、EgoSuite DevKit 开源（Apache-2.0）；部分 SimReady / YCB 资产 CC BY-NC；[EgoSuite-Open100K](../entities/egosuite-open100k.md) 部分数据门控开放；完整资产库、RoboFinals 平台为商业产品 |
| 西湖机器人 | ❌ | ❌ | ❌ | [GAE](../entities/paper-gae-general-action-expert.md) 为付费闭源软件（V1.2.0，加密狗授权，仅宇树本体包），论文无代码；GitHub 仅有客户端 API 文档仓 |
| 源策未来 | 🟡 | ❌ | ❌ | 公司 GitHub / HF 组织尚无公开仓库；[RoboNaldo](../entities/paper-robonaldo-humanoid-soccer-shooting.md) 代码在 OpenDriveLab 组织下开源，EgoHumanoid-V2 代码待发布 |
| 伽马智能 | ✅ | 🟡 | 🟡 | [Gamma-Robot](https://github.com/Gamma-Robot) 5 个公开仓库；NEXUS 附 G1 ONNX 策略、KODA 附部分 checkpoint，KODA 动作标签与训练待发布；LocoManiLab 的 HF 数据集公开（234 任务数据与部分权重），GR-BC 数据集与策略权重未发布；GBot-W 无公开 SDK（[核查](../../sources/sites/gamma-robotics.md)） |
| Li Auto | 🟡 | 🟡 | ❓ | [MachEmbodied](https://github.com/MachEmbodied) 有 ME-U0、ME-Dex 推理、ME-Brain 部分仓；ME-VLM 代码与权重待发布（[四篇地图](../overview/li-auto-machembodied-4-papers-technology-map.md)） |
| 智在无界 BeingBeyond | ✅ | 🟡 | 🟡 | [GitHub](https://github.com/BeingBeyond) 27 个公开仓库；HF 有 Being-H0（1B / 8B / 14B）、Being-H05-2B、TTP 权重与部分数据集；Being-M0.7、Being-H0.8 项目页未列代码与权重（[核查](../../sources/sites/research-beingbeyond-com.md)） |
| RoboParty | ✅ | 🟡 | 🟡 | 整机与 hhtools / MimicLite / UFO 有源码；部分策略与数据有下载入口；INTACT 上游已有资产、组织 fork 仍为预览；数据生成、VLA / Agent 不视为全部开放（[补核](../../sources/repos/party_os.md)） |
| Spirit AI | ✅ | ✅ | ❌ | [Spirit-v1.5](../entities/cn-os-spirit-v1-5.md) 源码 MIT、HF 权重 Apache-2.0（`HF Datasets = 0`）；[Legato](../entities/paper-legato.md) 仅 Kinetix MIT 仿真开源；[OpenHLM](../entities/paper-loco-manip-161-154-openhlm.md) 联署学术页另含 Apache-2.0 数据与检查点；uDAS（>20 万 h）、Diverse Collection 语料及 Spirit v1.6 / Omni 模型闭源，`MozRobot SDK` 硬件适配包面向客户凭秘钥发放（[核查](../../sources/sites/spirit-ai.md)） |
| Agility Robotics | ❌ | ❌ | ❌ | 现役 Digit 控制、[`Motor Cortex` WBC](../entities/agility-wbc-foundation-model.md) 与 Agility Arc 均闭源；[`github.com/agilityrobotics`](https://github.com/agilityrobotics) 9 个公开仓中仅 `cassie-doc`（61★，已标注 End of Life 文档仓）与机器人相关，其余均为 CI/DevOps fork；`HF Models = 0`（[核查](../../sources/sites/agility-robotics.md)） |
| Sunday Robotics | ❌ | ❌ | ❌ | ACT-1/ACT-2 模型、Skill Capture Glove / Skill Transform、手套数据与 Memo 硬件全栈闭源；`github.com/sunday-robotics` 仅 5 个 0★ Apache-2.0 基础设施 fork（`uvloop` 等）；`HF = 0`（[核查](../../sources/sites/sunday-robotics.md)） |
| 阿里巴巴（Alibaba） | 🟡 | 🟡 | 🟡 | 多团队分别开放：`Wan`、`RynnVLA-002`、`RynnUnify`、`RynnWorld-Latent`、`DreamX-World 1.0`、`ABot-PhysWorld`、`Qwen-Robot*` 与 `MNN` 提供公开代码/权重，`ABot-AgentOS` 等未开源，部分仓缺少根目录 `LICENSE` 或含 `# placeholder` 占位权重（[核查](../../sources/sites/alibaba-robotics.md)） |
| 京东探索研究院（JoyAI） | ❌ | ❌ | ❓ | EgoLive 的商城入口需登录，下载范围和许可待核实。JoyAI-Sim 提供云端评测示例，未见工具链完整源码或 JoyAI-RA 权重。两项导航研究的发布情况见[逐项核对](../../sources/sites/joyai-embodied-ai.md)。 |

> ✅/🟡 只表示“存在公开入口”，不代表完整训练配方可复现；本表于 2026-10-05 补核薄弱项目，其余沿用各页注明日期的归档；公司有任一公开资产不表示所有版本均开放。

## 时间线与详情的读法

公司路线的日期对应技术发布月份；工程教程、阶段发布地图或代码历史起点明确按该事件标注，**不冒充模型首次发布日**。宇树的四个工程仓按含实现的代码提交标注，产品/模型资产发布则分别核对，见 [Unitree 时间线](../entities/unitree.md)。空日期表示公司/工具聚合入口或尚未确认首发日期，由路线数据 `date_note` 与描述说明；不以 wiki 入库日填补。

共享详情页必须区分版本：Gemini Robotics 页有 1.0→1.5→2 沿革，Galaxea G0.5 页保存 G0 / G0Plus 历史 revision，Robbyant 家族页区分 VA 1.0 与 VA 2.0。Galbot WAM 的独立详情与 WBC 0.5 的 Humanoid-GPT 身份各有落点，避免公司节点回链此对照页。

路线覆盖的是已归档的代表性研究与工程入口，不能据此宣称公司全部资料或最新资产齐全；未公开/未确认项见各详情的局限与日期化核查。

## 建议阅读顺序

```mermaid
flowchart LR
  Q{"你想研究什么？"}
  Q -->|"VLA / Flow / chunk"| A1["PI 逐篇索引"] --> A2["VLA 演进"] --> A3["VLA 纵深路线"]
  Q -->|"世界预测如何帮助执行"| B1["1X World Model"] --> B2["WAM 概念"] --> B3["WAM 纵深路线"] --> B4["对比 Galbot / Galaxea"]
  Q -->|"人形全身落地"| C1["Light-O1"] --> C2["具身三层控制架构"] --> C3["全身运控技术地图"] --> C4["对照 Figure Helix / GR00T"]
  Q -->|"动手复现"| D1["核对代码 / 权重 / 数据 / 真机接口"] --> D2["VLA 开源复现谱系"]
```

对应链接：

- **VLA / Flow / chunk：** [PI 逐篇索引](../../sources/sites/pi-website-technical-articles.md) → [VLA 演进](../overview/vla-evolution-lineage.md) → [VLA 纵深](../../roadmap/depth-vla.md)。
- **世界预测如何帮助执行：** [1X World Model 归档](../../sources/sites/1x-world-model-redwood.md) → [WAM 概念](../concepts/world-action-models.md) → [WAM 纵深](../../roadmap/depth-wam.md)；再比 Galbot / Galaxea 的最新发布。
- **人形全身落地：** [Light-O1](../entities/light-o1.md) → [具身三层控制架构](../concepts/embodied-three-layer-control-architecture.md) → [全身运控技术地图](../overview/humanoid-motion-cerebellum-technology-map.md)；对照 Figure Helix 和 GR00T。
- **动手复现：** 先用上方“开放程度速览”筛选，再按 [VLA 开源复现谱系](../overview/vla-open-source-repro-landscape-2025.md) 选与硬件匹配的项目。

## 核心机制：两篇原文给出的路线参照

下面两篇一手论文已通读（见 frontmatter `original:`），用来校准上文矩阵里「VLA」与「大小脑接口」两列的具体含义；其余公司的结论以各自官网归档为准。

- **GR00T N1（NVIDIA，[通读归档](../../sources/papers/gr00t_n1_reading_arxiv_2503_14734_company_paths.md)）**：System 2（Eagle-2 VLM，10Hz）+ System 1（DiT flow-matching 动作头，动作块长 16）联合训练；用「数据金字塔」把网络与人视频、仿真与神经生成视频、真机遥操作放进同一训练，无动作数据靠潜动作与逆动力学伪标签接入。2B 检查点、数据与仿真基准公开；真机验证限于 Fourier GR-1 的短时程桌面双臂任务，论文自述长时程 loco-manipulation 待做。
- **π0.5（Physical Intelligence，[通读归档](../../sources/papers/pi05_reading_arxiv_2504_16054.md)）**：在 π0 上以异构数据协同训练，同一模型先预测子任务再输出动作块，在未见过的真实家庭里完成 10–15 分钟的清洁整理。
- **对照读法（推断）**：两者都是「VLM 骨干 + 流匹配动作头」的 VLA，但数据策略不同：GR00T 强调跨本体与合成数据金字塔，π0.5 强调移动操作与多源协同训练下的开放环境泛化。这与上文「一家公司可同时出现在多列」一致，也说明「有模型名」不等于「可复现」——GR00T N1 论文明确列出开放资产，而后续版本需另行核查。

## 工程实践

- **复现前先查四项**：代码、权重、训练数据、真机接口是否公开；用「开放程度速览」表逐项勾选，不以公司有 GitHub 账号推断开源。
- **按动作接口选对照对象**：先问输出是关节目标、末端位姿、潜动作还是高层指令，以及各层频率（如 GR00T N1 论文中的 10Hz 语言层与高频动作头），再比较不同公司。
- **数据与评测不可混比**：GR00T N1 的成功率来自自建 GR-1 基准与 10 次试验的小样本，π0.5 来自家庭泛化评测；任务、本体、试验数不同，只能作路线参照（呼应「不能排名」）。
- **引用日期与归属**：公司成立时间、发布日期以官网或可核查媒体为准，见[公司日期审计](../../sources/sites/company-roadmap-date-audit-2026-10-08.md)。

## 局限与风险

- 此页比较的是**官方公开材料及已收录资料**，并非统一基准实验。
- 不同团队的任务、本体、频率和测评环境不同，不能从宣传演示直接排出性能名次。
- 矩阵和开放程度表是阅读辅助，1X 的世界模型、Figure 的 Helix 与各 WAM 的源码开放范围应按单篇项目页复核。

## 关联页面

- [WAM 概念与分类](../concepts/world-action-models.md)
- [VLA 方法总览](../methods/vla.md)
- [VLA 演进](../overview/vla-evolution-lineage.md)
- [具身三层控制架构](../concepts/embodied-three-layer-control-architecture.md)
- [人形运控小脑技术地图](../overview/humanoid-motion-cerebellum-technology-map.md)
- [具身大模型分类学选型闭环](../queries/embodied-fm-taxonomy-loop.md) — 按模型族选路线的知识链入口
- [千寻智能（Spirit.AI）](../entities/spirit-ai.md) — 跨平台可穿戴数采 uDAS、Spirit-v1.5 / 闭源 Spirit v1.6 与轮式人形路线
- [诺亦腾机器人（Noitom Robotics）](../entities/noitom-robotics.md) — 联合采集平台与人体数据如何衔接整机接口、动作重定向和全身技能训练
- [敏捷机器人（Agility Robotics）](../entities/agility-robotics.md) 与 [Agility WBC Foundation Model](../entities/agility-wbc-foundation-model.md) — 机械动力学第一性、Isaac Lab 闭链 Sim2Real、`<1M` LSTM Motor Cortex、IGX Thor + Halos 协作安全与 CAP/RaaS 商用闭环
- [周日机器人（Sunday Robotics）](../entities/sunday-robotics.md) — 1:1 Skill Capture Glove 零遥操作数据飞轮、ACT-1/ACT-2、Solve 评测标准与 20 户真实家庭 Beta 部署
- [阿里巴巴（Alibaba）](../entities/alibaba.md) — 达摩院 Rynn 系列、高德 ABot/DreamX 系列、通义 Wan/Qwen-Robot 与 MNN 端侧栈的多团队世界/动作基础模型全谱
- [京东探索研究院（JoyAI）](../entities/joyai.md) — 比较人类动作标注、机器人轨迹筛选和真机评测各能回答什么问题。

## 参考来源

- [京东探索研究院具身智能团队、论文版本与资源核查](../../sources/sites/joyai-embodied-ai.md)

- [Sunday Robotics 官网、技术规格与开源核查（2026-12-08）](../../sources/sites/sunday-robotics.md)
- [阿里巴巴具身智能研究多团队入口与开源核查（2026-12-11）](../../sources/sites/alibaba-robotics.md)

- [诺亦腾机器人官网、技术文章和日期归档](../../sources/sites/noitom-robotics.md)

- [Agility Robotics 官网、Research + Analysis、技术文章与开源核查（2026-11-20）](../../sources/sites/agility-robotics.md)

- [千寻智能官网、文档、新闻时间线与开源核查（2026-11-19）](../../sources/sites/spirit-ai.md)
- [Spirit-v1.5 官方博客归档（2026-01-11）](../../sources/blogs/spirit_ai_spirit_v1_5_blog_2026-01-11.md)

- [Amazon FAR：团队性质、官方入口与技术路线核查](../../sources/sites/amazon-far.md)

- [Rhoda AI 官网研究页、新闻稿与团队页核查（2026-10-16）](../../sources/sites/rhoda-ai.md)

- [公司路线 22 个未注明日期节点核查](../../sources/sites/company-roadmap-date-audit-2026-10-08.md) — 18 个补齐事件月份，4 个聚合入口保留空值；发布日期、版本、提交和演示口径分别说明。

- [星动纪元：成立与产品日期、开放范围](../../sources/sites/robotera.md)
- [RAI Institute 机构、日期与开放范围核查](../../sources/sites/rai-institute.md)

- [Galbot AstraBrain 官方补核](../../sources/sites/galbot-astrabrain.md)
- [Figure 两代 Helix 官方补核](../../sources/sites/figure-helix-models.md)
- [1X Redwood 策略补核](../../sources/sites/1x-redwood-policy.md)
- [Gemini Robotics 1.5 发布](../../sources/sites/gemini-robotics-15.md)

- [公司官方技术入口与开放程度索引](../../sources/sites/robot-foundation-model-company-research-2026.md)
- [RoboParty Party OS 技术入口补核](../../sources/repos/party_os.md)
- [智在无界 Research 站核查](../../sources/sites/research-beingbeyond-com.md)
- [小鹏机器人 UniT 项目归档](../../sources/sites/xpeng-robotics-unit.md)
- [理想 MachEmbodied 四篇盘点](../../sources/blogs/wechat_li_auto_me_brain_vlm_u0_dex_2026-09-25.md)
- [PI 官方技术文章逐篇索引](../../sources/sites/pi-website-technical-articles.md)
- [1X World Model / Redwood 项目归档](../../sources/sites/1x-world-model-redwood.md)
- [Light-O1 项目页及开源核查](../../sources/sites/light-o1.md)
- [Skild AI 官方站归档](../../sources/sites/skild-ai.md)
- [Skild AI 日期与归属复核](../../sources/sites/skild-ai-timeline-audit-2026-10-07.md)
- [Delta Intelligence 官网归档与开源核查](../../sources/sites/deltai-com.md)
- [Robbyant GitHub / HF 组织开源核查](../../sources/sites/robbyant_github.md)
- [Reward AI 官网归档与开源核查](../../sources/sites/rewardai.md)
- [Symbiosis Robotics DPC 项目页归档与开源核查](../../sources/sites/symbiosis-robotics-dpc.md)
- [伽马智能官网、GitHub 组织与成立报道核查](../../sources/sites/gamma-robotics.md)
- [The Physical Intelligence Layer](../entities/pi-physical-intelligence-layer.md) — 伙伴现场部署，不是新模型发布

## 推荐继续阅读

- [Figure Helix 02 官方技术文章](https://www.figure.ai/news/helix-02)
- [Light Origins 官方技术博客](https://www.lightorigins.com/en/blog/)
- [Delta Intelligence 官方博客](https://deltai.com/en/blog)
- [Reward AI 官方博客](https://www.rewardai.com/blog/)
- [Symbiosis Robotics DPC 项目页](https://symbiosis-robotics.com/research/dpc/en/)
- [NVIDIA Robotics Blog](https://developer.nvidia.com/blog/tag/robotics/)

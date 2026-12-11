---
type: entity
project_id: alibaba-robotics
title: 阿里巴巴（Alibaba）
status: complete
updated: 2026-12-11
project: https://damo.alibaba.com/
institutions:
- alibaba
tags:
- company
- alibaba
- damo-academy
- amap
- tongyi
- qwen
- wam
- vla
- world-model
- navigation
- edge-inference
original: ../../sources/sites/alibaba-robotics.md
sources:
- ../../sources/sites/alibaba-robotics.md
- ../../sources/sites/robot-foundation-model-company-research-2026.md
- ../../sources/repos/mnn-official.md
- ../../sources/blogs/qwen_robot_suite.md
- ../../sources/sites/roboflywheel-com.md
- ../../sources/papers/wan_video_arxiv_2503_20314.md
related:
- ../comparisons/robot-foundation-model-company-paths-2026.md
- ../concepts/world-action-models.md
- ../methods/vla.md
- ../methods/generative-world-models.md
- ../tasks/loco-manipulation.md
- ../tasks/vision-language-navigation.md
- ./robbyant.md
- ./nvidia-cosmos.md
- ./nvidia-sonic.md
- ./painode-285-googledeepmind.md
- ./xiaomi-robotics-1.md
- ./agility-robotics.md
- ./sunday-robotics.md
- ./mnn.md
- ./paper-wan-video.md
- ./paper-shenlan-wm-07-worldvla.md
- ./paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md
- ./paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md
- ./qwen-vla.md
- ./worldolympiad.md
- ./paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md
- ./qwen-robot-world.md
- ./qwen-robot-manip.md
- ./qwen-robot-nav.md
- ./qwen-robot-suite.md
- ./paper-worldroambench.md
- ./paper-abot-m05-mobile-manipulation-wam.md
- ./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md
- ./paper-rynnworld-4d-rgb-depth-flow.md
- ./paper-pai-2607-10350-abotagentos.md
- ./paper-abot-n1.md
- ./paper-rynnbrain-1-1.md
- ./paper-abot-world-0.md
- ./paper-dreamx-phi.md
- ./paper-abot-recon.md
- ./paper-egoalign.md
- ./paper-lambda0-egocentric-human-pretraining.md
- ./paper-rynnunify.md
- ./paper-rynnvla-latent.md
- ./paper-rynnworld-latent.md
- ./paper-plan4d.md
- ./paper-abot-world-05.md
- ./roboflywheel.md
summary: '阿里巴巴（Alibaba，1999 年成立于杭州）汇集达摩院 Rynn 系列（WorldVLA / RynnVLA-002 / RynnBrain 1.1 / RynnWorld-Teleop / RynnWorld-4D / RynnUnify / RynnVLA-Latent / RynnWorld-Latent / Plan4D / RoboFlywheel）、高德地图 ABot 与 DreamX 系列（ABot-PhysWorld / ABot-M0.5 / ABot-AgentOS / ABot-N1 / ABot-World-0/0.5 / ABot-Recon / DreamX-World 1.0 / DreamX-Phi 1.0）、通义 Wan 视频底座与 Qwen-Robot 家族（Qwen-VLA / Qwen-RobotSuite）、ATH 人机迁移（EgoAlign / λ0）以及开源推理引擎 MNN。本页仅归档阿里体系并与蚂蚁灵波（Robbyant）独立区分。'
---

# 阿里巴巴（Alibaba）

**阿里巴巴（Alibaba Group）** 成立于 1999 年，在具身智能与世界–动作模型（WAM / VLA / Embodied World Model）方向形成了由**达摩院（DAMO Academy RynnBot）**、**高德地图（AMAP CV Lab & AMAP-ML / GD-ML）**、**通义与万相团队（Tongyi / QwenLM / Wan-Video）**、**Alibaba Token Hub（ATH）** 以及端侧基础架构 **`alibaba/MNN`** 协同推进的多引擎研究版图。本页与蚂蚁集团旗下的 [Robbyant（蚂蚁灵波）](./robbyant.md) 保持严格主体隔离。

## 一句话定义

**视频扩散基础底座（Wan）+ 多分支世界–动作模型（DAMO Rynn / AMAP ABot & DreamX / Qwen-Robot）+ 人机跨本体迁移 + MNN 端侧运行**的平台级多事业部研发矩阵：既掌控底层开源视频与多模态模型先验，又在具身大脑、数字遥操作、可玩物理世界模拟、具身导航与系统层持续高频交付论文与开源工具链。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DAMO | Discovery, Adventure, Momentum and Outlook (Alibaba DAMO Academy) | 达摩院，主导 Rynn 系列大模型、世界模型与真机数据引擎 |
| AMAP | AutoNavi / AMAP (Alibaba) | 高德地图旗下 CV Lab 与 AMAP-ML，主导 ABot 与 DreamX 系列 |
| WAM | World–Action Model | 将前向世界动态预测与可执行动作策略耦合的模型家族 |
| VLA | Vision–Language–Action | 从多模态视觉与语言直接预测动作块的策略范式 |
| MoT | Mixture-of-Transformers | RynnUnify 等采用的“自回归推理塔+流匹配/扩散生成塔”共享注意力骨干 |
| MNN | Mobile Neural Network | 阿里巴巴于 2019 年开源的端侧与嵌入式轻量化深度学习推理引擎 |

## 为什么重要

1. **同时供应上游视频先验与中下游机器人控制：** 上游 [Wan2.1 / Wan2.2](./paper-wan-video.md) 成为行业与阿里自研体系（[ABot-PhysWorld](./paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md)、[DreamX-World 1.0](./paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md)、[RynnWorld-Teleop](./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md)）广泛复用的统一视频先验；多模态基座 Qwen-VL 则支撑大量具身认知与空间接地工作。
2. **达摩院 Rynn 与高德 ABot/DreamX 形成高频“模型+数据引擎+系统+评测”并发纵深：** 仅 2025–2026 年间便覆盖自回归联合 AWM（WorldVLA → RynnVLA-002）、40 FPS 数字遥操作（RynnWorld-Teleop）、4D 几何世界预测（RynnWorld-4D / Plan4D）、3D 连续潜动作对齐（RynnVLA-Latent / RynnWorld-Latent）、16B MoT 统一大脑（RynnUnify）、物理对齐世界基座（ABot-PhysWorld / ABot-World-0/0.5 / ABot-M0.5 / ABot-N1）及智能体系统层（ABot-AgentOS）。
3. **跨载体覆盖桌面机械臂、双臂灵巧手、轮式移动平台、人形全身与真实城市导航：** 并打通真实硬件数据飞轮（[RoboFlywheel](./roboflywheel.md)）与第一人称人类示范适配（[EgoAlign](./paper-egoalign.md)、[λ0](./paper-lambda0-egocentric-human-pretraining.md)）。

## 核心原理与技术主线

```mermaid
flowchart TB
  Base["基础基座层: Wan2.1/Wan2.2 视频生成 · Qwen 多模态 · MNN 端侧推理 (2019)"]
  Base --> DAMO["达摩院 Rynn 线: WorldVLA → RynnVLA-002 · RynnBrain 1.1 · WorldOlympiad · RynnWorld-Teleop/4D/Latent · RynnUnify · RynnVLA-Latent · Plan4D · RoboFlywheel"]
  Base --> AMAP_ABot["高德 AMAP CV Lab (ABot 线): ABot-PhysWorld · ABot-M0.5 · ABot-World-0/0.5 · ABot-N1 · ABot-Recon · ABot-AgentOS"]
  Base --> AMAP_DX["高德 AMAP-ML / 研究线 (DreamX 线): DreamX-World 1.0 · WorldRoamBench · DreamX-Phi 1.0"]
  Base --> QwenR["通义 Qwen-Robot 线: Qwen-VLA · Qwen-RobotSuite (World / Manip / Nav)"]
  ATH["集团 ATH 人机迁移线: EgoAlign (SONIC 因果重建) · λ0 (HumanVerse-500)"] --> DAMO & QwenR
```

### 1. 达摩院 Rynn 具身与世界模型谱系（`alibaba-damo-academy`）

- **联合自回归与动作头过渡：** [WorldVLA](./paper-shenlan-wm-07-worldvla.md)（2025-06）验证单 Chameleon 骨干联合动作与图像预测；[RynnVLA-002](./paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md)（2025-11）加入离散块注意力掩码与并行连续 Action Transformer（LIBERO 97.4%，无机器人预训练）。
- **数字遥操作与 3D/4D 世界引擎：** [RynnWorld-Teleop](./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md)（2026-07）以 21 关键点骨架驱动与 4 步 DMD 蒸馏实现 40.0 FPS 虚拟采数；[RynnWorld-4D](./paper-rynnworld-4d-rgb-depth-flow.md)（2026-07）与 [Plan4D](./paper-plan4d.md)（2026-11）把 RGB、深度与流/时空规划引入 4D 预测；[RynnWorld-Latent](./paper-rynnworld-latent.md)（2026-10）与 [RynnVLA-Latent](./paper-rynnvla-latent.md)（2026-10）以冻结 608D RynnLAM 潜动作统一人类/真机/仿真预训练并支撑 `RynnWorld-Latent-80M` 数据引擎。
- **具身大脑、统一多模态体与评测：** [RynnBrain 1.1](./paper-rynnbrain-1-1.md)（2026-07，延续 `2602.14979` RynnBrain 1.0）、[RynnUnify](./paper-rynnunify.md)（2026-10，16B MoT + BCPO 选择性路由 + WAM 动作扩展）与 [WorldOlympiad](./worldolympiad.md)（2026-06，物理真实性、几何一致性与长程交互保真度三赛道诊断基准）；并配套真机数据收集工作流 [RoboFlywheel](./roboflywheel.md)。

### 2. 高德 ABot 与 DreamX 系列（`amap-cvlab` & `AMAP-ML / GD-ML`）

- **物理世界与移动操作 WAM：** [ABot-PhysWorld](./paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md)（2026-03）以 14B SFT + 物理清单 DPO + VACE A2V 及零样本基准 EZSbench 校准物理一致性；[ABot-M0.5](./paper-abot-m05-mobile-manipulation-wam.md)（2026-07）以潜动作和 Dream Forcing 打通移动操作；[ABot-World-0](./paper-abot-world-0.md)、[ABot-Recon](./paper-abot-recon.md) 与 [ABot-World-0.5](./paper-abot-world-05.md)（2026-12，5B Iris 视频分支与 30B Halo 音视频分支）推进交互视频世界模型与重建融合。
- **导航与智能体系统外壳：** [ABot-N1](./paper-abot-n1.md)（2026-07）服务具身导航策略执行，[ABot-AgentOS](./paper-pai-2607-10350-abotagentos.md)（2026-07）在策略层之上引入模块化 Agent Harness、可溯源多模态图记忆与无泄露跨分割自进化机制。
- **通用交互世界模拟：** [DreamX-World 1.0](./paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md)（2026-06，E-PRoPE + 几何重访记忆 + DiffusionNFT + 最高 16 FPS 流式推理）、[WorldRoamBench](./paper-worldroambench.md)（2026-06）与 [DreamX-Phi 1.0](./paper-dreamx-phi.md)（2026-08）。

### 3. 通义 Qwen-Robot、ATH 人机迁移与 MNN 推理基座

- **通义序列与底层引擎：** [Qwen-VLA](./qwen-vla.md)（2026-05）与 [Qwen-RobotSuite](./qwen-robot-suite.md)（2026-06，拆分世界模型 [Qwen-RobotWorld](./qwen-robot-world.md)、操作 [Qwen-RobotManip](./qwen-robot-manip.md) 与导航 [Qwen-RobotNav](./qwen-robot-nav.md)）。
- **无机器人人类示范与全身落地：** [EgoAlign](./paper-egoalign.md)（2026-09）经尺度对齐、两轮控制器在环迭代与 50 Hz SONIC–MuJoCo 因果重建在 G1 上实现零样本 10 m 移动搬运与脚踩操作；[λ0（HumanVerse-500）](./paper-lambda0-egocentric-human-pretraining.md)（2026-09）扩展第一视角大规模人机预训练；[MNN](./mnn.md)（2019-05 起）则长期服务阿里体系边端模型压缩量化与 NPU 部署。

## 开源生态与开放边界

| 板块 | 代表工作与官方仓 | 许可与开放边界（2026-12-11 核查） |
|---|---|---|
| **基础视频与端侧引擎** | `alibaba/MNN` · `Wan-Video/Wan2.1 & 2.2` | **完全开源（Apache-2.0）**，代码与官方 HF/ModelScope 权重齐全 |
| **达摩院 Rynn 开源主力** | `RynnBrain` · `RynnWorld-Teleop` · `RynnUnify` · `RynnWorld-Latent` · `RynnVLA-002` | 代码主要 Apache-2.0（`RynnUnify/VisualPlan` 含 OpenMDW-1.1；`RynnWorld-Latent` 依赖 NVIDIA Gated Cosmos3-Edge 底座；`RynnVLA-002` 根缺 `LICENSE`；另团队亦在 GitHub 公开 `alibaba-damo-academy/RynnVLA-001` 与 `RynnEC` 等附属仓） |
| **高德 ABot & DreamX** | `amap-cvlab/ABot-PhysWorld` · `AMAP-ML/DreamX-World` · `acvlab` / `GD-ML` HF 模型 | **部分/分层开源**：DreamX 5B 推理代码与 MIT 权重开放（缺训练/RL 代码）；ABot-PhysWorld 开放训练/推理与 EZS-Bench（A2V 权重占位）；`ABot-AgentOS` 当前未开源（404） |
| **集团 ATH 人机迁移** | `LambdaHumanoid/EgoAlign` | **部分开源（Apache-2.0）**：完整开放人体→G1 对齐与因果回放导出，VLA 训练配方由使用者对接 OpenPI |

## 源码运行时序图

**不适用。** 本页为公司级研发全景与实体汇总页（涵盖达摩院、高德 CV Lab / AMAP-ML、通义 Qwen / Wan、ATH 与 MNN 等多个异构仓库）。各具体开源项目的入口代码调用与帧/块处理时序图，请直接跳转至对应独立实体页（例如 [RynnUnify](./paper-rynnunify.md)、[RynnWorld-Latent](./paper-rynnworld-latent.md)、[RynnWorld-Teleop](./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md)、[DreamX-World 1.0](./paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md)、[ABot-PhysWorld](./paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md)、[RynnVLA-002](./paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md)、[EgoAlign](./paper-egoalign.md) 与 [MNN](./mnn.md)）。

## 工程实践与选型建议

1. **想复用现成视频先验或通用交互世界模型：** 先取 [Wan2.1 / Wan2.2](./paper-wan-video.md) 作为训练起点，若偏场景相机与事件交互选 [DreamX-World 1.0](./paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md)（`AMAP-ML/DreamX-World`），若重手爪物理不穿模检验接 [ABot-PhysWorld](./paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md) 及其 EZSbench。
2. **想用“人类数据/数字遥操作”扩增真机策略成功率：** 无全身物理底座优先接 [EgoAlign](./paper-egoalign.md) + SONIC 导人类示范；面向高自由度灵巧手或跨形态数据合成对比使用 [RynnWorld-Teleop](./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md) 与 [RynnWorld-Latent](./paper-rynnworld-latent.md)。
3. **选研究方向与开源可用性排查：** 检索达摩院统一大脑与主动路由代码直接看 [RynnUnify](./paper-rynnunify.md) 与 [RynnBrain 1.1](./paper-rynnbrain-1-1.md)；涉及系统智能体层的 [ABot-AgentOS](./paper-pai-2607-10350-abotagentos.md) 当前仅有技术报告与概念设计，不适合依赖其现成中间件。

## 局限与风险

1. **内部多团队并进带来的接口与命名分散：** 达摩院（Rynn）、高德（ABot / DreamX）、通义（Qwen-Robot）各有骨干偏好（Chameleon / Cosmos3 / Wan2.1 / Wan2.2 / Qwen）与不同仓库规范，直接拼接跨线权重需核查动作维数、VAE 分辨率与许可证。
2. **许可证及门控组件混杂：** 个别开源仓（如 RynnVLA-002、ABot-PhysWorld）根目录缺标准 `LICENSE` 文件；RynnUnify 与 RynnWorld-Latent 分别涉及 NVIDIA OpenMDW-1.1、HF `license:other` 或 NVIDIA 门控 `Cosmos3-Edge` 底座，商业交付前须逐项法务核查。
3. **部分前瞻架构或最新权重尚未完全落地：** Qwen-Robot 系列、ABot-AgentOS 等偏重技术报告验证与闭环概念验证；实机评测多数分布在自建或少数双臂/单臂台架（SO100、Marvin-WUJI、Astribot-S1、Unitree G1）。

## 结论

阿里巴巴是当前在具身世界模型（World Models / WAM）、通用具身脑、数字遥操作数据引擎与可穿戴人机迁移四条纵深线上并发产量最高且开源透明度突出的科技公司矩阵，上接开源视频基础大模型（Wan），下通边端推理与真机数据飞轮。

- **做对比阅读时的清晰边界：** 阿里巴巴（含达摩院、高德、通义）与蚂蚁集团旗下 [Robbyant（蚂蚁灵波）](./robbyant.md) 在时间线、开源仓库和公司路线上分列两表对照。
- **科研入门推荐阅读顺序：** [Wan](./paper-wan-video.md)（基础先验）→ [RynnVLA-002](./paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md) → [ABot-PhysWorld](./paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md) / [DreamX-World 1.0](./paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md) → [RynnWorld-Teleop](./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md) / [RynnWorld-Latent](./paper-rynnworld-latent.md) → [RynnUnify](./paper-rynnunify.md) / [EgoAlign](./paper-egoalign.md)。
- **横向跨公司对标：** 通过 [机器人大模型公司技术路径对照（2026）](../comparisons/robot-foundation-model-company-paths-2026.md) 与 [NVIDIA Cosmos](./nvidia-cosmos.md)、[NVIDIA SONIC](./nvidia-sonic.md)、[Google DeepMind](./painode-285-googledeepmind.md)、[Xiaomi-Robotics-1](./xiaomi-robotics-1.md)、[Agility Robotics](./agility-robotics.md)、[Sunday Robotics](./sunday-robotics.md) 及 [Robbyant（蚂蚁灵波）](./robbyant.md) 对比闭环延迟、开源许可与世界监督机制。

## 关联页面

- **横向与方法枢纽：** [机器人大模型公司技术路径对照（2026）](../comparisons/robot-foundation-model-company-paths-2026.md) · [World Action Models（WAM）](../concepts/world-action-models.md) · [VLA](../methods/vla.md) · [Generative World Models](../methods/generative-world-models.md) · [Loco-Manipulation](../tasks/loco-manipulation.md) · [Vision–Language Navigation](../tasks/vision-language-navigation.md)
- **可比公司与代表技术节点：** [Robbyant（蚂蚁灵波）](./robbyant.md) · [NVIDIA Cosmos](./nvidia-cosmos.md) · [NVIDIA SONIC](./nvidia-sonic.md) · [Google DeepMind](./painode-285-googledeepmind.md) · [Xiaomi-Robotics-1](./xiaomi-robotics-1.md) · [Agility Robotics](./agility-robotics.md) · [Sunday Robotics](./sunday-robotics.md)
- **达摩院 Rynn 系列（含先驱与评测节点）：** [WorldVLA](./paper-shenlan-wm-07-worldvla.md) · [RynnVLA-002](./paper-rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and.md) · [WorldOlympiad](./worldolympiad.md) · [RynnBrain 1.1](./paper-rynnbrain-1-1.md) · [RynnWorld-Teleop](./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md) · [RynnWorld-4D](./paper-rynnworld-4d-rgb-depth-flow.md) · [RynnUnify](./paper-rynnunify.md) · [RynnVLA-Latent](./paper-rynnvla-latent.md) · [RynnWorld-Latent](./paper-rynnworld-latent.md) · [Plan4D](./paper-plan4d.md) · [RoboFlywheel](./roboflywheel.md)
- **高德 ABot & DreamX 系列：** [ABot-PhysWorld](./paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md) · [DreamX-World 1.0](./paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md) · [WorldRoamBench](./paper-worldroambench.md) · [ABot-M0.5](./paper-abot-m05-mobile-manipulation-wam.md) · [ABot-AgentOS](./paper-pai-2607-10350-abotagentos.md) · [ABot-N1](./paper-abot-n1.md) · [ABot-World-0](./paper-abot-world-0.md) · [DreamX-Phi 1.0](./paper-dreamx-phi.md) · [ABot-Recon](./paper-abot-recon.md) · [ABot-World-0.5](./paper-abot-world-05.md)
- **通义 Wan / Qwen-Robot、ATH 人机迁移与边端引擎：** [MNN](./mnn.md) · [Wan](./paper-wan-video.md) · [Qwen-VLA](./qwen-vla.md) · [Qwen-RobotWorld](./qwen-robot-world.md) · [Qwen-RobotManip](./qwen-robot-manip.md) · [Qwen-RobotNav](./qwen-robot-nav.md) · [Qwen-RobotSuite](./qwen-robot-suite.md) · [EgoAlign](./paper-egoalign.md) · [λ0（HumanVerse-500）](./paper-lambda0-egocentric-human-pretraining.md)

## 参考来源

- [阿里巴巴具身智能与世界模型官方入口与组织核查](../../sources/sites/alibaba-robotics.md) — 1999-06-28 成立年份、四大研发线与全栈开源边界核查
- [机器人基础模型公司研发主入口索引（2026）](../../sources/sites/robot-foundation-model-company-research-2026.md)
- [MNN 官方仓库归档](../../sources/repos/mnn-official.md) · [Wan 视频基础模型论文归档](../../sources/papers/wan_video_arxiv_2503_20314.md) · [Qwen-RobotSuite 博客归档](../../sources/blogs/qwen_robot_suite.md) · [RoboFlywheel 站点归档](../../sources/sites/roboflywheel-com.md)
- 官方入口：[Alibaba Group](https://www.alibabagroup.com/en-US/about-alibaba) · [阿里巴巴达摩院](https://damo.alibaba.com/) · [达摩院机器人实验室](https://damo.alibaba.com/labs/robotics) · [DAMO Academy GitHub](https://github.com/alibaba-damo-academy) · [AMAP CV Lab GitHub](https://github.com/amap-cvlab) · [AMAP-ML GitHub](https://github.com/AMAP-ML)

## 推荐继续阅读

- [机器人大模型公司技术路径对照（2026）](../comparisons/robot-foundation-model-company-paths-2026.md) — 在全行业坐标系中定位阿里巴巴的多部门并联路径
- [WAM 纵深路线](../../roadmap/depth-wam.md) · [VLA 纵深路线](../../roadmap/depth-vla.md) — 沿纵深学习路径深入阿里系 WAM 与 VLA 核心方法
- [Alibaba DAMO Academy 官网](https://damo.alibaba.com/) · [Alibaba Group 官方简介](https://www.alibabagroup.com/en-US/about-alibaba) — 集团与达摩院官方研究入口与主体依据

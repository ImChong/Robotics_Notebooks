---
type: entity
tags: [nvidia, research-lab, embodied-ai, foundation-models, humanoid, vla, simulation, gear]
status: complete
updated: 2026-12-08
related:
  - ../methods/aspire.md
  - ../methods/egoscale.md
  - ../methods/enpire.md
  - ./nvidia-sonic.md
  - ./gr00t-wholebodycontrol.md
  - ./paper-hrl-stack-34-gr00t-n1.md
  - ./gr00t-visual-sim2real.md
  - ./jim-fan.md
  - ./zhengyi-luo.md
  - ./tairan-he.md
  - ../methods/vla.md
  - ../concepts/foundation-policy.md
  - ../queries/real-robot-policy-autoresearch-harness.md
  - ./paper-vesta-generalist-embodied-reasoning.md
  - ./paper-simfoundry-real2sim-scene-generation.md
original:
  - ../../sources/sites/nvidia-gear-lab-primary-audit-20261208.md
sources:
  - ../../sources/sites/nvidia-gear-lab-primary-audit-20261208.md
  - ../../sources/sites/nvidia-research-gear-lab.md
summary: "NVIDIA GEAR（Generalist Embodied Agent Research）由 Jim Fan 与 Yuke Zhu 领导，公开使命是构建虚拟与物理世界的具身智能体基础模型；研究议程覆盖多模态基础模型、通用人形机器人、Foundation Agents 与仿真合成数据，并发布 GR00T、SONIC、EgoScale、ENPIRE 等代表性工作。"
---

# NVIDIA GEAR Lab（Generalist Embodied Agent Research）

**GEAR** 是 NVIDIA Research 下的 **具身智能基础研究组**（门户：<https://research.nvidia.com/labs/gear/>），由 **[Linxi "Jim" Fan](./jim-fan.md)** 与 **Yuke Zhu** 领导。公开 slogan 为 *Building Generally Capable Agents in Many Worlds, Virtual and Real*——强调在 **仿真与真机** 两侧同时推进 **通才（generalist）** 具身能力，而非孤立优化单任务 specialist。

## 一句话定义

NVIDIA Research 的 GEAR 实验室研究虚拟与物理环境中的具身通才；本页索引实验室与公开项目，不把各项目当成一个统一的部署栈。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GEAR | Generalist Embodied Agent Research | NVIDIA 具身通才智能体研究组 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，常作 planner 或 VLA 骨干 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| LLM | Large Language Model | 大语言模型，常作高层任务/语言接口 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- **工业界具身基础模型枢纽：** GEAR 连续发布 **人形 VLA（GR00T 系）**、**规模化 WBT（SONIC）**、**人视频 scaling（EgoScale）**、**真机 autoresearch（ENPIRE）** 等可被本库多条学习路线直接引用的 **系统级锚点**。
- **「通才」叙事一致：** 主页四议程把 **规划/世界模型、机器人本体、游戏/仿真 agent、合成数据** 放在同一研究组——便于理解为何 GR00T、SONIC、EgoScale 等看似异质的工作 **共享工程栈与作者网络**（如 [Zhengyi Luo](./zhengyi-luo.md)、[Tairan He](./tairan-he.md)）。
- **与本库分层对齐：** GEAR 产出常对应知识库 **方法页（methods）+ 实体页（entities）+ 任务页（tasks）** 的交叉区：例如 SONIC → 低层 WBC；GR00T → VLA；EgoScale → manipulation 数据 scaling；ENPIRE → 真机策略开发 harness。

## 核心机制：研究议程（主页四支柱）

```mermaid
flowchart TB
  hub["GEAR Lab"]
  mfm["Multimodal Foundation Models<br/>LLM 规划 · VLM · 世界模型"]
  gpr["General-Purpose Robots<br/>locomotion · dexterous manipulation"]
  fa["Foundation Agents<br/>游戏/仿真中的 LAM"]
  sim["Simulation & Synthetic Data<br/>基础设施 · 合成管线"]

  hub --> mfm
  hub --> gpr
  hub --> fa
  hub --> sim

  mfm --> ex1["Planner / VLM 类工作"]
  gpr --> ex2["GR00T · SONIC · EgoScale"]
  fa --> ex3["Voyager · MineDojo 等"]
  sim --> ex4["Isaac / 合成演示 · Sim2Real"]
```

| 支柱 | 公开定义（归纳） | 本库已沉淀代表 |
|------|------------------|----------------|
| **Multimodal Foundation Models** | 互联网规模数据上的 LLM 规划、VLM、世界模型 | [VLA](../methods/vla.md) 生态中的 GR00T / planner 叙事 |
| **General-Purpose Robots** | 复杂环境人形 locomotion + 灵巧操作 | [SONIC](./nvidia-sonic.md)、[EgoScale](../methods/egoscale.md)、[GR00T-WholeBodyControl](./gr00t-wholebodycontrol.md) |
| **Foundation Agents** | 游戏/仿真中自探索、自举能力的大 action model | 主页 Featured：**Voyager**、**MineDojo**（待单独 ingest） |
| **Simulation & Synthetic Data** | 大规模学习的仿真 infra 与合成数据 | [GR00T Visual Sim2Real](./gr00t-visual-sim2real.md)、Isaac 系教程交叉 |

## 主页 Featured 项目（2026-06）

| 项目 | 一句话 | 本库状态 |
|------|--------|----------|
| **GR00T** | 人形机器人基础模型 | [GR00T N1 实体](./paper-hrl-stack-34-gr00t-n1.md)、[WBC 仓库](./gr00t-wholebodycontrol.md) |
| **Eureka** | Coding LLM 自动设计奖励 | 外链待深读 |
| **Voyager** | LLM 开放式具身 agent（Minecraft） | 外链待深读 |
| **VIMA** | 多模态 prompt 操作 | 外链待深读 |
| **MineDojo** | 互联网知识开放式 agent | 外链待深读 |
| **EgoScale** | 人视频 scaling 解锁灵巧操作 | [EgoScale 方法页](../methods/egoscale.md) |

**项目索引页另列：** MimicPlay（长时程模仿学习）—— 尚未单独 ingest。

## 本库已索引的 GEAR 系工作（扩展）

主页 Featured **不等于完整目录**。以下工作亦常标注 NVIDIA GEAR 署名或挂在 `research.nvidia.com/labs/gear/` 子路径：

| 工作 | 角色 | 本库入口 |
|------|------|----------|
| **SONIC** | 规模化人形 motion tracking / 统一低层接口 | [sonic-motion-tracking.md](./nvidia-sonic.md) |
| **ENPIRE** | 真机 coding-agent 策略自改进 harness | [enpire.md](../methods/enpire.md) |
| **ASPIRE** | 持续学习 code-as-policy + 可扩展技能库（arXiv:2607.00272；NVlabs/ASPIRE 代码已开源） | [aspire.md](../methods/aspire.md) |
| **GaP** | Graph-as-Policy 多 agent harness + 变体自动化 benchmark | [paper-gap-graph-as-policy.md](./paper-gap-graph-as-policy.md) |
| **Vesta** | 统一定位/VLN/具身推理/记忆子任务规划的通才 planner VLM | [paper-vesta-generalist-embodied-reasoning.md](./paper-vesta-generalist-embodied-reasoning.md) |
| **GR00T Visual Sim2Real** | VIRAL / DoorMan 等像素→动作迁移 | [gr00t-visual-sim2real.md](./gr00t-visual-sim2real.md) |
| **SimFoundry** | 真机视频 → 数字孪生 + cousins；real-to-sim 评测与 sim-to-real 操作训练；**部分开源** [NVlabs/SimFoundry](https://github.com/NVlabs/SimFoundry) | [paper-simfoundry-real2sim-scene-generation.md](./paper-simfoundry-real2sim-scene-generation.md) |
| **Real-robot autoresearch** | ENPIRE 与机队 scaling 讨论 | [real-robot-policy-autoresearch-harness.md](../queries/real-robot-policy-autoresearch-harness.md) |

## 源码运行时序图

GEAR Lab 为研究组实体，无单一统一源码仓库；其代表性开源工程各自对应独立代码仓与 wiki 专页（如 [GR00T-WholeBodyControl](./gr00t-wholebodycontrol.md)、[SONIC](./nvidia-sonic.md)、[SimFoundry](./paper-simfoundry-real2sim-scene-generation.md)）。以下以本页所列代表性开源仓库 [NVlabs/SimFoundry](https://github.com/NVlabs/SimFoundry)（`main` 分支）为例，给出统一调度器 `scripts/pipeline/run.sh` 驱动的三段可运行流水线时序：

```mermaid
sequenceDiagram
    autonumber
    actor U as 开发者
    participant DIS as scripts/pipeline/run.sh
    participant A as A_reconstruction/run.sh<br/>run_reconstruction.py
    participant B as B_augmentation/run.sh<br/>run_augmentation.py
    participant C as C_application/run.sh<br/>run_application.py
    participant OG as OmniGibson /<br/>simfoundry/envs/
    U->>DIS: 指定 A_reconstruction|B_augmentation|C_application
    DIS->>A: --scene-name --video-fpath<br/>[--detect-articulation] [--bg-splat]
    A->>A: stages 1b–14（深度 / 分割 / Hunyuan3D / 位姿 / USD）
    A-->>OG: 输出 reconstructed_og_scene.json
    DIS->>B: --scene-name [--phases ...]
    B->>B: stages 1–8（object/scene/task cousins）
    B-->>OG: 输出场景变体与任务提议 YAML
    DIS->>C: --scene-name --mode smoke-random|eval|demo|full
    C->>OG: 加载重建场景运行 smoke / 评测 / 遥操作脚本
```

- **模块边界**：`scripts/pipeline/A_reconstruction/run.sh`、`B_augmentation/run.sh` 与 `C_application/run.sh` 均经 `simfoundry.pipeline.orchestrator.run_pipeline` 调度具体阶段脚本；交互编辑入口另见 `scripts/interactive/run_editor.sh`（`interactive_scene_editor.py`）。
- **核查源码文件**：`README.md`、`scripts/pipeline/run.sh`、`scripts/pipeline/A_reconstruction/run.sh`、`scripts/pipeline/A_reconstruction/run_reconstruction.py`、`scripts/pipeline/B_augmentation/run.sh`、`scripts/pipeline/B_augmentation/run_augmentation.py`、`scripts/pipeline/C_application/run.sh`、`scripts/pipeline/C_application/run_application.py`。

## 工程实践

按任务选择证据：人形基础模型看 GR00T 的本体接口与训练配置，低层运动回传看 SONIC，第一视角人类数据扩展看 EgoScale。判断可复现性要分别核对论文、目标平台、代码、权重和评测记录；有实验室主页或演示不等于有可下载的部署产物。

## 常见误区或局限

- **GEAR ≠ 全部 NVIDIA 机器人产品：** Isaac Sim/Lab、Omniverse、Physical AI Learning 等属 **更广 NVIDIA 生态**；GEAR 聚焦 **研究组论文与开源模型**（见 [NVIDIA Physical AI Learning](./nvidia-physical-ai-learning.md) 对照）。
- **首页项目列表会变：** 新论文可能先以 arXiv + 独立项目页发布，**滞后**出现在 `/gear/` 首页；策展应以 **论文/仓库** 为准。
- **「Foundation Agent」与「VLA」边界：** GEAR 同时推进 **游戏 agent（Voyager）** 与 **真机 VLA（GR00T）**；读论文时需分清 **动作空间、观测与部署约束**。

## 与其他页面的关系

- [GR00T-WholeBodyControl](./gr00t-wholebodycontrol.md) — GEAR 人形 **低层控制单仓**（WBC + SONIC + MotionBricks）
- [EgoScale](../methods/egoscale.md) — GEAR **人视频 → 灵巧 VLA** scaling 叙事
- [ENPIRE](../methods/enpire.md) — GEAR **真机 autoresearch** 闭环
- [ASPIRE](../methods/aspire.md) — GEAR **程序技能库持续学习**（code-as-policy + 进化搜索）
- [GaP](./paper-gap-graph-as-policy.md) — **Graph-as-Policy** + VA 任务类（Jim Fan / Yuke Zhu 署名网络）
- [Jim Fan（范林熹）](./jim-fan.md) — GEAR 共同 PI、AI Agents Initiative 负责人
- [Zhengyi Luo](./zhengyi-luo.md) / [Tairan He](./tairan-he.md) — GEAR–CMU 合作作者网络节点
- [Foundation Policy](../concepts/foundation-policy.md) — 通才策略抽象层

## 推荐继续阅读

- GEAR 门户：<https://research.nvidia.com/labs/gear/>
- 项目索引：<https://research.nvidia.com/labs/gear/projects/>
- SONIC 演示：<https://nvlabs.github.io/GEAR-SONIC/>
- Isaac-GR00T：<https://github.com/NVIDIA/Isaac-GR00T>

## 参考来源

- [一手资料核对记录](../../sources/sites/nvidia-gear-lab-primary-audit-20261208.md)

- [nvidia-research-gear-lab.md](../../sources/sites/nvidia-research-gear-lab.md) — GEAR 主页与项目索引策展
- [nvidia-research-egoscale.md](../../sources/sites/nvidia-research-egoscale.md) — EgoScale 子站
- [nvidia-research-enpire.md](../../sources/sites/nvidia-research-enpire.md) — ENPIRE 子站

## 关联页面

- [SONIC（规模化运动跟踪）](./nvidia-sonic.md)
- [EgoScale](../methods/egoscale.md)
- [ENPIRE](../methods/enpire.md)
- [ASPIRE](../methods/aspire.md)
- [GaP（Graph-as-Policy）](./paper-gap-graph-as-policy.md)
- [GR00T-WholeBodyControl](./gr00t-wholebodycontrol.md)

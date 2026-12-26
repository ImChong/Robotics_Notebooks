---
type: entity
tags: [paper, 3d-generation, vision-language-model, diffusion, simulation, embodied-ai, dataset, articulated-objects, hku]
status: complete
updated: 2026-12-10
arxiv: "2605.05163"
summary: "PhysForge（arXiv:2605.05163）：VLM 生成分层物理蓝图 + KineVoxel Injection 协同扩散合成仿真就绪关节 3D 资产；PhysDB 约 15 万四档物理标注；报告在 PhysXNet / PhysDB / PartObjaverse-Tiny 等与操作仿真、游戏引擎导入相关的评测与演示。"
original: ../../sources/papers/physforge_arxiv_2605_05163.md
sources:
  - ../../sources/papers/physforge_arxiv_2605_05163.md
related:
  - ./paper-from-parts-to-sim.md
  - ../concepts/sim2real.md
  - ./articraft.md
  - ./physx-omni.md
  - ./robotwin.md
  - ./sapien.md
  - ./paper-diffgi.md
  - ./paper-gator.md
  - ../tasks/manipulation.md
---

# PhysForge（Physics-Grounded 3D Assets for Interactive Virtual Worlds）

**PhysForge** 是 HKU MMLab 与腾讯混元等合作者的论文工作（arXiv:2605.05163，项目页 [PhysForge](https://hku-mmlab.github.io/PhysForge/)）：把 **单视图（+ 可选 2D mask）** 条件下的 **部件化、可仿真交互 3D 资产** 生成表述为 **「物理规划」与「物理实现」解耦** 的两阶段管线——先由 **VLM** 产出 **分层物理蓝图（Hierarchical Physical Blueprint）**，再由 **物理接地扩散模型** 在 **KineVoxel Injection（KVI）** 中与几何 **联合去噪**，显式合成 **关节原点、轴向与限位** 等连续运动学量，以缓解「仅有静态外壳网格」在 **具身仿真与交互世界** 中的部署缺口。

## 一句话定义

**用世界知识做部件级物理规划，用扩散做几何—运动学协同落地，使生成资产在仿真里具备可操作的关节与物理语义，而不是只能看的壳。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，VLA 的上游 |
| SDK | Software Development Kit | 软件开发工具包 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要

- **数据引擎视角：** 交互式虚拟世界与机器人操作仿真都受限于 **高质量、可关节、带物理字段** 的资产供给；论文将问题从「好看」推进到 **功能 plausible + simulation-ready**。
- **分工明确：** **VLM** 擅长 **结构/语义/离散物理属性** 与 **部件分解消歧**；**扩散头** 负责 **连续关节参数** 的精细回归；**KVI** 给出二者在同一去噪框架内的 **耦合接口**。
- **可对照工程路线：** 与 **程序化 agent + SDK** 生成（如 [Articraft](./articraft.md)）、**VLM + RLE 体素统一三类物理对象**（如 [PhysX-Omni](./physx-omni.md)）形成 **学习式端到端** vs **符号程序 + 验证闭环** vs **PhysX 系 sim-ready 统一生成** 的对照谱系。

## 方法栈

见上文 **核心结构** 与 **流程总览**（`###` 小节）；完整机制与模块分工以原文为准。

## 工程实践

- 基于单视图图像经 VLM 物理蓝图预测与 KineVoxel 扩散生成可直接导出带运动学关节与碰撞属性的 URDF 资产，用于 SAPIEN 或 RoboTwin 操作仿真集成；实际部署前仍需人工抽检轴线精度。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心结构

| 模块 | 作用 |
|------|------|
| **PhysDB** | 约 **150k** 对象；**四档**标注：**整体**（尺度、场景）、**静态**（语义、材料、质量）、**功能**（内在功能、状态机）、**交互**（affordance、关节类型与运动学定义）；Objaverse 来源 + 人机协同标注；关节数值真值训练辅以 **PartNet-Mobility**、**Infinite-Mobility**（论文 §3.1）。 |
| **阶段 1：VLM 蓝图** | 基于 **Qwen2.5-VL** 微调；输入图像、可选 mask、**TRELLIS** 风格粗体素；**PartField** 编码 + 3D 卷积下采样体素嵌入；自回归输出部件 **AABB**（离散坐标 token）及每部件物理字段；论文强调 **共预测物理属性可减轻部件粒度歧义**（可无 mask 规划）。 |
| **阶段 2：KVI 扩散** | 在 **OmniPart** 二阶段之上扩展：每部件 **8 维**关节参数向量经缩放后入 **\(E_{\text{kine}}\)** 得 **KineVoxel** latent，与几何 voxel latents 拼接进 **middle transformer**；**关节类型嵌入** 来自蓝图；**CFM** 复合损失 \( \mathcal{L}_{\text{geo}} + \lambda_{\text{kine}} \mathcal{L}_{\text{kine}} \)，\(\lambda_{\text{kine}}=10\)。 |

### 流程总览

```mermaid
flowchart LR
  I["单视图图像\n(+ 可选 mask)"] --> V["粗 3D 体素\n(如 TRELLIS 阶段)"]
  I --> P1["阶段 1：VLM\n分层物理蓝图"]
  V --> P1
  P1 --> B["部件布局 + 材料/功能/\n关节类型与语义约束"]
  B --> P2["阶段 2：条件扩散\n几何 latents"]
  B --> KVI["KineVoxel Injection\n连续关节参数 latents"]
  P2 --> M["高保真网格 +\n纹理 + 精确关节"]
  KVI --> M
  M --> SIM["RoboTwin / Unity / UE\n等仿真或游戏导入"]
```

## 结论

**PhysForge 的核心判断是「物理规划」与「物理实现」应当解耦：VLM 出分层物理蓝图，扩散在 KineVoxel Injection 里把连续关节参数与几何一起去噪，目标是生成能进仿真的关节资产而不是只能看的静态外壳。**

- 分工是机制主线：VLM 负责结构/语义/离散物理属性与部件分解消歧（共预测物理属性可减轻部件粒度歧义，因而支持无 mask 规划），扩散头负责连续关节参数回归，KVI 则是二者在同一去噪框架内的耦合接口。
- 数据侧 PhysDB（约 15 万对象、整体/静态/功能/交互四档标注）是整条流程的前提，但论文自陈大规模下精确 3D 轴标注困难，关节数值真值仍需 PartNet-Mobility、Infinite-Mobility 补监督——不要把数据规模等同于可用真值。
- 落地门槛高：依赖 VLM 微调、多数据源与扩散训练栈，复现与算力成本显著；相比纯程序化生成，逐字段人工改蓝图的可编辑体验需以官方代码为准。
- 定位对照：与 [Articraft](./articraft.md) 的 Agent + SDK 程序化路线、[PhysX-Omni](./physx-omni.md) 的 sim-ready 统一生成，构成「学习式端到端 vs 符号程序 + 验证闭环 vs PhysX 系统一生成」的谱系。
- 本页正文侧重方法结构与知识库交叉引用；定量表格与 ablation 见原文 PDF。

## 实验与评测

- 量化指标、消融与 sim2real / 实机结果见 **原文 PDF** 与 [参考来源](#参考来源)；本页正文侧重方法结构与知识库交叉引用。

## 与其他工作对比

- 正文已给出与相邻路线 / baseline 的 **定性对照**；定量表格与 ablation 见原文（[参考来源](#参考来源)）。

## 数据与就绪度速查

- **许可证：** PhysDB 源自 Objaverse 等，研究用途；商用以官方页面 / 源数据许可为准。
- **重定向就绪度：** 生成 **关节化 sim-ready** 资产（含运动学 / affordance），可导出 URDF 导入仿真适配。

## 局限与风险：常见误区或局限

- **误区：** 把 **PhysDB 规模**直接等同于 **任意类别上关节数值标注都已精确到可用真值**；论文明确大规模下 **精确 3D 轴** 标注困难，需 **PartNet-Mobility 等**补运动学监督。
- **局限：** 管线依赖 **VLM 微调、多数据源与扩散训练栈**，复现与算力门槛高；与 **纯程序化资产生成**相比，**可解释编辑**（逐字段人工改蓝图）的工具体验需结合官方代码评估（以仓库为准）。

## 关联页面

- [From Parts to Sim](./paper-from-parts-to-sim.md)：区分物理行为先验与真实系统辨识，自下而上生成关节资产。

- [Articraft](./articraft.md) — **Agent + SDK** 式可关节资产生成对照。
- [PhysX-Omni](./physx-omni.md) — **Qwen2.5-VL + 模板 RLE + TRELLIS**，统一刚体/可变形/关节体 sim-ready 生成与 PhysXVerse / PhysX-Bench。
- [RoboTwin 2.0](./robotwin.md) — 论文展示 **双臂操作仿真** 下游语境之一。
- [SAPIEN（仿真引擎）](./sapien.md) — 关节体交互仿真栈语境。
- [Sim2Real](../concepts/sim2real.md) — 资产 **动力学/碰撞/关节** 与仿真器一致性总提醒。
- [Manipulation（任务总览）](../tasks/manipulation.md) — 操作学习对 **可交互场景资产** 的需求背景。
- [DiffGI](./paper-diffgi.md) — **薄壳 / UV geometry image** 生成对照（偏表面边界，而非关节物理蓝图）。
- [SCULPT](./paper-sculpt-subtractive-3d-part-generation.md) — **TRELLIS.2 潜空间减法式部件生成**；纹理部件分解但不带关节/物理字段。
- [RADmesh](./paper-radmesh.md) — **文本引导 remesh-aware 网格形变**；适合给已有 mesh 长部件，再接入 sim-ready 管线。
- [GATOR](./paper-gator.md) — 从多视图场景图像重建有纹理、保留场景位姿的物体；与 PhysForge 的单视图可关节资产生成目标互补。

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：对照场景、资产与可运行性检查。

## 参考来源

- [PhysForge 论文摘录（arXiv:2605.05163）](../../sources/papers/physforge_arxiv_2605_05163.md)

## 推荐继续阅读

- 论文 PDF：<https://arxiv.org/pdf/2605.05163>
- 项目主页：<https://hku-mmlab.github.io/PhysForge/>

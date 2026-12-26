---

type: entity
tags:
  - 3d-generation
  - vision-language-model
  - simulation
  - dataset
  - embodied-ai
  - articulated-objects
  - deformable-objects
  - huggingface
status: complete
original: ../../sources/papers/physx_omni_arxiv_2605_21572.md
updated: 2026-12-12
arxiv: "2605.21572"
related:
  - ./paper-from-parts-to-sim.md
  - ./paper-physforge-physics-grounded-3d-assets.md
  - ./articraft.md
  - ./paper-video2door-traversal.md
  - ./sapien.md
  - ./robotwin.md
  - ../tasks/manipulation.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/physx_omni_arxiv_2605_21572.md
  - ../../sources/sites/physx-omni-github-io.md
  - ../../sources/repos/physx-omni.md
  - ../../sources/repos/physx-omni-physxverse.md
summary: "PhysX-Omni（arXiv:2605.21572）：Qwen2.5-VL 统一生成刚体/可变形/关节化 sim-ready 3D 资产，模板化 RLE 几何表征 + TRELLIS 解码；配套 PhysXVerse（8.7K+）与 PhysX-Bench 六维物理评测。"
---

# PhysX-Omni（统一仿真就绪物理 3D 生成）

**PhysX-Omni**（S-Lab NTU / ACE Robotics，arXiv:2605.21572）是面向 **具身 AI、游戏与物理仿真** 的 **统一 sim-ready 3D 生成** 框架：在 **单张完整或部分遮挡图像** 条件下，经 **Vision-Language Model（Qwen2.5-VL-7B-Instruct）** 粗到细推理，输出带 **绝对尺度、材料、affordance、运动学、功能描述** 的 **刚性、可变形与关节化** 资产，并可经官方管线导出 **URDF/XML** 等仿真格式。公开入口包括 [项目页](https://physx-omni.github.io/)、[GitHub](https://github.com/physx-omni/PhysX-Omni)、[PhysXVerse 数据集](https://huggingface.co/datasets/PhysX-Omni/PhysXVerse) 与 [预训练权重](https://huggingface.co/PhysX-Omni/PhysX-Omni)。

## 一句话定义

**用 VLM 统一「全局物理理解 + 部件级高分辨率几何」，摆脱分割瓶颈，一次框架覆盖三类物理对象并直接落地仿真。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| AI | Artificial Intelligence | 人工智能 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，VLA 的上游 |
| SDK | Software Development Kit | 软件开发工具包 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要

- **数据引擎视角：** 机器人操作、交互仿真与开放世界需要的不只是「好看网格」，而是 **可碰撞、可关节、可变形、带尺度与材料语义** 的资产；PhysX-Omni 把 **生成与理解** 绑在同一 VLM 栈上，并发布 **PhysXVerse** 缓解类别与物理字段稀缺。
- **相对前序 PhysX 线：** [PhysXGen](https://arxiv.org/abs/2605.05163) / **PhysX-Anything** 等已探索 sim-ready 生成，但多受 **数据多样性** 与 **显式分割阶段** 限制；本文用 **模板化 2D RLE** 直接编码高分辨率体素切片，报告在 **运动学** 等指标上相对 PhysX-Anything 的大幅提升（论文表 1，PhysXVerse 测试集 kinematic ≈ **0.92** vs **0.42**）。
- **可复现评测：** **PhysX-Bench** 用渲染图/视频 + 开源 VLM 在野外评估 **六维物理属性**，弥补「无 GT 时难以评物理」的缺口。

## 核心结构

| 组件 | 作用 |
|------|------|
| **全局–局部 VLM 推理** | 先推断类别、语义、绝对尺度、部件层级与物理先验，再多轮生成各部件几何与物理字段（与 PhysX-Anything 类似的 coarse-to-fine，但几何表征不同）。 |
| **模板化 RLE 几何** | 部件体素沿 **z 轴切片** → 每层 2D 二值 mask → **经典 RLE** 转文本；引入 **template layer** 存共享结构、其余层存残差，压缩序列且 **不增 VLM 词表 special token**。 |
| **TRELLIS 解码** | 生成体素 latents 后由 **TRELLIS** 出高保真网格，**无需额外 mesh 分割/拓扑精修**（论文 §4.1）。 |
| **PhysXVerse** | **8.7K+** 资产、**2.9K+** 类；基于 **PartVerse** 分割 + VLM 初标 + 人工校验；与 PhysXNet 结构对齐。 |
| **PhysX-Bench** | **Geometry**（CLIP / 3D consistency / visual quality）、**absolute scale**、**material**（落体/落水仿真视频）、**affordance**、**kinematics**（运动视频一致性）、**description**（部件 mask 语义对齐）。 |
| **训练语料** | **PhysXNet + PhysX-Mobility + PhysXVerse** 合计 **42K+**；每物体 **25** 条件视角；**64×A100** 约 **14 天**（论文实现细节）。 |

### 流程总览

```mermaid
flowchart LR
  IMG["单视图图像\n完整或部分遮挡"] --> G["VLM 全局理解\n类别 / 尺度 / 层级 / 物理先验"]
  G --> P["多轮部件级生成\n几何 RLE + 物理属性"]
  P --> DEC["TRELLIS 体素解码\n高保真网格"]
  DEC --> EXP["URDF / XML 等\n仿真就绪导出"]
  EXP --> DOWN["场景合成\n机器人策略学习等"]
  PV["PhysXVerse 等训练数据"] -.-> G
  PB["PhysX-Bench\n六维 VLM 评测"] -.-> EXP
```

## 核心原理

- **多模态物理属性推理**：结合几何结构与视觉语义，为 3D 资产预测部件级物理参数（质量、摩擦、弹性、关节限位）。
- **仿真就绪输出**：将推理结果写回统一物理描述格式，使生成资产可直接接入 Isaac Sim / MuJoCo 等物理引擎。

## 源码运行时序图

入口：权重拉取 `python download.py`；三段式推理 `python 1vlm_demo.py --imagepath demo --modelpath pretrain`、`python 2infer_geo.py --outputpath ./ours_demo`、`python 3jsongen_update.py --basepath ./ours_demo`；微调入口 `cd qwen-vl-finetune && sbatch scripts/train_physx.sh`（经 `torchrun` 调用 `qwenvl/train/train_qwen.py`）。

```mermaid
sequenceDiagram
  autonumber
  participant Tr as train_physx.sh + train_qwen.py
  participant VLM as 1vlm_demo.py Qwen2_5_VL
  participant RLE as 1vlm_demo.py RLE解码器
  participant Infer as 2infer_geo.py + decoder_each.py
  participant Trellis as TrellisImageTo3DPipeline
  participant Gen as 3jsongen_update.py
  participant Out as 输出目录 ours_demo

  opt 多卡监督微调阶段
    Tr->>Tr: 加载 physxverse64/physxnet64/physxmobility64 与 DeepSpeed Zero3 微调 Qwen2.5-VL
  end
  VLM->>VLM: 载入 pretrain 权重与 512x512 条件图及 RLE 提示模板
  VLM->>Out: generate_save 生成全局与部件物理描述 basic_info.txt
  loop 遍历每个部件 l_0..l_n
    VLM->>VLM: addmessage 追加多轮问答并生成文本 coord_i.txt
    VLM->>RLE: string_to_runs_by_z_lossless_robust 与 decode_voxel_2drle_by_z
    RLE-->>Out: 写入部件体素 ind_i.npy 与合并坐标 allind.npy
  end
  Infer->>Trellis: 读取 cond_img.png 与 allind.npy 调用 run_decoder
  Trellis->>Trellis: sample_slat 采样并按部件切片执行 decode_slat
  Trellis-->>Out: postprocessing_utils.to_glb 导出部件网格 glb 与旋转 obj
  Gen->>Out: 解析 basic_info.txt 与组关系写入 basic_info.json
  opt args.process 为真
    Gen->>Gen: generate_allcandidate 对齐关节轴心与候选边界
  end
  Gen-->>Out: 构建运动学树写入 basic.urdf 并调用 generate_mjcf 生成 basic.xml
```

图依据：`physx-omni/PhysX-Omni@46fa1cd`（2026-12-07 核对），通读了 `README.md`、`download.py`、`1vlm_demo.py`、`2infer_geo.py`、`decoder_each.py`、`3jsongen_update.py`、`trellis/pipelines/trellis_image_to_3d.py`、`qwen-vl-finetune/scripts/train_physx.sh`、`qwen-vl-finetune/qwenvl/train/train_qwen.py` 与 `benchmark/README.md`；未下载 Hugging Face 权重或实际运行训练与推理。

## 工程实践

- **资产管线衔接**：在 Real2Sim 资产入库前执行物理参数校验（如质量正定性、关节轴向与限位范围），避免仿真发散。

## 常见误区或局限

- **误区：** 把 **PhysXVerse** 等同于「所有类别关节数值都已精确到毫米级真值」；论文与 HF 卡片均强调 **VLM 初标 + 人工校验**，复杂运动学仍依赖仿真视频与 Bench 的 **相对/常识性** 评分。
- **误区：** 与 [PhysForge](./paper-physforge-physics-grounded-3d-assets.md) 混为同一系统——PhysForge 走 **分层物理蓝图 + KineVoxel 扩散**；PhysX-Omni 走 **纯 VLM 自回归 + RLE 体素 + TRELLIS**，同属 sim-ready 3D 但 **表征与训练栈不同**。
- **局限：** 训练与推理依赖 **大显存 VLM 微调、TRELLIS 与子模块生态**（PartNet-mobility、Depth-Anything 等）；真机策略实验以论文与仓库 **演示脚本** 为准，工程化产品管线仍需自行验收物理参数。

## 数据与就绪度速查

- **重定向就绪度：** 生成资产带绝对尺度、材料与运动学，可经官方管线导出 **URDF/XML**，sim-ready 直接导入仿真（可部署到仿真环境）。

## 关联页面

- [From Parts to Sim](./paper-from-parts-to-sim.md)：关节资产内部复杂性与可编辑中间行为参数，不是全类型物理资产。

- [PhysForge（论文实体）](./paper-physforge-physics-grounded-3d-assets.md) — **VLM 蓝图 + 扩散 KVI** 的物理 3D 生成对照。
- [SCULPT](./paper-sculpt-subtractive-3d-part-generation.md) — **TRELLIS.2 减法式部件 latent 分解**；共享 TRELLIS 生态但不含关节/物理字段。
- [Articraft](./articraft.md) — **Agent + SDK** 程序化可关节资产路线。
- [Video2DoorTraversal（论文实体）](./paper-video2door-traversal.md) — 把门实例资产生成与 PhysX-Omni / Articraft / Articulate-Anything 对照；DoorTwin 在门上几何分更高（arXiv:2608.20251）。
- [RoboTwin 2.0](./robotwin.md) — 操作仿真对 **可交互场景资产** 的需求语境。
- [SAPIEN](./sapien.md) — 关节体交互仿真栈。
- [Manipulation（任务总览）](../tasks/manipulation.md) — 操作学习数据与资产缺口背景。
- [Sim2Real](../concepts/sim2real.md) — 仿真器质量与资产动力学一致性提醒。

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：对照场景、资产与可运行性检查。

## 参考来源

- [PhysX-Omni 论文摘录（arXiv:2605.21572）](../../sources/papers/physx_omni_arxiv_2605_21572.md)
- [PhysX-Omni 项目页归档](../../sources/sites/physx-omni-github-io.md)
- [PhysX-Omni 代码仓库](../../sources/repos/physx-omni.md)
- [PhysXVerse 数据集（Hugging Face）](../../sources/repos/physx-omni-physxverse.md)

## 推荐继续阅读

- 论文 PDF：<https://arxiv.org/pdf/2605.21572>
- 项目主页：<https://physx-omni.github.io/>
- PhysXVerse：<https://huggingface.co/datasets/PhysX-Omni/PhysXVerse>
- 前序数据集 PhysXNet：<https://huggingface.co/datasets/Caoza/PhysX-3D>

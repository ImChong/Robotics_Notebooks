---
type: entity
project_id: alchemy3d
arxiv: "2609.34271"
project: https://libd1.github.io/Alchemy3D-Project/
code: https://github.com/libd1/Alchemy3D
weights: https://huggingface.co/libadi/Alchemy3D
tags: [paper, 3d-generation, flow-matching, asset-editing, hku, sysu, shenzhen-loop-area, shanghai-innovation-institute]
status: complete
updated: 2026-12-24
summary: "Alchemy3D 用源与目标潜 token 联合流匹配，实现已有3D网格编辑；全库138万编辑对、统一训练82.5万对，实际开放四种推理模型；并非物理资产生成。"
original:
  - ../../sources/papers/alchemy3d-arxiv-2609-34271.md
sources:
  - ../../sources/papers/alchemy3d-arxiv-2609-34271.md
  - ../../sources/repos/alchemy3d.md
  - ../../sources/sites/alchemy3d.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
  - ../concepts/flow-matching-embodied-policy.md
  - ./paper-physforge-physics-grounded-3d-assets.md
---

# Alchemy3D：百万规模数据驱动的通用三维资产编辑 / Scaling Versatile 3D Assets Editing with a Million-Scale Dataset

## 一句话定义

把已存在的三维资产作为源条件，联合源与目标潜空间 token 做流匹配生成，通过图像或文字修改几何、材质、姿态并尽量保持未编辑部分。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| SLat | Structured Latent | 结构化三维潜表示 |
| PBR | Physically Based Rendering | 渲染材质属性，非动力学物理 |
| FM | Flow Matching | 速度场生成式学习 |
| DMD | Distribution Matching Distillation | 分布匹配蒸馏 |
| LoRA | Low-Rank Adaptation | 低秩参数适配 |
| mIoU | Mean Intersection over Union | 部件分割重叠指标 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Badi Li、Tianxin Huang、Yu Zhou、Wei-Shi Zheng、Yi Ma、Shenghua Gao |
| 机构 | 香港大学、深圳河套研究院、上海创智学院、中山大学 |
| 资料 | [arXiv v1](https://arxiv.org/abs/2609.34271v1) 2026-09-28，32 页；未核实 ICLR 2027 录用 |
| 开放 | [代码](https://github.com/libd1/Alchemy3D) · [主模型](https://huggingface.co/libadi/Alchemy3D) · [数据](https://huggingface.co/datasets/libadi/Alchemy3D-1M) · [基准](https://huggingface.co/datasets/libadi/GEdit3D-Bench) |

## 为什么重要

机器人仿真经常需要成批资产变化来扩充场景外观和几何多样性。相比仅从文本重新生成，资产编辑需要保持现有身份和结构；但可视网格改变不自动提供可碰撞、可关节化、可抓取的物性和安全交互条件。

## 核心原理

1. 数据：全库 1,249,862 资产、1,382,596 编辑对，7 类；统一训练 825,040 对（动画下采样，分割留作下游）。增删替换先用二维生成编辑对，筛选、生成3D mask，按原采样轨迹约束无关区域；局部外观编辑保留粗 occupancy、可变细几何和材质。动画采用同物体不同帧或 SAPIEN 关节模拟采样，不是动态仿真策略数据。
2. 模型：源 token 和有噪声的目标 token 直接拼接，self-attention 交互，不是独立 ControlNet 分支；图像 DINOv3 或文本 Qwen3.5-2B 条件 cross-attention。沿 TRELLIS.2 三阶段 sparse structure→shape SLat→PBR SLat 生成；训练 FM 用目标与噪声之差监督速度场。
3. 加速：先 MeanFlow（连续流 map），再 on-policy DMD + MeanFlow，rank256 LoRA；Turbo 3步对常规12步（前两阶段 CFG）。分割用 rank96 LoRA 适配 PBR 着色，1–8 多视角分割图输入。
4. 基准 GEdit3D-Bench 2,100 编辑对，六类。质量、美学、特征对齐、Gemini-3.8-Flash 编辑成功/指令/身份/画质分开测，不用单一重建 mesh 作唯一真值；论文评分抽400，发布 metadata_small 420 不可混算。

```mermaid
flowchart LR
    SRC["源 GLB"] --> ENC["源体素、几何、PBR 编码"]
    COND["目标图或指令"] --> CT["条件编码"]
    ENC --> SS["源目标联动：稀疏结构"]
    CT --> SS
    SS --> SH["几何 SLat"]
    ENC --> SH
    CT --> SH
    SH --> PBR["PBR SLat"]
    ENC --> PBR
    CT --> PBR
    PBR --> OUT["解码网格、材质"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Ex as example.py
    participant Pipe as Alchemy3DPipeline
    participant Enc as encode_cond 与 encode
    participant Sam as 三阶段 sampler
    participant Mesh as decode_latent
    Ex->>Pipe: from_pretrained 读取 pipeline.json
    Ex->>Pipe: run(source,image)
    Pipe->>Enc: 条件与源资产编码
    Enc-->>Pipe: source latents 与 cond
    Pipe->>Sam: sample_sparse_structure
    Sam-->>Pipe: coords
    Pipe->>Sam: sample_shape_slat
    Pipe->>Sam: sample_tex_slat
    Pipe->>Mesh: shape 与 texture SLat
    Mesh-->>Ex: 输出 mesh
    Ex->>Ex: mesh2glb_fast 导出 GLB
```

真实图像 Pipeline.run 默认 resolution512、mask 可选；Segment 单独入口固定源 shape，仅采样材质并可映射 color2label 到源网格。可视部件语义不等于碰撞、质量与关节参数。

## 评测与证据

| 指标 | 作者结果及限制 |
|---|---|
| GEdit3D-Bench 结构编辑（Table2） | Base/Turbo MLLM SR 89.55/88.18%，基线 Nano3D 51.14%、3DEditFormer58.90%、PartFlow55.50%；Base 人偏好70.7%，Turbo人偏好未测 |
| H200采样速度 | 十例均值 5.202→1.231 s，约4.23×；不是GLB输入至导出端到端 |
| 外观编辑 Table9 | Base local/global 54.4/28.3%，Turbo61.3/50%；不以结构结果替代外观 |
| Instruct Table6 | GEdit3D-Bench 45.67% vs Steer3D 12.37%；文字条件仍弱于图像条件 |
| PartObjaverse-Tiny | Segment 1/2/4/8视角 mIoU 63.10/65.23/66.98/68.70，SegViGen53.49 |
| 训练 Table8 | Base三阶段 16×H200，约83.33/133.61/162.50 h，Turbo蒸馏阶段24×H200；非单消费卡训练 |

## 与其他工作对比

VoxHammer 和 Nano3D 利用预训练生成模型的免训练编辑路径；3DEditFormer/PartFlow 用配对数据学习。Alchemy3D 主要优势是更广的配对编辑类型和源—目标联合 attention，但基准支持类型不统一。Table11/13 在与单一重建目标逐像素/几何匹配指标上更差；来源和偏好指标更好，不可概括为所有指标最优。与 [PhysForge](paper-physforge-physics-grounded-3d-assets.md) 的物理蓝图不同，Alchemy3D 输出视觉资产，未验证运动学/动力学接地。

## 结论

Alchemy3D 适合作为仿真资产外观和形态变体的候选生成模块，不是闭环机器人控制器，也不是直接可交互的物理数字孪生。

- 数据规模、实际统一训练量和分割迁移数据分别统计。
- 采样时间不包含所有编码、渲染、网格导出后处理。
- 外观编辑仍有任务冲突，需采用分项评测与人工检验。
- 面向 Real2Sim 时需额外计算可碰撞几何、质量惯量、关节与材质摩擦，检查资产导入与交互。

## 工程实践

主仓 Apache-2.0，公开 [Base](https://huggingface.co/libadi/Alchemy3D)、[Turbo](https://huggingface.co/libadi/Alchemy3D-Turbo)、[Instruct](https://huggingface.co/libadi/Alchemy3D-Instruct)、[Segment](https://huggingface.co/libadi/Alchemy3D-Segment) 文件清单可核实；Flux 权重未核实。README 推荐至少24GB显存、H200 验证，不宣称 RTX3070 8GB 可直接运行。HF 1M 数据库仅512 latent/元数据等，ModelScope 宣称全量含 GLB 和1024。97 Python AST 通过，未执行 GPU 推理、下载全部模型或复现 benchmark。

## 局限与风险

VLM 自动标注有左右/低质量误差；联合多种编辑导致任务冲突。主仓训练和自动分割图制备未开放，评测仓固定提交仅 LICENSE，无可运行评测代码。动画输出变化后的姿势并不表示已产生可控 skeleton/rig/关节动力学；PBR 材质不等于摩擦系数。原始第三方资产具备各自许可证。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [流匹配与具身策略](../concepts/flow-matching-embodied-policy.md)：数学机制相通，生成目标不同。
- [PhysForge](paper-physforge-physics-grounded-3d-assets.md)
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)

## 参考来源

- [论文全文归档](../../sources/papers/alchemy3d-arxiv-2609-34271.md)
- [官方代码、权重与数据](../../sources/repos/alchemy3d.md)
- [项目页归档](../../sources/sites/alchemy3d.md)

## 推荐继续阅读

- [官方项目主页](https://libd1.github.io/Alchemy3D-Project/)
- [TRELLIS.2 官方仓库](https://github.com/microsoft/TRELLIS.2)

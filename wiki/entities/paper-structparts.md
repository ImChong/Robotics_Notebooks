---
type: entity
project_id: structparts
arxiv: "2610.21850"
project: https://zhao-yiqun.github.io/structparts/
code: https://github.com/zhao-yiqun/structparts-code
weights: https://huggingface.co/Goatzyq/structparts
status: complete
updated: 2026-12-24
tags: [paper, 3d-generation, part-segmentation, flow-matching, real2sim, hku, transcengram, tencent, shenzhen-loop-area]
summary: "StructParts 在同一部件 latent 上交替局部128³与整体512³ RoPE 注意力，复用整体生成先验细化可分件网格；GT布局下部件CD .107，预测布局整体CD .045；依赖外部分割scaffold，公开仅最小推理。"
original: ../../sources/papers/structparts-arxiv-2610-21850.md
sources:
  - ../../sources/papers/structparts-arxiv-2610-21850.md
  - ../../sources/repos/structparts.md
  - ../../sources/sites/structparts.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
  - ./paper-decomvoxel.md
  - ./paper-gensfm.md
---

# StructParts：复用整体三维先验的可分件生成

[arXiv:2610.21850v1](https://arxiv.org/abs/2610.21850v1) · [项目页](https://zhao-yiqun.github.io/structparts/) · [实际推理代码](https://github.com/zhao-yiqun/structparts-code) · [模型](https://huggingface.co/Goatzyq/structparts)；NeurIPS 2026。

## 一句话定义

把粗分件 mesh 作为空间锚，同一个部件 token 在局部归一空间读取细节先验、在整体空间读取结构先验，交替注意力从参考图产生可单独导出的部件网格。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RoPE | Rotary Positional Embedding | 双空间位置编码 |
| DiT | Diffusion Transformer | 部件 latent 流匹配 |
| VAE | Variational Autoencoder | 结构 latent 与隐式表面场 |
| CFG | Classifier-Free Guidance | 有条件/无条件速度融合 |
| CD | Chamfer Distance | 几何表面距离 |
| FPS | Farthest Point Sampling | 限制活跃 voxel 数 |

## 为什么重要

单体生成先验能恢复细节却常输出一张融合网格；若每个部件只看自身空间会丢失装配关系，只在整个物体空间生成则小部件分辨率下降。StructParts 保持先验原生 mesh 条件格式，仅增加面级标签及局部/全局位置帧。可独立编辑网格仍不意味着识别了物理关节。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 香港大学、Transengram、腾讯、深圳河套研究院 |
| 作者 | Yiqun Zhao、Binbin Huang、Haobin Duan、Zibo Zhao、Shenghua Gao（通讯） |
| 训练 | Partverse-XL 36k objects/240k parts；Hunyuan3D-2.1初始化，40k steps，8 H200×4天=768 H200-hours |
| 公开 | 推理代码、DiT/VAE权重；不含完整训练与评测脚本、自动 scaffold、编辑 CLI |
| 评测 | PartObjaverse-Tiny 200 objects；另固定 ABO 200 objects |

## 核心原理与流程总览

```mermaid
flowchart TB
  im["参考图"] --> cond["DINOv2 图像条件"]
  im --> mesh["外部整体3D生成"]
  mesh --> seg["外部3D面级分割"]
  seg --> anchor["各部件采样、voxel及bbox"]
  anchor --> loc["局部128³ RoPE"]
  anchor --> glob["整体512³ RoPE"]
  noise["每部件噪声 latent"] --> dit["交替局部/全局 DiT flow"]
  loc --> dit
  glob --> dit
  cond --> dit
  dit --> vae["逐部件VAE表面解码"]
  vae --> out["独立mesh + 合成场景"]
```

- scaffold=(V,F,L)，每个三角面一个 part id；训练用密闭 GT 网格，推理论文设 Hunyuan3D-2.1/P3-SAM 上游。图像始终跨注意力供给细节。Fig.2 的 GT mesh 是流程示意，不是生成效果。
- 每部件独立归一 bbox，表面采样量化到128³；反变换同一 voxel center 至整个物体512³。交替 local（只同 part）与 global（同物体多 part）注意力，避免小部件在全局网格只有少数 token。
- 21层 DiT，2048 hidden、16 heads、尾6层 MoE 8 experts/top2，global RoPE theta 40000。Flow matching 由噪声到真实 latent 预测速度，训练每 part512 tokens；VAE 解码隐式表面场并恢复 part scale/translation。论文演示改标签 merge/split 并只重采样编辑区，但公开 CLI 未实现该选择性编辑入口。

## 实验与评测及方法对比

PartObjaverse-Tiny 的训练 UID 全排除。GT layout part-level 为 per-part [-1,1] 归一；shape-level 预测布局则整物体归一，分母与几何协议不同。

| 协议 | 方法 | CD | F@.05 | F@.10 |
|---|---|---:|---:|---:|
| GT布局部件 | released X-Part | .114 | .63 | .75 |
| GT布局部件 | 同预算 X-Part | .169 | .55 | .69 |
| GT布局部件 | StructParts | .107 | .67 | .77 |
| 预测布局整体 | released X-Part | .043 | .65 | .83 |
| 预测布局整体 | StructParts | .045 | .63 | .83 |

- matched X-Part 同 Hunyuan 初始化/数据/token预算及768 H200h，92.7 vs137.4 TFLOPs/object（前向+反传）约低32.5%；20k StructParts CD .129，28k matched X-Part .169，40k StructParts .107。不等于推理速度或每指标第一。
- 消融 part CD：双帧 .107、global+part embed .125、global-only .143、local-only .331。表3 全局 CD .008 与表2预测布局 .045 为不同协议。
- scaffold clean/input CD .045/.049，整物 F@.05 都 .63；5%顶点法向扰动下降 .51。GT 分件标签破坏20%使部件 F@.05 .67→.58，但整体几何可隐藏分件错误。
- ABO 200例 CD .021 vs X-Part .023，F@.05=.68，F@.10 .79 vs .80。PartObjaverse-Tiny 六大类 Animals mean CD .095 vs X-Part .040，虽 median 更好仍有长尾。object-level paired bootstrap 10k 对 released X-Part 仅 F@.05 CI 排除0；单训练种子不能说明跨种子稳定。

## 结论

**双坐标读取可改善细节与装配一致性，但依赖 scaffold 精度，并未自动得到可运行物理资产。**

1. 部件局部尺度与全局几何位置同时保留，避免精细部件被压缩。
2. GT 布局与预测布局评测应分开；不是所有整体指标优于 released X-Part。
3. 预训练复用的 matched compute 证据来自同预算 X-Part，不能把 released 模型资源比当实际效率倍数。
4. 需要单独检查输入拓扑、面标签、精化后的分件交叉和真实物性。

## 源码运行时序图

固定 [401c40a](https://github.com/zhao-yiqun/structparts-code/tree/401c40a1d8a435ad24a071b85c14673c2d5f2203) 实际推理入口。

```mermaid
sequenceDiagram
  autonumber
  actor U as infer.py
  participant P as preprocess
  participant M as pipeline.load_models
  participant D as PackedPartDIT
  participant V as VAEDecoder
  U->>P: image + mask + mesh + face labels
  P-->>U: local voxels, bbox, padding, image
  U->>M: strict load DiT, VAE, DINO
  loop 50 Euler iterations
    U->>D: noise latent, time, image features, voxel/bbox
    D->>D: alternate local/global packed attention
    D-->>U: CFG velocity conditional/unconditional
  end
  loop each part
    U->>V: part latent + mask
    V-->>U: implicit surface to mesh
    U->>U: inverse normalization, export GLB
  end
```

## 工程实践与局限

- 输入必须准备同一物体图与 foreground mask，以及 mesh 与对应每面标签。实际 CLI 不自动调用上游生成/分割；不支持 >50 parts。配置1022²图像、1024 voxels/part、64-D latent、50步 Euler、CFG5、decoder512；公开 checkpoint DiT+VAE 共6.530GB（仅文件字节数）且另需 DINOv2-large，不能据此推断8GB卡能够默认推理。
- 配置另启 part embedding；每层按局部/物体边界打包，DINOv2分别下载。逐件解码后恢复输入 scaffold 原坐标，导出每部件 GLB、scene.glb及 result.json。CUDA版本与scikit-image fallback 表面提取可能不同。公开代码无机械结构约束、质量、惯量、关节、摩擦、碰撞或真机效果。
- 公开权重当前 HF API 非 gated/private，README 私有准备文字陈旧；根 Tencent Hunyuan3D2.1 Community License 带地域及用途等条款限制，不是通常 MIT。原文和实际源码均读，19 Python AST/CLI help 通过；无 GPU 权重验证/重训/真机测试。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)：区分视觉几何、可编辑分件与可仿真资产。
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 梳理前景掩码、三维分件输入与下游资产的接口。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：将分件几何视为资产候选，须另行挂接碰撞与关节、验证重置和任务可执行性。
- [DecomVoxel](./paper-decomvoxel.md)：场景级原位分解，非对象内部部件生成。
- [GenSfM](./paper-gensfm.md)：稀疏视角与相机联合恢复，与本文部件生成任务互补。
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)：需要进一步验证碰撞、物性与关节。

## 参考来源

- [论文通读归档](../../sources/papers/structparts-arxiv-2610-21850.md)
- [项目页核对](../../sources/sites/structparts.md)
- [代码与模型核对](../../sources/repos/structparts.md)

## 推荐继续阅读

- [原文 §3–4 与 A.2–A.5](https://arxiv.org/pdf/2610.21850v1) 对照双帧、预算和失败证据。
- [infer.py](https://github.com/zhao-yiqun/structparts-code/blob/401c40a1d8a435ad24a071b85c14673c2d5f2203/infer.py) 查看公开输入契约。

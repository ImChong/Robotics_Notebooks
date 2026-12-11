---
type: entity
project_id: fire3d
tags: [paper, 3d-reconstruction, simulation, real2sim]
status: complete
updated: 2026-12-10
arxiv: "2609.08848"
project: "https://xiahongchi.github.io/Fire3D/"
code: "https://github.com/xiahongchi/Fire3D"
summary: "从单图或普通视频生成可独立编辑的完整带纹理 3D 对象和背景；资产几何与外观不等于已验证的物理模型。"
original: ../../sources/papers/fire3d_arxiv_2609_08848.md
sources:
  - ../../sources/papers/fire3d_arxiv_2609_08848.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ./paper-decomvoxel.md
  - ./paper-neoworld-3.md
code_scope: 公开推理、训练入口与配置、权重和筛选后的推理样例；第三方模型与数据保留各自条款。
---

# FIRE3D: Feed-forward Interactive 3D Scene Reconstruction Within a Minute｜一分钟内前馈重建可交互三维场景

## 一句话定义

FIRE3D 将静态室内场景的单张 RGB 图或普通视频重建为可单独移动和编辑的带纹理前景对象及背景，不要求用户逐个标框或提供掩码。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RGB-D | Red, Green, Blue and Depth | 颜色与深度，用于几何反投影 |
| OBB | Oriented Bounding Box | 可随物体旋转的三维包围盒 |
| HC-VAE | Hierarchical Compression Variational Autoencoder | 批处理用的分层压缩潜表示 |
| PBR | Physically Based Rendering | 用于渲染的材质表征，不是接触物性 |

## 为什么重要

一张完整场景网格通常难以独立搬动物体或替换材质。FIRE3D 输出每个对象的位姿、边界框、独立网格和材质，并生成独立背景，适合快速导入与搭建原型。

## 核心原理与方法

1. Pi3X 从普通 RGB 捕获估计点图和相机位姿；FIRE3D 网络接收的是带位姿的 RGB-D。系统将 DINOv3 特征提升到共享三维点云，预测实例有效性、掩码、OBB 和 6-DoF 位姿。
2. 将实例点云变换到规范坐标系，依次通过稀疏结构、形状、PBR 的流匹配模型补全遮挡部分。HC-VAE 把 TRELLIS.2 的形状和材质潜张量从 `32^3 × 32` 压到 `8^3 × 64`，名义特征容量减少 32 倍（不计稀疏元数据）。
3. 批量解码、网格后处理与 UV／纹理烘焙，再按预测位姿放回场景。固定采样步数不是逐场景优化，也不是单次网络调用。

```mermaid
flowchart LR
  A["单图或视频"] --> B["Pi3X 点图与相机位姿"]
  B --> C["三维特征提升和实例分解"]
  C --> D["规范坐标实例点云"]
  D --> E["结构、形状、材质流匹配"]
  E --> F["网格解码与纹理"]
  F --> G["按位姿组装对象和背景"]
```

## 工程实践

- 优先使用官方冻结协议复核输出：iTHOR／Imaginarium 为带位姿 RGB-D 序列；ScanNet++ 为置信度过滤后的 Pi3 RGB-D 序列；单图样例为已对齐 RGB 和点云。不要把这些样例输入适配器理解成对任意原始视频的一键支持。
- 公开 CLI 可用 `fire3d infer --dataset ithor --scene-id iTHOR_FloorPlan312_physics --gpu 0` 运行已下载样例；只需要纹理网格时可用 `--skip-render`。运行保存解析后的配置和子进程命令。仓库声明发布协议在 96 GB GPU 上验证，与论文的 A100 计时条件不同。
- 原创代码为 MIT，仓库也有训练入口、配方与数据预处理说明。公开数据卡仅覆盖处理后的推理样例，并非完整训练语料；模型与数据卡都标为 `other`，DINOv3、TRELLIS.2、第三方基线及数据依原许可。

```mermaid
sequenceDiagram
  participant U as 调用者
  participant R as fire3d CLI
  participant P as 感知阶段
  participant G as 对象重建阶段
  participant S as 场景与渲染阶段
  U->>R: 选择已下载样例和 GPU
  R->>P: 读取冻结协议与已处理观测
  P-->>R: 输出实例点云与位姿
  R->>G: 批量补全形状与材质
  G-->>R: 返回纹理网格
  R->>S: 组装场景
  opt 未跳过渲染
    S->>S: 采样相机并渲染
  end
  S-->>U: 保存场景结果
```

### 源码运行时序图

官方仓库 `xiahongchi/Fire3D` 提供基准运行与评测脚本 `training/hcvae/evaluate.py`、`eval/rendering/blender_glb_material_policy.py` 与 `baselines/efm3d_shaper/run_scene_pipeline.py`（检出入口符号 `parse_args, material_name_matches, set_material_two_sided`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as training/hcvae/evaluate.py
    participant HARN as eval/rendering/blender_glb_material_policy.py
    participant AGT as baselines/efm3d_shaper/run_scene_pipeline.py
    participant MET as numpy
    RUN->>HARN: Load benchmark manifest and task suite via parse_args
    HARN->>AGT: Dispatch task observation and query material_name_matches
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 实验与评测

- 附录 A 用 60 帧 Pi3X 网络前处理 1.05 秒，加上每实例 4.783 秒的纹理资产路径，得到 12 个实例（含背景）约 58.4 秒；作者另报告 batch 12 直接端到端计时也低于一分钟。项目页的 A100 80 GB 批量规模为 16，不能把规模、计时和公开协议的验证硬件混作一个结果。
- v3 表 4 在 3D-Front 单图留出集、场景对齐条件下，CD 为 11.24 cm、F1 为 0.10、NC 为 0.66；这不是机器人任务成功率。
- §4.4 展示 Franka 在 Isaac Sim／Isaac Lab 中把物体从椅子抓放到桌上，未系统评价物理稳定性或真机迁移。

## 对比

相比把场景直接拟合成全局表面，实例化资产利于编辑和语义接入；相比 [NeoWorld-3](./paper-neoworld-3.md) 的程序化参数与物理检查，FIRE3D 更侧重快速重建几何和外观，不提供关节与物理正确性的同等保证。

## 结论

用它快速取得对象级几何和贴图。若用来训练抓取或验证接触，再单独核对尺度、碰撞代理、质量和摩擦、关节以及任务重置稳定性。

## 局限与风险

静态室内是目标范围；相机位姿、尺度、深度估计和实例检测错误会传递到网格。小目标容易漏检，细枝、锐角等高曲率结构会变平滑。补出的遮挡几何只是模型预测；独立可编辑不等于水密、可重光照、可关节化或接触稳定。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：从视觉资产补齐碰撞、关节和成功判据。
- [视觉三维重建流程](../methods/visual-3d-reconstruction.md)：对照从相机定姿和深度估计到场景与对象表示的完整几何链路。
- [DecomVoxel](./paper-decomvoxel.md)：比较遮挡下基于原位去噪与显式占据证据的对象重建。

## 参考来源

- [v3 全文](https://arxiv.org/html/2609.08848v3) · [论文 PDF](https://arxiv.org/pdf/2609.08848v3) · [官方项目](https://xiahongchi.github.io/Fire3D/)
- [代码和协议](https://github.com/xiahongchi/Fire3D) · [第三方许可](https://github.com/xiahongchi/Fire3D/blob/2368dd2f3909120cf90bbf8a17807abe9c41e600/THIRD_PARTY_NOTICES.md) · [权重卡](https://huggingface.co/hongchi/Fire3D) · [推理数据卡](https://huggingface.co/datasets/hongchi/Fire3D)
- [fire3d_arxiv_2609_08848](../../sources/papers/fire3d_arxiv_2609_08848.md)

## 推荐继续阅读

先从 [Real2Sim 路线的几何与外观重建](../../roadmap/depth-real2sim.md) 选资产生成方案，再按 [机器人仿真三层](../concepts/robot-simulation-three-layers.md) 验收可执行的场景。

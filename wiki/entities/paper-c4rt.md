---
type: entity
project_id: c4rt
tags: [paper, meta, 4d-reconstruction, point-tracking, amodal-completion, diffusion-transformer, flow-matching, computer-vision]
status: complete
updated: 2026-12-25
date: 2026-12-18
arxiv: "2612.29812"
venue: "arXiv preprint"
project: "https://c4rt-project.github.io/"
summary: "用时空生成潜变量、逐像素多交点光线解码和三维运动查询，从 RGB 视频补全物体可见及不可见表面并建立跨帧对应。隐藏区域是推断，不是传感测量；官方模型尚未开放。"
original: ../../sources/papers/c4rt-arxiv-2612-29812.md
sources:
  - ../../sources/papers/c4rt-arxiv-2612-29812.md
  - ../../sources/sites/c4rt-project.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
  - ./paper-world-tracing.md
  - ./paper-d4rt.md
  - ./paper-4danything.md
  - ./paper-moge-4d.md
  - ../../roadmap/depth-real2sim.md
---

# C4RT：完整四维重建与跟踪 / Complete 4D Reconstruction and Tracking, No Surface Left Behind

## 一句话定义

**C4RT** 从单个 RGB 视频的目标区域生成完整三维表面表示，并通过像素光线的多层交点查询，跟踪可见和被遮挡的表面在不同帧中的位置；不可见处是带生成先验的合理猜测，而非直接观察。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| C4RT | Complete 4D Reconstruction and Tracking | 完整四维重建与跟踪 |
| VAE | Variational Autoencoder | 训练时将完整表面点及法线编码为形状潜变量 |
| DiT | Diffusion Transformer | 时空潜变量生成骨干；使用 Flow Matching 训练 |
| CFG | Classifier-Free Guidance | 推理条件引导，作者用 7 |
| CD | Chamfer Distance | 双向最近点距离；时空版本 CD4D、运动版本 CD-M |
| Sim(3) | Similarity Transformation in 3D | 带尺度的三维相似变换，视频评测用首帧 GT 拟合 |
| PCK | Percentage of Correct Keypoints | 在像素容差内正确的二维跟踪比例 |

## 核心信息

| 字段 | 内容 |
| --- | --- |
| 机构 | Meta Reality Labs、马萨诸塞大学阿默斯特分校（UMass Amherst）、西蒙菲莎大学（Simon Fraser University）、克里特理工大学（Technical University of Crete） |
| 作者 | Tuan Duc Ngo 等 12 人，见论文归档 |
| 发表 | 2026-12-18，arXiv v1；未确认会议录用 |
| 输入 | 单个 RGB 视频，物体评测通常已知目标可见掩码并据此裁剪，固定 504×504 输入；内参可给定或估计 |
| 输出 | 每条像素光线的交点数量、深度、法线、三维位置和对应的跨帧位移；可选全局对齐 |
| 开放状态（2026-12-25） | 官网 Code / Model 均 Coming soon；展示站源码公开，模型训练/推理、权重、完整数据集及模型许可未发布 |

## 为什么重要

普通深度图只记录光线上第一个可见表面。物体后方、内部空洞与自遮挡区域不能用一层深度表示；逐帧独立生成又会破坏对应关系。C4RT 让同一像素可以拥有多个有序表面交点，随后将每个交点在时间上输运，使重建和跟踪使用同一几何接口。对于机器人，此表示可为离线物体形状补全、遮挡感知和动态孪生提供候选，但不能直接用作无碰撞保证的抓取控制。

## 流程总览

```mermaid
flowchart TD
    subgraph train["训练阶段"]
      mesh["完整静态或动画网格"]
      surf["表面及法线采样"]
      vae["形状 VAE"]
      labels["多层光线交点及运动标签"]
      mesh --> surf --> vae
      mesh --> labels
    end
    rgb["RGB 视频及目标区域"] --> feat["冻结 MoGe 特征与 RGB patch"]
    feat --> dit["时空 DiT：流匹配采样"]
    vae -.-> dit
    dit --> latent["每帧形状潜变量"]
    latent --> ray["Ray Decoder：交点数、深度、法线"]
    pixels["指定像素及解码分辨率"] --> ray
    labels -.-> ray
    ray --> pts["反投影：可见与推断的隐藏点"]
    latent --> motion["Motion Decoder：源帧及目标帧查询"]
    pts --> motion
    labels -.-> motion
    motion --> tracks["完整表面点及跨帧 3D 对应"]
    tracks --> align["可选外部相机位姿及尺度对齐"]
```

## 训练与推理原理

1. **训练监督：** 约 69 万静态与 4.9 万动画资产，从 Objaverse、TexVerse、ABO、HSSD 等生成。静态资产各渲染 24 个视角；动画用 32 帧、16 台相机。Depth peeling 生成每条光线至多 64 个交点；约 12% 训练光线有超过 5 个交点。完整网格表面采样 51,200 点和法线，最远点采样至 2048 个点，形状 VAE（28.4M encoder）为 DiT 提供潜空间目标，推理不用该 encoder。
2. **时空生成：** 冻结 MoGe ViT-L/14 最后四层视觉特征与 RGB patch 融合；476M DiT（24 block、宽 1024、16 heads）输出每帧 2048×32 潜变量。在固定 Sobol/OT 排序和 3D RoPE 下先单帧空间训练，再增加 16 帧时间注意力，并在低噪声段关闭学习到的高噪声门控。作者用 40 张 H200，形状训练约 2 天、空间 3 天、时间 1.5 天、运动约 2 天；推理使用 50 步 Euler 与 CFG=7。
3. **光线解码（270M）：** 先缓存每帧潜变量的注意力特征。对查询像素预测交点数 k，再把像素 Fourier 编码和第 j 个交点索引送入 cross-attention 和同光线 self-attention；深度采用 4 分量混合分布并选密度最高候选，同时估计法线。利用内参 K 将深度 d 反投影为 x=d K⁻¹[u,v,1]ᵀ。可在任意目标分辨率上查询，原始 RGB 编码并未因此增加观测细节。
4. **运动查询（225M）：** 缓存跨帧潜变量特征，以来源点、来源/目标时间和该交点特征为查询；输出四分量三维位移混合，同一点跨帧共享混合权重并选择最高权重分量。运动为相机坐标差，包含相机运动；可附加旋转头。首帧或其他帧均可为来源，查询隐藏点也依赖生成的几何。
5. **全局场景与遮挡：** 作者用 VGGT-Ω 等外部相机估计，再按可见深度中位数比做尺度对齐并融合背景。场景版单独重训 4096 潜变量/帧（合成 3D-FRONT、SAGE-10k 与多视角伪完整 ScanNet++）。遮挡视频用额外微调交点数头补全首帧轮廓，并与输入可见掩码求并集；不是所有视频均无需分割。

## 源码运行时序图

**不适用（模型未开源）。** 官网静态 JS 仅加载预计算 packs、渲染点云和播放对应轨迹。其代码不含上述模型、采样或解码推理。以上为论文结构图，不冒充源码调用链。

## 评测与任务专用基线对比

| 项目 | 作者结果 | 必须保留的条件 |
| --- | --- | --- |
| 视频几何（Table 2） | CD4D×100：Obj-Anim 2.25、ActionBench 5.01、Motion80 6.08；SS4D 对照 3.80、5.94、6.52 | 32/128/80 个 16 帧 clip；首帧使用 GT Sim(3)，全视频沿用；生成方法 8 个种子择优 |
| 视频对应（Table 3） | CD4D / CD-M：2.24/3.87、4.96/9.20、6.20/12.87；ActionMesh 3.80/7.45、6.62/12.48、6.79/13.90 | 以 CD4D 选八次采样中的一次；非单次无真值部署、不是运动指标独立择优 |
| 实拍可见点跟踪（Table 4、S3） | BADJA / Horse10 / DAVIS-FG 的平均阈值准确率 50.21/55.94/75.37，PCK@4px 54.0/61.3/83.8 | 只对可见帧计分、前景查询；原表 C4RT 裁剪输入、基线全图，统一裁剪后 DAVIS 上专用跟踪仍更强；不能证明真实隐藏表面正确 |
| 实拍人体（Hi4D） | 100 个 16 帧双人 clip，CD3D/4D/M 为 5.19/8.35/17.43；SAM3DBody 的 CD-M 为 16.40 | 参考来自 106 台相机的重建和 SMPL 拟合运动；C4RT 未使用人体模板，单样本 |
| 刚体位姿（HO3D MoSE3） | 54 clip，RRE 13.97°、ADD 2 cm；MoSE3 11.13°、1.57 cm | 单次生成、尺度平移对齐，不保证免标定米制精度 |
| 单图物体（Table 5） | Objaverse1 / Toys4K / GSO / TexVerse CD3D×100：2.08/1.86/2.52/2.44 | ICP 对齐、八选一；可见深度另外 affine 对齐 |
| 场景（Table 6） | 3D-FRONT / SAGE10k / SCRREAM 全表面 CD3D×100：6.8/5.3/5.4 | 场景专门训练；SCRREAM 可见深度 Rel 2.38%，不优于 PointDiT 2.01% |
| 遮挡单图（Table S5） | 三个合成数据 CD3D 3.02/2.58/3.63，无遮挡增强为 5.59/4.87/6.95 | 人工遮挡 15–40%，单次采样、不输入遮挡掩码；对照 LaRI、World Tracing 给 GT amodal 轮廓 |
| 推理（附录 A.4，Table S1） | H200，16 帧潜变量生成 40.3 s；单帧目标像素查询 0.12 s；10k 点查另外 15 帧 1.9 s；全流程约 44 s、峰值 12.4 GiB | ActionBench 一个 clip 五次平均，不是在线控制频率；单图 1.8 s；最长测试 96 帧，使用首帧加 15 帧窗口 |

消融补充：表 7 有序潜变量的联合方案 CD 2.23，无序为 4.05；时间门控将 CD4D/CD-M 从 5.21/10.04 降为 4.96/9.20。表 S8 短训练下生成器 CD 2.67、回归器 3.56；表 S9 单次光线查询快于自回归/SDF 的对照，但使用 GT 编码潜变量，不是整模型耗时。

## 工程实践与关联页面

- [World Tracing](./paper-world-tracing.md) 同样建模像素多层交点，侧重静态单视图；C4RT 将交点扩展到时间对应。
- [D4RT](./paper-d4rt.md) 和 [MoGe-4D](./paper-moge-4d.md) 强调重建与时空查询；C4RT 显式生成最初也完全不可见的表面，增加了歧义和采样成本，而非单纯提升跟踪范围。
- [4DAnything](./paper-4danything.md) 通过统一规范高斯及非刚性形变表达物体，与逐像素多交点的几何表示不同。
- [视觉三维重建](../methods/visual-3d-reconstruction.md) 与 [机器人视觉感知](../methods/robot-visual-perception.md)：保留观测、推断及置信度标记，先用留出多视角/RGB-D 测量验证可见深度、完整形状、尺度和运动，在独立测量下建立碰撞模型。
- [Real2Sim Stage 1](../../roadmap/depth-real2sim.md)：不能把生成表面当接触真值；论文未验证接触、物性、关节轴、惯量、碰撞与闭环成功率，不直接输出可仿真 URDF 或物理网格。
## 局限

- 附录 F 示范了虚构隐藏玩偶尾部、掠射角点云稀疏、户外泛化不佳；当前不支持多视图条件，时间越长 latent 开销越大。分辨率可查询不等于新增事实。

## 结论

C4RT 的关键是把生成式完整表面和像素对齐四维跟踪合成同一可查询表示，适合关注遮挡物体及离线几何估计。现阶段证据来自作者论文与预计算展示；多次采样和真值对齐的基准不是实机零样本保证，官方模型未开放，尚不能独立复现或作为机器人实时闭环控制器。

## 参考来源

- [论文全文与口径归档](../../sources/papers/c4rt-arxiv-2612-29812.md)
- [官网开放状态归档](../../sources/sites/c4rt-project.md)

## 推荐继续阅读

- [CEFFYL](paper-ceffyl.md)：以帧对映射至规范形状实现类别特定的长期点对应。

- [论文 PDF](https://arxiv.org/pdf/2612.29812v1)：§3 与附录 A 为生成及查询架构，表 2–4、S3、S5 对照评测条件，附录 A.4、F 为运行时间、失败及限制。
- [Real2Sim 纵深](../../roadmap/depth-real2sim.md) Stage 1：针对留出观测验收几何、碰撞和物性。

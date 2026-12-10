---
type: entity
project_id: 3dgs-compression-survey
tags: [paper, 3dgs, compression, rendering, uestc, kyung-hee]
status: complete
updated: 2026-12-10
arxiv: "2502.19457"
doi: "10.1109/TCSVT.2026.3676048"
summary: "3DGS 压缩综述按是否建模高斯基元之间的关系区分技术路线，比较码率、画质与渲染开销。"
original: ../../sources/papers/3dgs_compression_survey_2502_19457.md
sources:
  - ../../sources/papers/3dgs_compression_survey_2502_19457.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
  - ./atlas-world-model.md
---

# 3D Gaussian Splatting 压缩综述：方法、趋势与未来方向

**英文：** Compression in 3D Gaussian Splatting: A Survey of Methods, Trends, and Future Directions

## 一句话定义

这篇综述按是否利用高斯基元之间的结构关系，区分两类 3DGS 压缩，帮助读者判断要省的是下载体积、显存，还是每帧的渲染时间。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| 3DGS | 3D Gaussian Splatting | 用带位置、尺度、方向、不透明度和颜色的显式高斯表示场景 |
| SQ | Scalar Quantization | 分别压低属性的表示精度 |
| VQ | Vector Quantization | 用码本索引表示一组属性 |
| LPIPS | Learned Perceptual Image Patch Similarity | 渲染结果与参考图之间的感知差异 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Muhammad Salman Ali、Chaoning Zhang、Marco Cagnazzo、Giuseppe Valenzise、Enzo Tartaglione、Sung-Ho Bae |
| 机构 | 庆熙大学、电子科技大学、巴黎电信学院／巴黎理工学院、帕多瓦大学、法国国家科学研究中心／CentraleSupélec／巴黎萨克雷大学 |
| 版本 | 预印本 arXiv:2502.19457v1；正式刊载 IEEE TCSVT 36(7), 9291–9308 |

## 为什么重要

每个 3DGS 场景往往含大量高斯及色彩系数。缩小码流能省传输，但解码、缓存、上载显存和渲染可能仍是瓶颈。文件只有几 MB 不代表手机能保持高帧率，更不代表几何准确到可作为机器人碰撞体。

## 核心机制

- **非结构化：压缩现有显式参数。** 剪枝减少基元或属性；SQ 用低位宽替代浮点属性，VQ 用共享码本；量化之后可再做熵编码。不同方法组合这些工具，保留对原始渲染器较直接的适配路径。
- **结构化：先改表示，再压缩。** Scaffold-GS 用锚点派生局部高斯；ContextGS 用更粗层级的锚点预测细层编码分布；GaussianForest 在树结构中共享参数；F-3DGS 把参数表分解到更少的基。结构和上下文提高可压缩性，却可能引入依赖顺序、网络求值或访问开销。
- **后续方向。** 作者讨论从 NeRF 借鉴分层、渐进式传输和自适应精度，从点云压缩借鉴空间组织与编码；不能把纯 XYZ 点云的编码效率直接视为高斯属性的效果。

```mermaid
flowchart LR
  Input["已拟合的高斯场景"] --> Prune["剪枝、量化、熵编码"]
  Input --> Structure["锚点、上下文、图树或分解"]
  Prune --> File["压缩文件与必要辅助参数"]
  Structure --> File
  File --> Decode["解码、显存上载及可见基元重建"]
  Decode --> Render["渲染并测文件大小、显存、画质与延迟"]
```

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

固定场景、训练/测试相机切分、分辨率和渲染设备，分别记录压缩文件字节数（含码本或网络权重）、首次可见耗时、峰值显存、稳定后的帧时间和 PSNR/SSIM/LPIPS。移动端优先测实际浏览器或图形后端。若资产要进仿真，再用对齐深度、表面误差或实际碰撞测试单独验收。源码运行时序图：**不适用**（本文是综述，没有自带可运行的统一压缩器）。

## 评测与对比

- 预印本 Table II 在 Mip-NeRF360 汇总 LightGaussian 的 **42 MB / 27.28 dB**，同表 3DGS-30k 为 **734 MB / 27.21 dB**，但 LPIPS 从 0.214 到 0.243（越低越好）。单看 PSNR 会漏掉感知质量取舍。
- Table V 的 Deep Blending 汇总中，ContextGS 低码率与高码率分别为 **3.6 MB / 30.11 dB** 与 **6.6 MB / 30.39 dB**。这说明同一个方法也需报告码率设置，不宜用一个压缩比概括整个算法。
- 与单独发布的压缩器不同，这篇工作提供方法分类和跨来源表格；Fig. 7、10 的渲染 FPS 对照在 A40 上，不能直接外推移动端。表格的 MB 是模型存储口径，不是运行时峰值显存。表与叙述中的个别倍率口径不同，本页只引用明确的表格行，不作榜单排名。

## 结论

**先定位部署瓶颈，再决定压基元、压属性还是换表示。**

1. 若目标是持续帧率，先测剪枝和低开销属性精度；减少字节未必减少屏幕上的片元开销。
2. 若目标是网络体积，试更强的上下文编码，并单独预算首次解码与上载。
3. 若目标是仿真或机器人感知，分别验收观感、几何与物理用途，不用单一渲染指标代替。

## 局限与风险

本文比较并非统一复训，也不包含后续所有格式或工作。不同数据、训练预算、解码器及 GPU 会改变结论；动态场景、分块流式访问与碰撞代理需要另行测量。本次未运行任何压缩实验。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [Atlas 世界模型](./atlas-world-model.md)：作为另一个项目的资产分发与碰撞代理边界，不是本综述的算法。

## 参考来源

- [论文通读与正式刊载记录](../../sources/papers/3dgs_compression_survey_2502_19457.md)

## 推荐继续阅读

- [综述全文](https://arxiv.org/html/2502.19457v1)。
- [LightGaussian 项目](https://lightgaussian.github.io/) 与 [ContextGS 论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5c20ca4b0b20b0bd2f1d839dc605e70f-Abstract.html)：分别看显式场景压缩和结构化上下文，都是独立工作。

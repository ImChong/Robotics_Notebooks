---
type: entity
project_id: remedi
arxiv: "2611.34284"
project: https://costrice.github.io/remedi/
tags: [paper, pku, tencent, nju, pbr, real2sim, material-estimation, inverse-rendering, diffusion]
status: complete
updated: 2027-01-02
authors: [Fan Fei, Xin Huang, Yixin Zhu, Jiawei Lu, Xin Yang, Jinglin Liang, Ruining Tang, Yifei Feng, Boxin Shi, Chunchao Guo]
institutions: [pku, tencent, nju]
summary: "单图估计基础色、粗糙度与金属度；以全金属/全介电两套独立假设和逐像素融合约束材质解释，使重光照更一致。"
original:
  - ../../sources/papers/remedi-arxiv-2611-34284.md
sources:
  - ../../sources/papers/remedi-arxiv-2611-34284.md
  - ../../sources/sites/remedi-project.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
---

# ReMeDi｜金属与介电双假设的单图 PBR 材质估计

## 一句话定义

从单张物体图像生成像素对齐的基础色 C、金属度 M 与粗糙度 R，以两套独立材质假设和同一个 M 融合，避免把为漫反射估计的颜色直接当金属镜面反射颜色使用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ReMeDi | Reparameterization between Metal and Dielectric Hypotheses | 金属/介电双假设重参数化 |
| PBR | Physically Based Rendering | 基于物理的渲染 |
| SVBRDF | Spatially Varying Bidirectional Reflectance Distribution Function | 逐位置反射属性 |
| MR | Metallic–Roughness | 金属度-粗糙度工作流 |
| SG | Specular–Glossiness | 镜面反射-光泽度工作流 |
| DiT | Diffusion Transformer | 条件生成底座 |
| VAE | Variational Autoencoder | 图像与潜空间 token 转换 |
| LoRA | Low-Rank Adaptation | 每分支独立低秩适配 |
| GT | Ground Truth | 评测所用真值 |
| PSNR | Peak Signal-to-Noise Ratio | 重建峰值信噪比 |
| LPIPS | Learned Perceptual Image Patch Similarity | 感知差异，越小越好 |
| RMSE | Root Mean Squared Error | 均方根误差 |
| SSIM | Structural Similarity Index Measure | 结构相似性 |

## 为什么重要

Real2Sim 的外观资产常从照片恢复，而照片已混入入射光和高光。传统 MR 表示在渲染时使用金属度解释基础色，但独立或联合预测的材质图可能语义不一致。在虚拟环境更换灯光时，银色零件可能变得不合理地暗，介电材质则可能出现假金属反光。该方法解决的是视觉材料表示层，而不是动力学材料辨识。

| 项目 | 信息 |
|---|---|
| 机构 | 北京大学、腾讯、南京大学 |
| 论文 | arXiv:2611.34284v1，2026-11-25 |
| 输入 | 单张物体 RGB 图，1024×1024；前景 token 筛选需要物体轮廓 |
| 输出 | 基础色、金属度、粗糙度图；像素对齐，不直接生成 UV、网格或法线 |

## 核心原理

- MR 近似中，漫反射颜色 D=(1−M)C，零角度镜面反射 F0=0.04(1−M)+MC；C 随 M 变化有不同解释。先分别估计全介电假设的 Cd/Rd 与全金属假设的 Cm/Rm，再用 C=(1−M)Cd+M·Cm，R 同理（式3、11）。M=0/1时精确选择分支，中间值按覆盖比例混合。成立前提是两支路确实学到相应假设，而不是已经证明真实材质唯一可辨。
- 训练数据仅提供真实材质的一套 GT，无法直接给同一像素两种反事实。取 GT M<0.2、M>0.8 为对应监督区域；每个 16×16 token 计算目标像素占前景比例 f，权重 clamp((f−0.9)/0.1,0,1)；中间或混杂 token 基本不贡献该分支监督。VAE 16倍下采样、每token64通道。
- 三支路共享冻结 DiT/VAE/VLM 底座，LoRA 各自独立。固定文本提示及输入图像形成条件前缀，介电和金属分支各联合生成两张图，独立金属度分支生成 M。加权流匹配学习噪声到干净潜变量的速度；金属度支路对清晰二值 GT 区域在小噪声时附加二值惩罚，保留中间金属度。
- 单网同时学习两假设可在已监督像素输出同一真值而在其余像素不受约束，并不保证反事实分支分化。分离 LoRA 让每支路仅接受固定材质假设监督；表4/6消融检验这一结构的价值。

## 流程总览

```mermaid
flowchart TD
  I["单张 RGB 与物体前景"] --> E["冻结 VAE 与固定文本条件"]
  E --> GD["介电假设 DiT 与独立 LoRA"]
  E --> GM["金属假设 DiT 与独立 LoRA"]
  E --> MM["金属度 DiT 与独立 LoRA"]
  GD --> CD["Cd 与 Rd"]
  GM --> CM["Cm 与 Rm"]
  MM --> M["逐像素 M"]
  CD --> BL["由 M 分别线性融合基础色与粗糙度"]
  CM --> BL
  M --> BL
  BL --> OUT["C / M / R 材质图"]
  M --> OUT
  OUT --> R["给定法线及光照的新光照渲染"]
```

训练时三支路各自学习，有 GT 金属度区域权重；推理时使用独立预测 M，不读取真值 M。图为论文模块数据流而非公开源码调用链。

## 工程实践

- 约95k训练资产；24张H20；每模块30k迭代；rank64 LoRA，AdamW 学习率5×10⁻⁵、500步 warm-up、序列并行2、二值损失系数0.3。1024分辨率每支路20采样步，单GPU三路合计约60秒，适合离线资产处理，非实时机器人感知。
- 对资产以一致相机、法线、环境贴图及曝光在多灯光方向下验收；固定一种金属度预测做材质消融，区分分类错与基础色/粗糙度不匹配。将材质图映射到三维资产还要另求几何、UV、多视图一致性。
- 最基本的解析边界测试：M=0还原Cd/Rd，M=1还原Cm/Rm，M=0.25 时两端按0.75:0.25混合；训练权重 f=0.9 为0、f=0.95 为0.5、f=1 为1。公式可独立验证，但不能替代网络训练。
- **源码运行时序图：不适用**。截至2027-01-02官网未列训练/推理代码、权重或数据集下载，未获得可执行实现。

## 实验与评测

SynTest 365个 Objaverse-XL 筛选物体（365+49重复ID从训练剔除），每对象一视角；作者按前景掩码逐图计算后等权宏平均。重光照共同使用单视图渲染器、GT法线和同一环境光两轴各36步，共72帧/对象；参考是GT材质渲染不是原始照片。WildTest 无GT，仅定性，共用估计法线。

| 指标（总体，表3） | SuperMat | ReMeDi |
|---|---:|---:|
| 基础色 PSNR (dB) | 18.47 | 21.33 |
| 基础色 LPIPS | 0.094 | 0.039 |
| 金属度 RMSE | 0.266 | 0.197 |
| 金属度准确率 | 84.7% | 91.3% |
| 粗糙度 RMSE | 0.191 | 0.170 |
| 重光照 PSNR (dB) | 19.60 | 22.34 |
| 重光照 LPIPS | 0.065 | 0.031 |

- 总体基础色/重光照 PSNR +2.86/+2.74 dB；金属度/粗糙度 RMSE 按表下降25.94%/10.99%（主文分别称25.9%/10.5%，后者无法由表格舍入值精确复原）。LPIPS按舍入值下降58.51%，主文称57.6%，精确原始值未公开；勿混同。
- 附录A比主文更细：80张无金属、99张金属占比<1%，主文称80张<1%；93张至少一半为金属。两处轻微口径差异保留。中间GT金属度不参与分类准确率。
- 表5金属区分类准确率 ReMeDi 79.1%，SuperMat 82.2%，Marigold-IID 93.6%；后者介电区仅17.7%，ReMeDi 97.2%。总体领先并非每个子集领先。
- 表4/6在512分辨率、10k迭代、4倍batch运行。固定 M 的 B（金属度条件化）、C（单网两假设）、D（双网络）中，D 对 C 的金属区基础色 PSNR +1.03 dB、重光照 +1.58 dB；D的金属区优势较明确，介电区部分指标不优于 A/B。

## 与其他工作对比

SuperMat 使用单步512分辨率，RGB↔X、IDArb、Marigold-IID、DiffusionRenderer 都用各自公开权重与默认推理设置，输出上采样为1024统一评测。ReMeDi 使用3×20采样步，质量比较并非等算力/等分辨率；并行三分支的理论吞吐优势须以真实计时核验。

## 结论

**真正有价值的是把材质类别的解释约束编码进输出结构，而不只是再增加一个预测头。**

1. 用固定金属度条件和独立分支消融区分金属度误判及颜色解释误差。
2. 用多光照留出验证材质，不能只看输入图重建相似度。
3. 对金属/介电子集分层报告误差；总体结果不证明每类都领先。
4. 适合离线 Real2Sim 外观候选，必须另验尺度、碰撞、关节、摩擦与质量。

## 局限与风险

单图反问题仍多解；预测金属度错时，融合只会给错材质配上一致的外观。评测渲染按像素独立计算，无投影阴影或相互反射，GT法线条件不能外推真实场景几何；三分支算力高，未公开模型、训练清单或基准完整数据。论文结果为作者报告，未独立复现网络、真实物体反射测量或机器人策略迁移。PBR 粗糙度是光学微表面参数，不能直接赋值为接触摩擦系数。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)：补光学材质层而非几何估计。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：视觉候选与物理交互分离。
- [Real2Sim 纵深路线 Stage 1](../../roadmap/depth-real2sim.md)：几何与外观重建。

## 参考来源

- [论文全文与附录核对](../../sources/papers/remedi-arxiv-2611-34284.md)
- [项目页与开放状态](../../sources/sites/remedi-project.md)

## 推荐继续阅读

- [作者的重光照交互对照](https://costrice.github.io/remedi/)
- [完整论文附录](https://arxiv.org/html/2611.34284v1)

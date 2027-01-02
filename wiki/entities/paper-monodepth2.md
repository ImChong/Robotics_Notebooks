---
type: entity
project_id: monodepth2
arxiv: "1806.01260"
project: https://github.com/nianticlabs/monodepth2
code: https://github.com/nianticlabs/monodepth2
tags: [3d-vision, point-cloud, depth-estimation, autonomous-perception]
status: complete
updated: 2027-01-02
sources:
  - ../../sources/papers/vision3d_monodepth2_primary_paper_20261108.md
  - ../../sources/repos/vision3d_monodepth2_20261108.md
original:
  - ../../sources/papers/vision3d_monodepth2_primary_paper_20261108.md
  - ../../sources/repos/vision3d_monodepth2_20261108.md
summary: "Monodepth2 以逐像素最小重投影、自动静止像素掩码和多尺度全分辨率损失改进单目视频自监督深度估计。"
authors:
  - "Clément Godard"
  - "Oisin Mac Aodha"
  - "Michael Firman"
  - "Gabriel Brostow"
institutions: [ucl, caltech]
---

# Monodepth2 / Digging Into Self-Supervised Monocular Depth Estimation

> 署名核对（2027-01-02）：[arXiv:1806.01260v4 作者元数据](https://arxiv.org/abs/1806.01260v4)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:1806.01260v4 同版本原文署名区](https://arxiv.org/html/1806.01260v4)，核对论文标题；明确匹配的已注册机构：UCL、Caltech。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

Monodepth2 以逐像素最小重投影、自动静止像素掩码和多尺度全分辨率损失改进单目视频自监督深度估计。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CNN | Convolutional Neural Network | 卷积特征学习网络 |
| 3D | Three Dimensional | 三维空间中的数据表示 |
| IoU | Intersection over Union | 空间候选/标注框重叠程度 |
| SSIM | Structural Similarity Index Measure | 光度损失中的结构相似性 |

## 为什么重要

Monodepth2 以逐像素最小重投影、自动静止像素掩码和多尺度全分辨率损失改进单目视频自监督深度估计。 对机器人视觉、点云感知和三维重建的意义在于清楚分离**测量数据、几何特征、网络预测与评价协议**；跨方法比较必须使用同类实验输入和指标。

## 核心原理与方法

DepthNet 用 ResNet18 encoder-decoder 预测目标帧逆深度；PoseNet 由两帧 RGB 预测 SE(3) 相对位姿。相机 K 与预测深度构建目标到来源帧的 warp，使用 L1+SSIM 光度误差。min reprojection 对每像素选最适合的来源帧，缓解遮挡；auto-masking 拒绝相机不运动或违反运动假设的像素；full-res multi-scale 让不同尺度视差在原图分辨率比较重投影误差。边缘平滑避免无纹理区域无约束发散。

## 流程总览（原论文方法）

```mermaid
flowchart TD
 I["目标帧和相邻来源帧"] --> D["DepthNet 预测逆深度"]
 I --> P["PoseNet 预测相对位姿"]
 D --> W["反投影和双线性投影采样"]
 P --> W
 W --> M["逐像素最小重投影损失"]
 I --> A["auto-mask 过滤静止像素"]
 M --> L["全分辨率多尺度损失"]
 A --> L
 D --> S["边缘感知平滑"]
 S --> L
 L --> O["联合训练深度与位姿"]
```

## 源码运行时序图

**实际检查的入口：** train.py → Trainer(opts).train() → trainer.Trainer.run_epoch/process_batch → networks.DepthDecoder/pose → generate_images_pred → compute_losses → Adam step；evaluate_depth.py 和 test_simple.py 是评估、推理单独入口。。以下 Mermaid 对照作者仓库与运行模块，未宣称 GPU 运行成功。

```mermaid
sequenceDiagram
 participant CLI as train.py
 participant T as trainer.Trainer
 participant D as DepthDecoder
 participant P as PoseEncoder-Decoder
 participant W as BackprojectDepth-Project3D
 participant UPDATE as Adam
 CLI->>T: Trainer(opts).train()
 loop 每个 batch
  T->>D: process_batch 预测 disparity
  T->>P: predict_poses
  T->>W: generate_images_pred
  W-->>T: warped source RGB
  T->>T: compute_losses
  T->>UPDATE: loss.backward 与 step
 end
```

## 实验与评测

arXiv v4 Table2 KITTI Eigen，640×192、仅单目视频 M：AbsRel 0.115、δ1 0.877；baseline（无三项改进）AbsRel 0.140、δ1 0.852。训练 20 epochs / ResNet18。单目评测按图 median scaling，非直接公制深度。反射、颜色饱和和边界模糊有论文 Fig8 明确失败示例。

## 与其他工作对比

Monodepth2 沿用 SfMLearner 的「深度 + 位姿 + 可微重投影」自监督框架，改动集中在损失如何处理遮挡、静止像素和多尺度伪影；下表数字均为各论文自报，设置不同处已注明。

| 对照 | 差异 | 论文结果/说明 |
|---|---|---|
| [SfMLearner](./paper-sfmlearner-zhou.md)（Zhou 2017） | SfMLearner 把各来源帧的重投影误差累加并学 explainability mask 降权遮挡/动态像素；Monodepth2 改为逐像素取**最小**重投影误差、用无需学习的 auto-mask 剔除静止像素，并在原图分辨率计算多尺度损失；光度项从 L1 加上 SSIM | SfMLearner 论文 Table1：KITTI-only AbsRel 0.208（416×128 输入）；Monodepth2 论文 Table2：仅单目 M AbsRel 0.115（640×192）。两者分辨率与骨干不同，差值不能全部归因于三项损失改动 |
| 本文 baseline（去掉三项改进） | 同骨干、同分辨率，只去掉 min reprojection、auto-mask、full-res multi-scale | 论文 Table2：AbsRel 0.140 → 0.115、δ1 0.852 → 0.877，这是同条件下三项改动的合计贡献 |
| [FeatDepth](./paper-featdepth.md) | 以 Monodepth2 为常用基线，在其光度重投影之外增加特征空间几何监督 | 见 FeatDepth 页的对比表；Monodepth2 在那里作为被比较的基线出现 |

## 结论

**Monodepth2 的价值在于明确的数据流与约束设计，而不是无条件提高所有场景的性能。**

1. 首先理解核心模块与原论文优化目标；
2. 比较结果时保留数据集、val/test、分辨率、是否带额外监督等条件；
3. 迁移到机器人平台应重新测量延迟、显存与传感器标定；
4. 原论文报告的结果不等于这里已独立复现。

## 工程实践

- 官方实现：[Monodepth2](https://github.com/nianticlabs/monodepth2)。
- 训练/评测时遵循作者 README，核对依赖版本、数据路径、模型配置和 checkpoint。
- 生产/机器人部署前需要验证误差/延时/坐标系，而不是直接套用论文训练超参数。

## 局限与风险

方法依赖图像亮度一致性和近似刚体场景假设；动态/反射或无纹理区域可能失效。单目视频训练的尺度无法凭网络自行获得米制真值。作者仓库训练环境为旧版 PyTorch，未在本次复现。

## 关联页面

- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — ①传感与标定层：只有单目 RGB 时用自监督深度补出相对深度（尺度需另行对齐），再供 ③层 2D→3D 提升
- [SfMLearner（自监督单目深度与位姿的早期工作）](./paper-sfmlearner-zhou.md)

- [OpenPCDet](./openpcdet.md)
- [FeatDepth](./paper-featdepth.md)
- [COLMAP](./colmap.md)
- [Visual 3D Reconstruction · 视觉三维重建流程](../methods/visual-3d-reconstruction.md)：Monodepth2 通过单目视频帧间可微重投影联合恢复场景逆深度与相机相对位姿，为视觉三维重建提供基础深度估计。
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：其自监督单目深度估计与静止像素掩码机制常作为机器人视觉感知与自主导航管线的几何感知基线。

## 参考来源

- [作者原论文全文归档](../../sources/papers/vision3d_monodepth2_primary_paper_20261108.md)
- [作者官方源码归档](../../sources/repos/vision3d_monodepth2_20261108.md)
- [arXiv 原始全文](https://arxiv.org/html/1806.01260)
- [作者代码](https://github.com/nianticlabs/monodepth2)

## 推荐继续阅读

- [完整原论文及引用](https://arxiv.org/html/1806.01260)

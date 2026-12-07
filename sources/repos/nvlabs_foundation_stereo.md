# NVlabs/FoundationStereo

> 来源归档

- **标题：** FoundationStereo — Zero-Shot Stereo Matching
- **类型：** repo
- **组织：** NVIDIA（NVlabs）
- **代码：** <https://github.com/NVlabs/FoundationStereo>
- **论文：** <https://arxiv.org/abs/2501.09898>（v4 PDF: <https://arxiv.org/pdf/2501.09898>，CVPR 2025 Oral / Best Paper Nomination）
- **项目页：** <https://nvlabs.github.io/FoundationStereo/>
- **会议：** CVPR 2025
- **入库日期：** 2026-09-09
- **核对范围：** 核对 `NVlabs/FoundationStereo@6e88068` 官方 `readme.md`、`scripts/run_demo.py`、`core/foundation_stereo.py`、`core/extractor.py`、`core/geometry.py`、`core/update.py`；并通读主论文 `arXiv:2501.09898v4` PDF 提取全文（Abstract、§1–§5 及 Supplementary §6–§12 含 FSD 数据生成与多分辨率消融）。未下载权重或本地运行推理。
- **通读：** 已完成
- **一句话说明：** 零样本立体匹配基础模型；NuRec / Real2Sim / 人形感知等机器人栈常见深度上游；NBS 对照基线之一。
- **沉淀到 wiki：** [`wiki/methods/stereo-matching-foundation-models.md`](../../wiki/methods/stereo-matching-foundation-models.md)

## 论文与源码核对要点

- **骨干与 STA（`core/extractor.py`）：** `Feature` 将 **EdgeNeXt-S** 金字塔 1/4 尺度特征与冻结 **DepthAnythingV2**（输出层前经 4×4 stride-4 缩放适配至 1/4 尺度）特征拼接，通过 Side-Tuning Adapter（方案 c，Middlebury BP-2 从仅 CNN 2.48 降至 1.97）保留互联网尺度单目先验；`ContextNetDino` 同步提供 1/4、1/8、1/16 多尺度上下文给 GRU。
- **AHCF 与迭代细化（`core/foundation_stereo.py` / `core/geometry.py` / `core/update.py`）：** 构建 GWC（`G=8`）+ 12 通道投影 Concat 混合代价体；经 `hourglass`（`Conv3dNormActReduced` 3D 轴平面卷积 APC `(3,3,1)+(1,1,17)`，并联 4 层 FlashAttention `CostVolumeDisparityAttention` 即 DT）滤波得初始视差；随后经 3 级 `SelectiveConvGRU`（`valid_iters=32`）与 `context_upsample` 上采样输出。
- **FSD 数据集与自策展（§3.5 & §11）：** NVIDIA Omniverse RTX 路径追踪渲染 1M（1000K）1280×720 合成双目对（含随机基线/内参、反光/半透与混沌/物理落地布局），并用 2 轮 BP-2 > 60% 自动淘汰歧义样本（Middlebury BP-2 从 1.27 降至 1.15）。
- **推理入口与局限（§5 & `readme.md`）：** 官方入口 `scripts/run_demo.py`；支持 `make_onnx.py` + `run_demo_tensorrt.py`（RTX 3090 TensorRT FP16 约 6× 加速）及后续实时版 Fast-FoundationStereo。论文原版（A100 375×1242 约 0.7s）显存与时延较高，FSD 中完全透明物体仍有限。

## 开源边界

| 项 | 结论 |
|----|------|
| **状态** | **已开源** |
| **用途** | 双目深度估计、3D 重建上游；与 cuSFM / nvblox 等组合 |

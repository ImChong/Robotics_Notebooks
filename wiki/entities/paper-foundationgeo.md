---
type: entity
project_id: foundationgeo
tags: [paper, hku, monocular-depth, metric-geometry, point-map, camera-intrinsics, dinov3, real2sim]
status: complete
updated: 2026-12-09
arxiv: "2607.11588"
venue: "ECCV 2026"
project: https://mx-liu6.github.io/FoundationGeo-web/
code: https://github.com/mx-liu6/FoundationGeo
weights: https://huggingface.co/mxliu-hku/FoundationGeo-1.1
summary: "FoundationGeo 从单张 RGB 预测米制点图：先训练 DINOv3 相对几何基座，再学习逐像素尺度与射线方向修正；通过多焦距合成数据缓解镜头分布偏移。"
original:
  - ../../sources/papers/foundationgeo_arxiv_2607_11588.md
  - ../../sources/repos/foundationgeo.md
sources:
  - ../../sources/papers/foundationgeo_arxiv_2607_11588.md
  - ../../sources/repos/foundationgeo.md
  - ../../sources/sites/foundationgeo-project.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
  - ./paper-moge-4d.md
  - ./paper-rcl-2508-10104-dinov3.md
  - ../../roadmap/depth-real2sim.md
---

# FoundationGeo: Learning Spatial Pixel-Wise Fields for Monocular Metric Geometry / 单目米制几何的空间像素级场学习

## 一句话定义

从单张 RGB 图像恢复稠密米制点图，分别校正「沿哪条射线」和「沿射线多远」，而不是给整图只乘一个尺度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ViT | Vision Transformer | 由 DINOv3 初始化的图像骨干 |
| AbsRel | Absolute Relative Error | 有效像素绝对深度误差除以真值深度后求均值 |
| FoV | Field of View | 实现可用已知水平视场角，默认从点图恢复 |
| FGD | FoundationGeo Dataset | 补足焦距覆盖的 Blender 渲染数据 |
| SfM | Structure from Motion | 训练监督来源之一 |

## 为什么重要

抓取前估计桌面和物体距离时，「边缘锐利」与「距离读数正确」是两件事。单目 RGB 没有唯一物理尺度，模型依靠数据中的相机和场景先验。论文把相对形状、绝对尺度、射线角误差和相机覆盖作为不同问题检查。

| 字段 | 核对结果 |
|---|---|
| 机构 | 香港大学；滴滴出行 Voyager Research |
| 发表 | ECCV 2026，353–371 页，海报条目 3189；arXiv 2607.11588v3 含补充材料 |

## 核心原理

1. **学形状。** DINOv3 初始化的 ViT 与上采样卷积头输出仿射不变点图和可靠性掩码。约 1,020 万样本提供跨域监督；全局对齐保布局，多尺度局部邻域与可用的法线/边缘标签保细节。
2. **修方向，再校尺度。** 逐点拆为欧氏距离与单位射线。射线头在切平面预测两维有界偏移，归一化后恢复原距离；尺度头预测正的逐像素倍率，乘到修正后的点图。真值点沿修正射线的最小二乘投影用于尺度监督，对数尺度损失与射线损失分别约束两个头。
3. **补缺少的光学条件。** Stage II 并用米制和相对几何监督，用 Blender 控制焦距并保持精确几何标签。对照固定使用同样场景与轨迹，不能把增益解释成「只要增加合成样本就行」。

```mermaid
flowchart LR
    rgb["单张 RGB"] --> enc["DINOv3 初始化 ViT + 多尺度解码"]
    enc --> rel["相对点图 + 可靠性掩码"]
    enc --> ray["射线方向修正场"]
    enc --> scale["逐像素正尺度场"]
    rel --> refine["切平面修正并保留原欧氏距离"]
    ray --> refine
    refine --> metric["米制点图"]
    scale --> metric
    metric --> depth["深度与表面几何"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant E as eval_baseline.py
    participant B as Baseline.load
    participant M as model/v1.py
    participant D as EvalDataLoaderPipeline
    participant K as compute_metrics
    E->>B: 解析本地或 HF 权重与 v1 参数
    B->>M: from_pretrained 读配置和 state dict
    loop 每个数据集的每张图
        E->>D: get 读取 RGB、真值与有效区域
        E->>B: infer_for_evaluation 默认不传真值内参
        B->>M: infer，apply_mask=False
        M->>M: forward 融合特征，调整射线并生成尺度场
        M->>M: 恢复焦距与深度偏移，缩放米制点图
        M-->>B: 米制点、Z 深度、掩码和相对结果
        B-->>E: 统一输出字段
        E->>K: 用真值有效区域分别算米制和对齐误差
    end
    E->>E: 写逐数据集与总体 JSON
```

对齐 [固定源码](../../sources/repos/foundationgeo.md) 的评测路径：`--oracle` 才传真值内参，wrapper 将它转换为水平 FoV。推理深度是相机系点的 Z 分量，不是射线欧氏长度。

## 工程实践

- **选对权重。** Stage I Base 仅相对几何；Stage II 才输出有米制先验的点。建议分存预测内参、几何、有效掩码；在部署相机和裁剪分辨率下，用已知尺寸或深度传感器验证，再引入手眼标定和机器人坐标系。
- **复现先钉配置。** 作者发布 MIT 训推和评测代码、v1/v1.1 权重入口。仓库不附全部原始训练数据；当前评测 adapter 未把 `--resolution_level` 传给模型，默认走 9。比较不同 token 数使用显式 `--num_tokens` 并回查实际配置。
- **看清尺度对齐。** 报绝对米制指标时不做拟合真值后的缩放或平移。原有 eval 会分别输出米制与 affine-aligned 项，不可取更好看的字段代替。

## 评测对比与局限

| 原文口径 | 结果与边界 |
|---|---|
| 表 2：七个零样本米制数据集 | 对比 MoGe-2，平均 AbsRel **15.7% → 14.8%**，δ₁ **76.8% → 80.8%**（+4.0 个百分点）。不是每个数据集都领先，例如 NYUv2、ETH3D。 |
| 表 5：多焦距渲染消融 | 相对不加 FGD，DIODE δ₁ **55.2% → 69.7%**。固定焦距亦改善部分数据集，但七集平均不如不加 FGD，不能把所有改进都归因于合成规模。 |
| 表 6：射线误差 | 四个数据集平均角误差 **2.889° → 2.355°**。角度更准不等于每项深度指标都提升。 |

- **外推有限。** 焦距覆盖不等于任意相机模型；主点、畸变、纵横比、传感器尺度和极端外观仍可改变误差。训练中的七个渲染场景也不代表任意工位。
- **不是端到端操作验证。** 单帧可见表面点图不是多帧一致性、碰撞网格、不可见表面或动作成功率的证据。

## 结论

FoundationGeo 最有用的区分是把方向错与距离错拆开，再用有对照的焦距数据弥补相机覆盖。

- 相对点图和米制点图分别验收；先查近距离尺度，再查边缘和方向。
- 同一参考基准保留 v1 与 v1.1 的版本、crop 和真假内参口径。
- 单帧米制几何作为 Real2Sim 上游先验；尺度、配准和碰撞仍由下游验证。

## 关联页面

- [视觉三维重建流程](../methods/visual-3d-reconstruction.md)：把单目米制点图作为几何输入；跨帧对齐和融合仍属于下游流程。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：把相机坐标下的点图接入机器人时，仍需核对相机到任务坐标系的变换、时间戳和有效性。
- [MoGe-4D](./paper-moge-4d.md)：从单帧米制几何拓展到视频中的几何与运动，不使用同一评测口径。
- [DINOv3](./paper-rcl-2508-10104-dinov3.md)：稠密视觉特征骨干来源。
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)：场景几何和资产验收的不同位置。

## 参考来源

- [ECCV 论文与 arXiv v3 全文归档](../../sources/papers/foundationgeo_arxiv_2607_11588.md)
- [固定源码、训练及评测入口](../../sources/repos/foundationgeo.md)
- [作者项目页及会议展示](../../sources/sites/foundationgeo-project.md)

## 推荐继续阅读

- [论文 v3 的空间场与数据设计](https://arxiv.org/html/2607.11588v3)
- [官方推理、训练及评测说明](https://github.com/mx-liu6/FoundationGeo)

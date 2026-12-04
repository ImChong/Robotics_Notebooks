---
type: entity
project_id: world-tracing
arxiv: "2606.13652"
project: https://haoz19.github.io/world-tracing-page/
code: https://github.com/haoz19/world-tracing
status: complete
date: 2026-06-11
updated: 2026-12-04
tags: [paper, uiuc, 3d-reconstruction, point-cloud, flow-matching, real2sim]
summary: "为每个输入像素预测从可见面到遮挡面的多层相机坐标点图；遮挡部分是生成估计，不是传感器测量。"
original:
  - ../../sources/papers/world_tracing_arxiv_2606_13652.md
sources:
  - ../../sources/papers/world_tracing_arxiv_2606_13652.md
  - ../../sources/sites/world-tracing.md
  - ../../sources/repos/world-tracing.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
  - ./paper-moge-4d.md
  - ./paper-simsure.md
  - ../../roadmap/depth-real2sim.md
---

# World Tracing：从单视图生成像素对齐的多层几何 | World Tracing: Generative Pixel-Aligned Geometry Beyond the Visible

## 一句话定义

World Tracing 用单张 RGB/RGBA 图像或短视频推断相机坐标点图：每条像素射线最前层对应可见面，后几层生成被遮挡的表面。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| WT-DiT | World Tracing Diffusion Transformer | 条件去噪器，在像素网格上生成多层 XYZ |
| ODE | Ordinary Differential Equation | 推理时积分流方程，将噪声更新为点图 |
| CD | Chamfer Distance | 衡量预测表面与参考表面间的邻近误差 |
| RGBA | Red, Green, Blue, Alpha | Alpha 标记有效输入区域，例如物体前景或去天空的场景 |

## 为什么重要

深度图只记第一个表面；在物体移除、绕看或拟合遮挡背景时，背后的几何仍然缺失。直接生成网格又可能丢掉原图像素对应。World Tracing 让补出的结构和可见点使用同一个像素网格，适合当作下游三维处理的初值，而非替代测量。

## 核心信息

| 项 | 内容 |
| --- | --- |
| 机构 | World Labs、伊利诺伊大学厄巴纳-香槟分校 |
| 论文 | arXiv 2606.13652v1；作者项目页标注 NeurIPS 2026 Spotlight |
| 发布 | 可读取推理代码；官方检查点需申请，仓库与所核模型卡为 CC BY-NC-ND 4.0 |

## 核心机制

1. **多层射线监督。** 用带已知相机的 3D 资产渲染和深度剥离，按前后顺序得到六层相机坐标 XYZ。不足六个交点时复制前一有效点，避免额外预测深层可见性；训练也以软惩罚约束深度顺序。
2. **在坐标上做流匹配。** 冻结的 MoGe ViT-L 输出图像特征，与同位置各层的噪声几何拼接。WT-DiT 在层内、同射线和全局分别交互，视频变体另加时间注意力。训练先区分可见层与遮挡层的噪声分布，再使用混合分布；论文默认 20 步采样。
3. **不同模型同一表示。** WT-O、WT-S、WT-D 是同一家族的物体、场景和动态变体，并非图像与视频共享一份权重。可由首层点图拟合针孔内参；自洽内参不代表经过标定，也不证明绝对米制尺度。

```mermaid
flowchart LR
    A["训练：资产渲染与深度剥离"] --> B["六层 XYZ，重复缺失交点"]
    B --> C["坐标流匹配与混合噪声训练"]
    D["推理：图像或视频帧"] --> E["冻结 MoGe 提取像素特征"]
    C --> F["WT-DiT 迭代去噪"]
    E --> F
    G["初始多层 XYZ 噪声"] --> F
    F --> H["L0 可见表面与 L1–L5 遮挡假设"]
    H --> I["内参拟合、点云可视化或下游网格"]
```

## 实验与评测

| 论文位置 | 作者报告 | 不应外推到 |
| --- | --- | --- |
| 表 1 物体 | WT-O 的可见层 AbsRel 0.0079（MoGe-2 0.0141）；完整点云 F@0.05 0.898，TRELLIS.2 网格 0.598 | 可见深度先做尺度和平移对齐；全几何 100 样本对随机方法取 8 个种子最佳，且输出形态不同 |
| 表 2 场景 | 留出 50 帧 3D-FRONT，WT-S 全层 F@0.05 0.8951，LaRI-scene 0.6671 | 尺度和平移对齐后的几何，不是世界坐标精度 |
| 表 3 动态 | 三组平均 CD-L2 0.0105，对照 ActionMesh 0.0162；单看 ActionBench 则为 0.0291 对 0.0243 | 不等于每组领先、跨片段身份稳定或真人物跟踪 |
| 附录 E.3 真场景 | NYU Depth V2 中 WT-S（混入 RGB-D、50 步）AbsRel 0.0374，Pi3X 0.0341 | 仅可见首层且对齐，不是隐藏面的真实验证 |

## 对比

MoGe-4D 重点是随时间查询同一个来源点并估计相机与运动；World Tracing 优先回答同一射线上还有哪些遮挡面。论文里与 TRELLIS.2 的组合是用点图替换第一阶段几何先验，沿用后续纹理网格生成器，不代表原生点图等于闭合网格。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 用户
    participant CLI as examples/infer_rgba.py
    participant CK as wt/checkpoint.py
    participant IO as wt/data.py
    participant INF as wt/inference.py
    participant K as wt/intrinsics.py
    participant V as wt/viz.py
    U->>CLI: 输入 RGB 或 RGBA 与配置
    CLI->>CK: build_model_and_load_ckpt
    CK-->>CLI: 模型和采样配置
    CLI->>IO: load_rgba_image 和 preprocess_rgba_for_model
    IO-->>CLI: RGB、mask 与初始内参
    loop 每个选定随机种子
        CLI->>INF: inference_diffusion
        INF-->>CLI: 多层 XYZ 与有效掩码
    end
    CLI->>K: 用首个样本的 L0 求解内参
    CLI->>V: 按样本记录点云并 save_rrd
    V-->>U: Rerun 记录文件
```

## 工程实践

- **12 月发布区别于论文实验。** 新默认物体 `r107`（504×504、相对尺度），新默认动态 `r91b`（504×504、24 帧）；默认场景 `r69l` 仍为 840×840，复核论文表 2 则选 `r69e`。四个固定权重快照均需申请访问。没有运行模型或 3D-FRONT 基准；仅在 CPU 验证了上游内参拟合。
- **长视频是拼接。** `examples/infer_long_video.py` 用重叠 24 帧窗口（默认步长 16），按全局帧共享初始噪声，选择靠窗口中心的预测，并用重叠首层对齐相对尺度，按需统一投影内参，可导出 Rerun 与几何 NPZ。它不估计跨窗口物体身份，也不是全局相机位姿优化。
- **仿真用法。** 把可见层和生成层分开保存。有接触风险的背面、把手、厚度或间隙，用补拍、深度传感器或 CAD 校对，再单独验收碰撞体、尺度、关节和物性。

## 局限与风险

遮挡层是模型的条件猜测，无法从单一图像保证真实内部结构。六层难覆盖密孔或多重遮挡，反光和无纹理面仍会出错。推理需迭代，作者没有给出通用实时保证。代码为推理发布；未核实完整训练代码和训练语料，新的新视角视频渲染代码仍标记待发布。

## 结论

适合在保留二维对应的前提下，用多层点图提出遮挡处的几何假设。

- 做计量时用传感器或标尺校准首层尺度，不使用生成层作真值。
- 做新视角或编辑时保留点图、掩码、尺度与推理种子，单独核对被揭露区域。
- 做 Real2Sim 时把生成表面当作待验证的资产草案。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)：多视图实测与单视图生成互补。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：区分视觉几何和物理交付。
- [MoGe-4D](paper-moge-4d.md)：关注相机位姿和跨时刻三维轨迹。
- [SimSure](paper-simsure.md)：提供独立的资产行为验收参照，不是本文组件。

## 参考来源

- [论文全文与附录归档](../../sources/papers/world_tracing_arxiv_2606_13652.md)
- [项目页与发布边界](../../sources/sites/world-tracing.md)
- [官方源码与权重核验](../../sources/repos/world-tracing.md)

## 推荐继续阅读

- [作者项目页](https://haoz19.github.io/world-tracing-page/)：对照物体、场景与动态点图，区分点图与下游纹理网格。

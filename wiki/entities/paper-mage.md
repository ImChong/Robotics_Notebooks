---
type: entity
project_id: mage-metric-agentic-geometry-estimation
arxiv: "2612.17342"
project: https://www.guangzhaohe.com/mage/
institution: Google DeepMind; Cornell University
tags: [paper, computer-vision, depth-estimation, 3d-reconstruction, spatial-perception]
status: complete
updated: 2026-12-21
summary: "MAGE 用智能体从公开视频中寻找天然标尺、推断米制尺度并筛选伪标签，再把尺度估计迁移到不联网的单图前馈模型。"
original: ../../sources/papers/mage-arxiv-2612-17342.md
sources:
  - ../../sources/papers/mage-arxiv-2612-17342.md
related:
  - ./paper-spatial-coding-first-exam.md
  - ../methods/robot-visual-perception.md
  - ../methods/robot-simulation-scene-generation.md
  - paper-archeone-3d.md
---

# MAGE：用天然标尺估计米制度量几何 / Metric Agentic Geometry Estimation using Accidental Rulers

## 一句话定义

把画面里的道路标志、电器等当成“天然标尺”，用可查的实体尺寸为相对三维几何定标，再用筛出的伪标签训练只吃一张 RGB 图的米制深度模型。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MAGE | Metric Agentic Geometry Estimation | 天然标尺数据引擎及其单图尺度模型 |
| MAP | Maximum A Posteriori | 结合不同标尺的尺寸证据，求最可能的全局尺度 |
| VLM | Vision-Language Model | 识别标尺、选测量端点并检索尺寸证据 |
| RANSAC | Random Sample Consensus | 排除与共识尺度不一致的标尺测量 |
| AbsRel | Absolute Relative Error | 有效像素的绝对相对深度误差 |

## 为什么重要

单张图里“东西小但离得近”和“东西大但离得远”可能投影得一样。多视图也未必知道全局米制因子。举个例子：如果相对点图中的牌面宽为 0.4，而查到的实物宽约为 0.6 米，候选尺度就是 1.5 米／相对单位。把尺度与形状分开，能在保留相对点图的同时，少依赖专门用深度传感器录制的训练样本。

## 核心机制

| 阶段 | 输入 | 做法与输出 |
|---|---|---|
| 离线标注：相对几何 | 单图或短视频 | 估计相对深度、相机内参和有效掩码；数据管线结合 VGGT-Omega 与 MoGe-3 做相对深度和细节处理。 |
| 离线标注：找到并测量标尺 | RGB、深度、内参 | VLM 提议物体，SAM 3 给实例掩码。沿轮廓给至多 64 个编号点，VLM 选可见尺寸的两端并复核；反投影后求两点距离。视频可跨帧匹配同一实例，检索只做一次。 |
| 离线标注：求米制尺度 | 相对距离、线上尺寸证据 | 已知规格、已知统计分布和同类实例样本分别建模；在对数尺度上合并证据，以 RANSAC 去异值、MAP 求全局比例。最终深度乘尺度，不做全局加法偏移。 |
| 学习及单图推理 | 训练用米制点图；推理用 RGB | 冻结 MoGe-3 相对几何路径，复制预训练视觉主干做独立尺度路径，只训练该尺度主干。推理将相对点乘预测尺度；无需在线检索、标尺代理、真值相机内参或连续帧。 |

```mermaid
flowchart LR
  A["公开视频"] --> B["相对几何与相机"]
  A --> C["标尺识别和规格检索"]
  C --> D["端点反投影与 MAP 尺度"]
  B --> D
  D --> E["低方差米制深度伪标签"]
  E --> F["训练独立尺度分支"]
  G["单张 RGB"] --> H["冻结相对几何分支"]
  G --> F
  H --> I["相对点乘预测尺度"]
  F --> I
```

## 评测与对比

- **单图前馈模型（表 1）：** 4,108 张图、7 个数据集，按数据集等权平均，不用真值内参或事后尺度平移对齐。MAGE 的 AbsRel 为 **10.88%**，MoGe-2 为 14.36%，MoGe-3 为 14.70%；相对最强对照低 24.2%。按 AbsRel 在 7 个数据集中的 4 个领先。NYUv2 上 MAGE 为 8.36%，高于几何底座 MoGe-3 的 6.90%；KITTI 上为 9.22%，高于 UniDepthV1 的 4.68%。
- **离线智能体（表 2–3、S3）：** 严格阈值下接受 291/4,108 张单图（7.1%）、20/111 段视频（18.0%，每段输入 10 帧）。在同一接受子集上，视频 AbsRel 为 6.03%，对照 DA3 为 11.25%；全量为 8.67% 对 11.70%，未接受片段回退 DA3。单图未接受样本回退 MoGe-2。因此接受子集的改善不能外推到每帧。
- **数据规模（§5、§6.1、A.2、B.8）：** 从约 230 万候选片段得到 460,930 个带尺度标签的目标帧，再保留后验对数尺度方差最低的 10 万帧；其中 99,230 帧来自 SpatialVID。把固定质量的 10 万帧随机取子集，与纳入更多低置信帧，是两种实验：前者随规模改善，后者在约 10 万的选择处最好。

## 工程实践

- **感知接入：** 把结果当成候选尺度或初始点图，用已知工装长度或 RGB-D 定标值做对照；按物体尺寸、距离及相机分别统计，不用总体均值替代小零件验证。
- **Real2Sim：** 可为资产缩放提供起点，但还要单独验证多帧一致、相机外参、遮挡面、接触和物理属性。附录 C 的对象插入与场景合成是视觉示例，不是真机抓取或仿真物理验证。

## 局限与风险

- 多个标尺可能共同错。附录 B.5 的三个道路标志被选成偏小的同类规格，尺寸证据彼此一致却把全局比例低估约 14%。后验窄不是量具级校准证明。
- 排除可变形标尺，离线代理在作者单图评测平均每图调用基座 74 次、按论文定价估算约 1.44 美元；均不是前馈推理的成本。单个比例也无法修正错误的相对形状、内参、局部深度或遮挡。
- 核对时项目页有论文与交互展示，Code 未指向公开研究仓；未找到可核实的 MAGE 权重与 RulerDepth-100K 下载。未运行训练或推理。

## 结论

真正可迁移的设计是把慢而能拒答的尺寸检索当作数据生产，而不是机器人在线每帧都去搜索；快速模型输出仍须按目标工位做独立尺度验收。

## 关联页面

- [Spatial Coding First Exam](./paper-spatial-coding-first-exam.md)：原生VLM米制代码重建与显式尺度先验比较，不依赖额外感知模型。

- [机器人视觉感知流程](../methods/robot-visual-perception.md)：相机点图进入控制前仍须变换到任务坐标。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：米制资产大小只是物理场景构建的一项输入。
- 尺度估计用于三维提升时，沿重投影和任务坐标变换追踪米制误差。相关步骤见[机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)。

## 参考来源

- [arXiv:2612.17342v1 论文与附录](https://arxiv.org/html/2612.17342v1)
- [作者项目页与交互示例](https://www.guangzhaohe.com/mage/)
- [一手资料核对笔记](../../sources/papers/mage-arxiv-2612-17342.md)

## 推荐继续阅读

- [机器人视觉感知流程](../methods/robot-visual-perception.md)：区分相对几何、度量尺度和机器人坐标。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：从几何预测走到可交互资产。
- [ArcheOne-3D](paper-archeone-3d.md)：米制目标框与稠密米制点图是不同输出。

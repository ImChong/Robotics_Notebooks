---
type: method
tags: [3d, vision, reconstruction]
status: complete
updated: 2027-01-02
summary: "从图像、视频或深度观测恢复可用于测量、渲染或仿真的三维场景表示。"
sources:
  - ../../sources/sites/methods-primary-visual-3d-reconstruction-2026-11-26.md
original:
  - ../../sources/sites/methods-primary-visual-3d-reconstruction-2026-11-26.md
related:
  - ../entities/paper-remedi.md
  - ../entities/paper-panoexchange.md
  - ../entities/paper-adaff-slam.md
  - ../entities/paper-sift4d.md
  - ../entities/paper-memor.md
  - ../entities/paper-uspace.md
  - ../entities/paper-dgsfm.md
  - ../entities/paper-r2-registration.md
  - ../entities/paper-worldverse.md
  - ../entities/paper-spatial-coding-first-exam.md
  - ../entities/paper-mda-depth-ambiguity.md
  - ../entities/paper-omnifabric.md
  - ../entities/paper-grog3d.md
  - ../entities/paper-c4rt.md
  - ../entities/paper-4danything.md
  - ../entities/paper-entity3r.md
  - ../entities/paper-4k4world.md
  - ../entities/paper-3dgs-compression-survey.md
  - ../entities/paper-apollo-world.md
  - ../entities/paper-world-tracing.md
  - ../entities/paper-jojo4d.md
  - ../concepts/embodied-perception-six-spatial-representations.md
  - visual-representation-learning.md
  - robot-visual-perception.md
---

# Visual 3D Reconstruction · 视觉三维重建流程

## 一句话定义

从图像、视频或深度观测恢复可用于测量、渲染或仿真的三维场景表示。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SfM | Structure from Motion | 多视图匹配和几何估计得到相机及稀疏结构 |
| MVS | Multi-View Stereo | 从已注册视图估计稠密深度并融合 |
| 3DGS | 3D Gaussian Splatting | 以三维高斯为基元进行视图渲染 |

[MDA](../entities/paper-mda-depth-ambiguity.md) 将边缘单峰深度回归改为多峰候选密度，降低重建飞点；注意与遮挡、玻璃折射和绝对尺度误差分开验收。

## 为什么重要

渲染、导航和仿真要求不同：看得像原场景，不表示有正确的米制尺度、障碍表面、碰撞网格或可通行区域。

## 主要技术路线（核心机制）

1. [COLMAP](../entities/colmap.md) 的经典流程先做特征匹配与几何验证，通过 SfM 配准相机、三角化稀疏点并优化；再用 MVS 生成多视角深度/法线、融合稠密点云，按需网格化。
2. 依据下游选输出：稠密点云便于测量和占用采样，网格对碰撞与表面计算更直接，渲染表示更适合重放外观。单目多视图若无尺度约束，不能仅凭重投影误差判断米制尺寸正确。

### 流程总览

```mermaid
flowchart LR
  pics["重叠视图与标定"]
  match["特征匹配和几何验证"]
  sfm["相机位姿与稀疏重建"]
  mvs["深度融合与稠密表示"]
  align["外部尺度和任务坐标对齐"]
  gate["几何与下游接口验收"]
  pics --> match --> sfm --> mvs --> align --> gate
```

## 工程实践

- 采集时保留视角重叠与视差，避免只有纯旋转或大量重复纹理；在稠密重建之前检查相机注册率、相机轨迹和稀疏点分布。
- 用已知距离、标定尺或真实里程计核对尺度及轴向，验收应另测关键区域覆盖、孔洞、动态残影和下游碰撞/导航；保留未参与建模的视角做重投影和渲染检查。

## 局限与风险

镜面、透明、弱纹理和运动物体挑战同视角一致性；可注册相机、低重投影误差和视觉清晰不是几何完整性保证。仿真还需要材质、质量和接触属性。

## 关联页面

- [ReMeDi](../entities/paper-remedi.md)：单图恢复像素对齐的金属度、基础色与粗糙度，通过两种材质假设融合降低重光照误差；与几何重建、摩擦等物性独立验收。

- [PanoExchange](../entities/paper-panoexchange.md)：多初帧深度投影与全景补全后，以初始网格建立双向视频生成对应；非动态真值重建。

- [ActMirror](../entities/paper-actmirror.md) — 由单目操作视频重建手物轨迹与独立可编辑 Episode；编辑与回放、接触和仿真物理分别验收。

- [EgoHOIR](../entities/paper-egohoir.md) — 手物联合重建的固定总体、接触相对几何与有效覆盖率验收；独立三维误差不能替代交互一致性。

- [AdaFF-SLAM](../entities/paper-adaff-slam.md)：稀疏几何监督在线适配 VGGT。
- [SIFT-4D](../entities/paper-sift4d.md)：真实视频运动监督选择及动态数据权重。

- [DGSfM](../entities/paper-dgsfm.md)：深度引导的全局 SfM，联合尺度平均、视图图过滤与几何优化；共用重建尺度不代表绝对米制准确。

- [R²](../entities/paper-r2-registration.md) — 共享坐标空间回归与 SVD 配准，为多视图点云几何对齐提供候选方法；独立核对相对位姿与重叠率。

- [WorldVerse](../entities/paper-worldverse.md)：统一点云/3DGS渲染和相机条件的生成式补全，未知几何不是实测。
- [Spatial Coding First Exam](../entities/paper-spatial-coding-first-exam.md)：原生VLM代码生成可渲染米制场景，严格禁止GT尺度对齐。

- [VIStream（MBZUAI）](../entities/paper-vistream-mbzuai.md)：用惯性约束和稀疏地标联合估计度量位姿与逐帧深度尺度，再累积流式点云。

- [SPOON](../entities/paper-spoon-scene-generation.md)：共享场景几何引导、择优及联合修正物体/相机位姿；评测中使用全局尺度对齐，不能等同米制重建。

- [双旋转相对位姿](../entities/paper-birotation-relative-pose.md)：从已标定两视图的点对应细化相对旋转与平移方向。

- [Ani4D](../entities/paper-ani4d.md)：把单目视频重建成同一绑定资产上的骨骼动画，区别于逐帧生成网格。

- [Hyper-INRs](../entities/paper-hyper-inrs.md)：在一次超网络前向中生成坐标网络参数；区分辐射场渲染和物理资产。

- [OmniFabric](../entities/paper-omnifabric.md)：分开评估服装裁片几何、纹理和下游布料仿真。

- [Grog3D](../entities/paper-grog3d.md)：用稀疏视图估计点云后补全场景网格，需区分可见几何与生成区域。

- [4DAnything](../entities/paper-4danything.md)：从单目视频分离动态物体的逐帧形变与相机空间放置。
- [C4RT](../entities/paper-c4rt.md)：从 RGB 视频生成每条光线的多层交点并跟踪完整表面；遮挡面是推断而非测量，视频评测需真值对齐且多采样择优。
- [Entity3R](../entities/paper-entity3r.md)：联合恢复无已知位姿输入的几何与跨视图实体 ID，分块仅作用于实体解码。

- [Proteus：穿衣人体模板对齐](../entities/paper-proteus-clothed-humans.md)：将合成三维网格配准到共同人体拓扑，并在真实扫描上验证下游模型。

- [4K4World](../entities/paper-4k4world.md)：用固定稀疏视锥聚合多视图，并逐级恢复 4K 外观细节；不等同于度量重建。

- [MeGAS](../entities/paper-megas-2606-23455.md)：区分从图像恢复的外观与随后在仿真中演化的温度、相变和拓扑。
- [TTT-Drive](../entities/paper-ttt-drive.md)：同刻跨相机匹配，跨时间由快权重记忆积累动态街景。
- [HABI-12K](../entities/paper-habi-12k.md)：基于带米制深度和真值相机的合成全景，比较固定锚视图的上下文收益和扩大评估集的影响。

- [Proxy2Policy](../entities/paper-proxy2policy.md)：把交互物理与渲染外观拆给两份代理场景，合成训练数据。

- [MEMS-HEC](../entities/paper-mems-hec.md)：利用日常动作、多视图与相对位姿图做免标靶手眼标定。
- [3DGS 压缩综述](../entities/paper-3dgs-compression-survey.md)：分别测量存储、解码、渲染与重建质量。

- [Apollo World](../entities/paper-apollo-world.md)：用相机与 LiDAR 联合监督道路场景的高斯重建，再按路段融合为连续驾驶仿真提供几何条件。

- [Agentic Geometric Perception](../entities/paper-agentic-geometric-perception.md)：按输入与目标动态选择几何模块并检查中间结果，可与固定的位姿、点跟踪和重建流程对照。

- [World Tracing](../entities/paper-world-tracing.md)：同一像素的多层点图；可见面与遮挡生成须分别验证。

- [鸟类头戴全景相机户外行为重建](../entities/paper-voit-2026-bird-flight-reconstruction.md)：先建立场地三维地图，再用双广角视频里的已知地标恢复头姿；独立参考用于检验融合后位置。

- [Jojo4D](../entities/paper-jojo4d.md)：同步多机动态重建，先用轨迹约束优化相机，再用固定相机三角化并补全。

- [Physicl Scenes](../entities/paper-physicl-scenes.md) — 用艺术家建模的场景提供重建监督；对比 ScanNet++ 与 Replica 的 8 视图重建时，仅对输入可见区域计分。

- [MoGe-4D](../entities/paper-moge-4d.md)：从无位姿 RGB 用双坐标点图联合恢复稠密动态几何与相机轨迹。
- [WorldLatent](../entities/paper-worldlatent.md)：对照用同一扩散潜空间估深度、相机，并把预测深度用作外观重渲染条件；对齐后的几何指标不证明免标定的绝对尺度。

- [具身感知空间表示](../concepts/embodied-perception-six-spatial-representations.md)
- [视觉表征学习](visual-representation-learning.md)
- [机器人视觉感知](robot-visual-perception.md)

- [LatentSurflo](../entities/paper-latentsurflo.md)：生成共享场景假设后采样表面点与网格，区分遮挡补全、可见几何和米制碰撞真值。

- [HyViGS-SLAM](../entities/paper-hyvigs-slam.md)：由 VIO 提供米制位姿和尺度，异步优化批量 Gaussian 地图。

- [Memor](../entities/paper-memor.md)：共享几何记忆独立读取重建、动态跟踪、语言定位与导航；区分全局记忆、缓存预算和仿真闭环。
- [Uspace](../entities/paper-uspace.md)：统一因果流式几何输出与空间问答；注意尺度、时延和控制验证不同。

## 参考来源

- [方法一手资料与核对范围](../../sources/sites/methods-primary-visual-3d-reconstruction-2026-11-26.md)

## 推荐继续阅读
- [偏振三维成像综述](../entities/paper-polarization-3d-imaging-review.md)：偏振几何线索的期刊入口，正文待核。

- [RIFT](../entities/paper-rift-interactive-world-reconstruction.md)：用单张室内照片检验重建场景能否重建、渲染、按正确的关节运动，并支持接触操作。

- 延伸阅读：[InitFree-SfM: When Initialization-Free Bundle Adjustment Meets Learned Structure-from-Motion](../entities/paper-initfree-sfm.md)。联合求相机位姿和三维结构不必先得到一套全局位姿初值；前提是学习深度和跨图对应提供足够的度量几何约束。

- [COLMAP Tutorial](https://colmap.github.io/tutorial.html)

### 2026-12-22：双目建图

- [SceneFields](../entities/paper-scenefields.md)：用同一份细粒度 TSDF 生成抓取表面与独立分辨率的规划距离场。

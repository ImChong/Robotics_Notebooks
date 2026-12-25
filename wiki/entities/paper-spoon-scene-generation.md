---
type: entity
project_id: spoon-scene-generation
arxiv: "2609.39590"
tags: [paper, scene-generation, 3d-reconstruction, multi-view, gaussian-splatting, real2sim, hku, shenzhen-loop-area, hkust, sysu, transcengram]
status: complete
updated: 2026-12-24
summary: "SPOON 用未标定多视图及实例掩码，基于 VGGT-Omega 的共享几何引导、路由并联合优化 SAM3D 物体/相机位姿，四视图 ARSG 场景/物体 CD 降 12.7%/17.7%；代码与 ICLR 录用未核实。"
related:
  - ./paper-vggt-visual-geometry-grounded-transformer.md
  - ./paper-gensfm.md
  - ./paper-simfoundry-real2sim-scene-generation.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
sources:
  - ../../sources/papers/spoon-arxiv-2609-39590.md
original:
  - ../../sources/papers/spoon-arxiv-2609-39590.md
---

# SPOON：未标定多视图的组合式三维场景生成 | Towards Coherent Compositional 3D Scene Generation from Uncalibrated Multi-view Images

## 一句话定义

从未标定的多视图 RGB 与对象实例掩码重建共享相机和几何，以 Guide–Route–Reconcile 约束独立生成的物体放置：先用共享表面引导位姿生成，再挑可靠视图，最后通过可微渲染联合修正物体相似变换与相机位姿。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SPOON | Scene-level Pose and Object layout OptimizatioN | 推理期场景位姿组织与优化 |
| VGGT | Visual Geometry Grounded Transformer | 本文采用 VGGT-Omega 前馈估计相机和点图 |
| 3DGS | 3D Gaussian Splatting | 物体高斯表示与可微渲染 |
| Sim(3) | 3D Similarity Transformation | 旋转、平移、等方尺度 |
| CD | Chamfer Distance | 两组点云近邻距离；越小越好 |
| IoU | Intersection over Union | 预测与真值三维包围盒体积交并比 |
| BA | Bundle Adjustment | 联合估计相机与结构的一类优化，本文与之类比 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Guibiao Liao、Mochu Xiang（共同一作）、Heng Li、Ken Deng、Zijie Wang、Guanbin Li、Ping Tan、Shenghua Gao、Yizhou Yu |
| 机构 | 香港大学（University of Hong Kong）、深圳河套研究院（Shenzhen Loop Area Institute）、香港科技大学（Hong Kong University of Science and Technology）、中山大学（Sun Yat-sen University）、超忆（TranscEngram） |
| 原文 | [arXiv:2609.39590v1](https://arxiv.org/abs/2609.39590v1)，2026-09-30，17页；ICLR 2027 正式录用尚未核实 |
| 输入 | V 张未知相机位姿/内参 RGB、对应跨视图对象实例掩码 |
| 输出 | O 个独立 canonical 物体几何/高斯资产及各自 object-to-world 相似变换，并细化相机位姿 |
| 底座 | VGGT-Omega、SAM3D（此处为物体生成，不是人体或三维分割版）与 MV-SAM3D 多视图形状融合 |
| 开放程度 | 未找到经原作者确认的独立项目主页、可运行源码、权重 |
| 评测 | ARSG-110K 与 MIDI-3D-Front；单张 H100；无机器人闭环验证 |

## 为什么重要

同一把椅子在多个视图分别获得合理外观，并不代表各视图都把它放在同一房间中的正确位置。MV-SAM3D 共享的是形状生成轨迹，视图相对位姿仍可能各自合理而全局互相矛盾。SPOON 的设计不重训现有生成骨干，而在推理时让这些局部假设服从共享场景几何约束。

这属于 Real2Sim 的视觉几何上游，不自动获得刚体质量、摩擦、碰撞体或关节模型。

## 流程总览

```mermaid
flowchart TD
    rgb["未标定多视图 RGB"] --> recon["VGGT-Omega：点图、K、E"]
    rgb --> gen["SAM3D：各视图 shape / pose velocity"]
    mask["已提供的对象实例掩码"] --> gen
    mask --> world["聚合对象世界点云"]
    recon --> world
    gen --> fusion["共享 shape flow + 各视图 pose flow"]
    fusion --> clean["估计 clean shape endpoint 与 canonical 表面"]
    world --> bridge["Guide：对齐表面并验证 bridge"]
    clean --> bridge
    bridge --> steer["按当前 flow time 引导相机相对 pose"]
    fusion --> steer
    steer --> routes["Route：重投影并评分 F、C、S"]
    world --> routes
    recon --> routes
    routes --> place["每对象选一视图 pose 转世界坐标"]
    fusion --> assets["canonical 物体几何/高斯"]
    assets --> render["Reconcile：多视图可微渲染"]
    place --> render
    recon --> render
    rgb --> render
    render --> outcome["联合修正物体 Sim(3) 与相机位姿"]
```

图基于论文图2及算法1。Guide 在形状/位姿生成过程中注入时序匹配的目标，Route 在物体放置初始化择一，Reconcile 是后续优化，不是三个独立训练网络。

## 核心机制

### 1. 共享 shape、分离 pose

同一对象在多视图的 shape velocity 经聚合进入共用生成轨迹，而各 pose velocity 仍单独更新。VGGT-Omega 从多幅 RGB 推断 K、E 和点图，按已提供实例 mask 抽取对象点。输出为 S = {(G_o,T_o)}，G_o 是 canonical 几何/高斯；T_o 是对象相对共同世界坐标的相似变换，不能把不同相机坐标的 translation 直接平均。

### 2. Guide：几何引导的位姿流

- 将各视图 mask 内点图提升并汇聚为世界点云；从 noisy shape latent 加剩余时长乘 fused velocity 估计 clean endpoint，再解码、采样 canonical 物体表面。
- 两个点集独立中心化和等方归一化，对齐 up axis 后，剩余 yaw 做全局 coarse-to-fine 搜索；最小化 trimmed nearest-neighbor RMS，只统计最低 85% 残差，避免未观测面和离群点完全主导。接受阈值为归一化 RMSE <0.15 且至少四个有效视图，成功缓存，失败退回原 flow。
- 用世界到 canonical bridge 把重建相机变换到对象坐标后编码为目标端点，保留从当前 pose latent 和 velocity 推出的噪声端点。在当前新时刻 t+ 做噪声端点与几何端点的插值，再和通常 Euler proposal 按 0.8 权重融合；仅从 flow time 0.6 起生效。不是直接重置中间 pose latent。

### 3. Route：把视图可靠性显式化

由共享点云重投影得到未裁剪掩码 M_hat，图像有效范围 Omega，观测掩码 M。框完整度 F = |M_hat ∩ Omega|/|M_hat|，可见覆盖率 C = |M ∩ M_hat|/|M_hat ∩ Omega|，S = I[F≥0.5] × F² × C。选择 S 最大的单一视图 v*，用 E_v* 的逆变换把其相机相对对象 pose 转成世界相对 pose。完整度包含投影落到图像外的部分，遮挡与截断不等价。

S 是可靠性代理，不是预测姿态误差的 calibrated probability。例如同一 C=0.8，F=0.9 时 S=0.648，F=0.45 时 S=0（被 gate）；示例数值仅解释公式。若共享点云本身失准，S 也可能偏离真值。

### 4. Reconcile：统一视图中的对象和相机

对每个物体旋转、平移、尺度添加 identity 初始化的 Sim(3) 增量，用可微 Gaussian rasterization 合成每个输入视角的渲染。以 photometric loss 与从重建深度得到的 mask 正则同时更新物体变换和 camera pose，AdamW 对象 LR 3e-3、相机 LR 1e-4。保持已生成 canonical 形状不变，优化作用类似 BA 但不依赖显式特征对应，不保证对象之间物理不穿插。

## 实验与评测

两套数据集都提供物体及场景真值，实例 mask 来自基准。CD 与 F-Score（距离阈值 0.1）保留预测对象姿态，IoU 比较三维包围盒体积。为去掉未知 global gauge，多视图方法评估时都将预测相机中心对齐到真值相机中心，得到同一全局 Sim(3) 作用整个场景；本方法使用细化的 camera poses，基线 MV-SAM3D 使用初始 camera poses。无额外逐对象 GT 对齐。

## 与 MV-SAM3D 对比及消融

Table1 同视图对照（斜线依次为场景 CD、对象 CD、3D IoU）：

| 数据集 / 视图 | MV-SAM3D | SPOON |
|---|---|---|
| ARSG-110K / 4 | 0.063 / 0.113 / 0.585 | 0.055 / 0.093 / 0.662 |
| ARSG-110K / 6 | 0.056 / 0.108 / 0.606 | 0.047 / 0.087 / 0.695 |
| ARSG-110K / 8 | 0.051 / 0.101 / 0.615 | 0.038 / 0.078 / 0.723 |
| MIDI-3D-Front / 4 | 0.083 / 0.020 / 0.597 | 0.069 / 0.016 / 0.684 |
| MIDI-3D-Front / 6 | 0.086 / 0.030 / 0.568 | 0.070 / 0.023 / 0.684 |
| MIDI-3D-Front / 8 | 0.083 / 0.029 / 0.572 | 0.069 / 0.026 / 0.684 |

ARSG 四视图场景/对象 CD 相对降 12.7%/17.7%，IoU 增 7.7 个百分点（相对 +13.2%）；场景/物体 F-Score 从 82.37/69.48 到 87.08/78.02。MIDI 四视图 IoU 增 8.7 个百分点；增加视图后 IoU 持平，物体 CD 实际变差，不能说每项指标都单调提升。CD 不换算成米或机器人定位精度。

消融（Table2–5）：
- 不用 Guide/Reconcile 时，按最大 S 路由 IoU0.617，高于参考视图 0.597、largest mask 0.611、max F 0.598、max C 0.614。
- 单独优化对象 IoU0.651 vs 对象与相机联合0.662（Table3）；Table4 去 Guide/Route/Reconcile 的 IoU 分别0.677/0.669/0.617，对应完整0.684。无 Reconcile 的对象 CD 0.014 低于完整0.016，存在指标折衷。
- 四视图 MIDI、关闭 Reconcile，routing exponent 1/2/3 的 IoU 0.619/0.617/0.618，变化小，结论仅限该设置。
- 单 H100 四视图五对象，基线 195 s，SPOON 326.5 s：Guide +10、Route +1.5、Reconcile +120 s，占主要时间开销，整体增加约67.4%。不是实时控制器，无 RTX 3070 上复跑证据。

## 结论

SPOON 的收益主要来自在保留物体生成先验的前提下，用共享几何协调原本相互冲突的相机和对象放置，而不意味着输出已是可靠物理资产。

- 对 Real2Sim 应先区分 canonical 资产生成和世界坐标放置，再分别评分。
- Guide 有有效视图数量、桥接残差阈值；数据不足应保留失败信号而不是静默采信。
- Route 是假设择优，不应用单一最大掩码面积替代几何可观测性；遮挡生成与实测面应分别记录。
- 兼顾物体/相机优化会增加开销，也可能使某一单物体 CD 指标变差；比较须锁定评测的全局 Sim(3) 对齐策略。
- 若要用于抓取或数字孪生，须另验绝对尺度、网格碰撞、接触、关节和质量/摩擦，再评估闭环任务。

## 源码运行时序图

**不适用。** 截至 2026-12-24 未核实到官方 SPOON 项目页、可运行源码、权重或评测入口；基线公开实现不是本文复现。上面的流程图严格对应论文方法，非实际软件调用链。

## 工程实践与局限

- 论文实验依赖已提供跨视图对象实例 mask、较好的场景重建和规范 up-axis；真实数据需额外处理跨视图实例对应、遮挡和错误分割，尤其对镜面等几何不可靠对象。作者承认依赖底层重建质量，且对象仍独立生成，非显式多实例联合生成。
- 优化后的共享相机/物体坐标系还需独立米制标定，未知 gauge 下的 CD 不能直接用于工程误差阈值；未提供接触/动力学验证。
- 官方 arXiv v1 是 preprint；ICLR 2027 日程的决定日期不是本论文正式录用记录，官方 OpenReview 页面与 API 未能访问，第三方镜像中的 AC 推荐接收不等于最终决定。未把镜像的新增结果当作已核实一手实证。见[来源核查](../../sources/papers/spoon-arxiv-2609-39590.md)。

## 关联页面

- [VGGT](./paper-vggt-visual-geometry-grounded-transformer.md)：共享几何底座家族；本文实际使用后续 VGGT-Omega，不能混为一个版本。
- [GenSfM](./paper-gensfm.md)：未标定稀疏视图的物体与相机联合估计，对照物体级与场景级的坐标组织。
- [SimFoundry](./paper-simfoundry-real2sim-scene-generation.md)：进一步构建物理可仿真资产与下游策略评测的另一条流程。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)：区别渲染一致性、几何精度及尺度。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：把视觉资产转成可复核、可执行的碰撞及物理环境。
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)：Stage 1 几何与外观重建。

## 推荐继续阅读

- [SPOON 原文](https://arxiv.org/abs/2609.39590)
- [MV-SAM3D](https://arxiv.org/abs/2603.11633)
- [OpenReview 论坛（核查时需验证）](https://openreview.net/forum?id=M40vxoReQo)

## 参考来源

- [SPOON v1 原文归档](../../sources/papers/spoon-arxiv-2609-39590.md)

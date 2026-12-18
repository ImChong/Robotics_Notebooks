---
type: entity
project_id: birotation-relative-pose
arxiv: "2505.02025"
project: https://mias.group/birotation-solution/
tags: [paper, computer-vision, pose-estimation, calibration]
status: complete
updated: 2026-12-18
summary: "用两个旋转将标定双视图的相对位姿约化为三个轴向候选，在 SO(3) 上优化几何残差，再恢复旋转和无尺度平移方向。"
original: ../../sources/papers/birotation-relative-pose-arxiv-2505-02025.md
sources:
  - ../../sources/papers/birotation-relative-pose-arxiv-2505-02025.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
  - ../concepts/camera-calibration-zhang-nine-point-hand-eye.md
---

# 相对位姿的双旋转解 | A Birotation Solution for Relative Pose Problems

## 一句话定义

给定相机内参与两视图对应点，分别旋转两个视图的射线，使候选相对运动与 X、Y 或 Z 轴方向的基变换对齐，再从最低能量的解恢复相对位姿。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DoF | Degree of Freedom | 单目未知尺度的一般相对位姿具有五个自由度 |
| AUC | Area Under the Curve | 在指定误差阈值区间上汇总估计质量 |
| ATE | Absolute Trajectory Error | 评估里程计的轨迹误差 |
| SO(3) | Special Orthogonal Group in 3D | 三维旋转矩阵构成的流形 |

## 为什么重要

常规本质矩阵在纯旋转、无平移时退化。双旋转把相对姿态表示为可直接迭代的旋转，再从所选基变换读出相对位姿；它不凭空增加尺度观测。

## 核心原理

1. **三种基变换。** 假设旋转后的双视图仅沿 X、Y 或 Z 轴平移，分别得到纵向角坐标、横向角坐标或绕中心的角坐标一致约束。
2. **角度残差。** 用反正切替代带隐式像素权重的代数差，减轻点在图像不同区域分布时带来的权重偏差；并加正则项缓解非唯一性。
3. **流形优化。** 以外部两视图估计初始化，对三轴分别优化一对旋转。在切空间更新，经指数映射回 SO(3)，挑选最小能量候选并恢复相对旋转和平移方向。纯旋转时只评价旋转，不把平移方向当作可观测量。

```mermaid
flowchart LR
    P["标定双视图与匹配点"] --> I["初始化相对位姿"]
    I --> B["X、Y、Z 三种基变换候选"]
    B --> M["各自在 SO(3) 优化双旋转与角残差"]
    M --> E["比较能量，选最低候选"]
    E --> O["相对旋转与非零平移时的方向"]
```

## 评测与证据

- **ScanNet，表 I/VII：** 密集匹配、Nistér 初始化时，@5° AUC 从 15.24 提到 18.65；换 MAGSAC 初始化后，@10° 从 34.41 到 34.07，表明细化并非总能提升每个阈值。
- **YFCC100M，表 VII：** 密集匹配、MAGSAC 初始化，@10° AUC 从 67.40 降到 64.88。作者把高外点率下的差距联系到 MAGSAC 的外点剔除。
- **纯旋转，表 III：** 旋转不超过 5° 的密集匹配组，@5° 为 98.35，Hartley 98.29；同组稀疏匹配反而是 98.11 对 98.57。不能只凭一组数据宣称全场景最佳。
- 还比较了立体相机在线外参和单目视觉里程计；里程计评估中的尺度对齐不是算法恢复公制尺度。

## 与其他工作对比

在 ScanNet（Table I）密集匹配下，以 Nistér 五点法初始化的双旋转细化将 AUC@1°/3°/5°/10° 从 0.56/6.84/15.24/31.49 提升至 1.08/9.56/18.65/33.08，优于 Helmke et al.（0.05/0.89/2.76/7.42）、Zhao（0.00/0.04/0.23/1.49）、Zhao et al.（0.63/6.34/12.83/26.16）及 Ling et al.（0.83/8.39/16.55/32.15）。在 YFCC100M（Table II）密集匹配中，@1°/3°（10.15/32.02）高于 Ling et al.（9.50/31.81）与 Nistér（6.57/26.84），但 @5°/10°（45.89/63.45）略低于 Ling et al.（46.59/65.51），且在高外点率下用 MAGSAC 初始化时 @10° 会从 67.40 降至 64.88。在纯旋转数据（Table III，$\le 5^\circ$）上，经典本质矩阵方法（Nistér/Helmke）退化到约 52.9%–53.6%（@5°），而双旋转保持 98.35%（@5°），与专门的纯旋转求解器（Zhao 97.80%、Ling et al. 97.75%）处于同一水平。

## 结论

双旋转适合在已标定匹配点上细化双视图几何，尤其值得与纯旋转和一般运动分别评测。

- 在回归集单独保留近纯旋转、像素噪声、高外点率和弱初始化样本。
- 与已有求解器对比时固定匹配点、初值与评测阈值，同时报告旋转、方向和运行开销。
- 平移尺度需要已知基线、深度、额外传感器或其他先验单独确定。

## 工程实践

作为视觉里程计的两帧相对位姿组件评估，不把它当完整 SLAM 或手眼标定。先做匹配外点处理，再评估其增加的优化是否有收益。

## 局限与风险

对应点过噪或外点过多时误差增大；实测通常得到单个解不等于理论全局唯一，论文明确保留歧义风险。

## 源码运行时序图

**不适用。** 作者项目页 Code 和 Dataset 均为占位，未核实有可运行官方源码。上图是论文算法流程。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)：两视图位姿是几何重建的上游。
- [机器人视觉感知](../methods/robot-visual-perception.md)：在感知栈中验收匹配与位姿约束。
- [相机标定方法对照](../concepts/camera-calibration-zhang-nine-point-hand-eye.md)：相机内参、两相机相对外参与手眼变换是不同问题。

## 参考来源

- [预印本全文与项目核对](../../sources/papers/birotation-relative-pose-arxiv-2505-02025.md)。

## 推荐继续阅读

- [同济 MIAS 项目页](https://mias.group/birotation-solution/)与[论文 PDF](https://arxiv.org/pdf/2505.02025v1)。

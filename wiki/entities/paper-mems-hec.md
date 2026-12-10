---
type: entity
project_id: mems-hec
tags: [paper, polyu, whu]
status: complete
updated: 2026-12-10
arxiv: "2612.06050"
venue: "arXiv"
summary: "把普通工作中记录、多段各自尺度未知的视觉重建与机器人运动汇入相对位姿图，估计各相机到所挂载连杆的外参。"
original: ../../sources/papers/mems-hec_arxiv_2612_06050.md
sources:
  - ../../sources/papers/mems-hec_arxiv_2612_06050.md
---

# MEMS-HEC：用日常运动做无标靶多相机手眼标定 / Skip the Calibration Dance: Targetless Multi-Eye Hand-Eye Calibration from Routine Robot Motion

## 一句话定义

把普通工作中记录、多段各自尺度未知的视觉重建与机器人运动汇入相对位姿图，估计各相机到所挂载连杆的外参。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| HEC | Hand–Eye Calibration | 求相机与机器人连杆间的固定变换 |
| SDP | Semidefinite Program | 用于旋转松弛和数值最优性检验 |
| QCQP | Quadratically Constrained Quadratic Program | 旋转阶段松弛前的优化问题 |
| FK | Forward Kinematics | 提供有米制尺度的连杆运动 |

## 为什么重要

视觉重建能恢复相机相对运动，却不一定给出米制平移。单独的点头、转弯或行走片段还可能缺少必要的激励。把短片段当成同一尺度会混淆尺度误差与相机安装位置；把它们统统独立建模又可能暴露不可观的方向。

| 项目 | 内容 |
| --- | --- |
| 机构 | 香港理工大学、武汉大学、麦克马斯特大学 |
| 论文 | Skip the Calibration Dance: Targetless Multi-Eye Hand-Eye Calibration from Routine Robot Motion |

## 核心机制

同相机或跨相机的视觉相对位姿作为图边，每个重建段使用独立正尺度；由深度、双目或 FK 提供的米制量不引入未知尺度。阶段 I 先对旋转作 SDP 松弛，检查数值秩及原–对偶差距；随后对平移–尺度系统做秩与零空间诊断。阶段 II 固定已确定的旋转，利用凸优化求平移与段尺度，证书核对的是目标函数数值最优性，不是对外参真值或前端重建误差的保证。

## 流程总览

```mermaid
flowchart LR
  M0["分段视觉重建与机器人运动"]
  M1["相对位姿图和尺度分组"]
  M2["旋转松弛及最优性检查"]
  M3["秩与零空间诊断"]
  M4["平移与尺度估计"]
  M0 --> M1 --> M2 --> M3 --> M4
```

## 工程实践

对退化录制先定位是哪些相机、自由方向或尺度组未约束，再补运动。论文的理想人形例子中，单独录一段行走带来独立新尺度，并不能解决点头残余歧义；同一尺度组中结合行走与点头才有帮助，再以第二种手臂姿势将约束传给腕部相机。

| 项目 | 核查结果 |
| --- | --- |
| 源码运行时序图 | **不适用**：未核实可运行的官方项目源码。上述流程是论文方法，不代表复现通过。 |

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

表 III：Gazebo、EuRoC、DROID AUTOLab 01 的平均旋转/平移误差分别为 0.495°/5.44 mm、0.366°/5.00 mm、1.321°/39.31 mm。对各数据集指标选更好的单尺度基线，平移误差分别低约 98%、72%、9%。同目标的局部解若达到全局最优，数值可一致；AUTOLab 01 的随机初始化局部求解 100 次中有 3 次停在严格次优的局部极小点。

## 结论

把普通工作中记录、多段各自尺度未知的视觉重建与机器人运动汇入相对位姿图，估计各相机到所挂载连杆的外参。

- 不同重建段各自保留尺度，只有证据支持共同单位时才合并。
- 先看旋转唯一性与秩，再决定是否值得执行平移估计。
- 区分可观、数值最优、对真实外参准确这三个判断。

## 局限与风险

退化片段不保证能从日常数据自动消除歧义；前端匹配、运动同步和 FK 的误差仍会影响估计。载体示例中的精确姿态秩诊断不是对实体人形完成标定的实验。未找到该论文独立项目页、公开实现或可直接运行的权重。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)：理解各重建段位姿及未知尺度的来源。
- [机器人视觉感知](../methods/robot-visual-perception.md)：把视觉结果变换到机器人米制参考系。

## 参考来源

- [原文及通读记录](../../sources/papers/mems-hec_arxiv_2612_06050.md)

## 推荐继续阅读

- [EuRoC 数据集](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets)

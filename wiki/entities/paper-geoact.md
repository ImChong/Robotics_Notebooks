---
type: entity
project_id: geoact
tags: [paper, vla, manipulation, action-representation]
status: complete
updated: 2026-12-14
arxiv: "2612.14599"
summary: "用被选中目标定义图像平面运动基底，再结合深度与相机标定解码机械臂平移。"
sources:
  - ../../sources/papers/geoact-arxiv-2612-14599.md
original:
  - ../../sources/papers/geoact-arxiv-2612-14599.md
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
---

# GeoAct：VLA 的显式几何动作解码 / GeoAct: Explicit Geometric Action Decoding for Vision-Language-Action Models

## 一句话定义

GeoAct 不让动作专家每次直接猜基座坐标系里的 XYZ 位移，而是先选当前交互目标，再预测沿目标方向、图像内垂直方向和光轴深度的变化。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| TTS | Task-Related Target Selection | 从观测和任务指令选当前交互目标 |
| GAD | Geometric Action Decoding | 将目标相对的动作表示转换为机器人坐标系平移 |

## 为什么重要

给模型附加目标坐标，不等于它会随目标移动改变动作方向。GeoAct 把这种关系写进解码器，让视觉目标不只作为网络输入。

## 核心原理

该方法基于 SmolVLA。TTS 选目标并提供局部特征与像素位置；GAD 用末端投影指向目标的单位方向及其垂直方向作为基底。模型预测这两个方向的分量及深度变化，解码器用相机内参与外参转换成基座坐标系中的末端平移。训练时从已有示范重编码平移标签；有几何模式，也有直接平移的模式，不把完整姿态动作都改成图像相对量。

```mermaid
flowchart LR
  I["指令与观测"] --> T["选择交互目标"]
  T --> E["动作专家：两方向分量与深度变化"]
  T --> G["末端与目标定义图像基底"]
  E --> G
  G --> P["反投影并变换到机器人坐标"]
  P --> A["解码末端平移"]
```

## 评测与证据

- LIBERO-Plus 正文主配置：整体成功率 80.2%，对照 SmolVLA 67.6%、π0.5 75.7%；附录 C.4 三训练种子下 GeoAct 平均 78.9%、标准差 1.2 个百分点。
- 真实 UR5：三项任务用 349 条遥操作示范训练，改变物体初始布局。结果要分开读「子任务完成」与「整任务成功」；不能把某一步抓到当成整条指令已完成。
- 表征消融对照的是 Direct XYZ、XYZ 加目标位置输入、以及显式 GAD。GAD 三个基准整体更高，不是每个细分任务都最高。

## 工程实践

复现前检查末端投影、深度定义和外参方向。针对目标移动做同一任务的成对测试：分别统计目标选对、末端到达、抓放和整任务成功；遮挡时另测目标身份保持。

## 与其他工作对比

这里改的是从模型输出到空间位移的接口，不是再加一个全局运动规划器，也不同于仅在动作模型输入里拼接目标坐标。

## 局限与风险

遮挡、检测漏报与候选变化会让策略中途切错目标。即便到达了正确位置，滑落或放错也没有显式恢复。尚未核实同论文可运行代码或模型权重，本页为论文流程图，非源码时序。

## 结论

显式几何解码能把目标位置变化直接传到平移动作；可靠性仍取决于目标关联、标定和执行反馈。

## 关联页面

- [视觉语言动作模型](../methods/vla.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [arXiv v1 正文与附录归档](../../sources/papers/geoact-arxiv-2612-14599.md)

## 推荐继续阅读

- [论文 §3：表示与解码](https://arxiv.org/html/2612.14599v1#S3)
- [论文 §4：扰动评测与动作消融](https://arxiv.org/html/2612.14599v1#S4)

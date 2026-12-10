---
type: entity
project_id: jojo4d
arxiv: "2611.37946"
project: https://ethz-vlg.github.io/jojo4d/
code: https://github.com/ethz-vlg/jojo4d
status: complete
updated: 2026-12-03
tags: [paper, 3d, reconstruction, multi-view, ethz]
summary: "Jojo4D 从同步而未标定的多机视频出发，用鲁棒束调整联合细化相机和稀疏几何，再以三角化锚点补全逐帧稠密点云。"
original:
  - ../../sources/papers/jojo4d_arxiv_2611_37946.md
sources:
  - ../../sources/papers/jojo4d_arxiv_2611_37946.md
  - ../../sources/sites/jojo4d.md
  - ../../sources/repos/jojo4d.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
  - ./colmap.md
  - ./paper-moge-4d.md
  - ./paper-pi4-4d-scene-geometry-motion.md
---

# Jojo4D：束调整回归动态场景重建 | Jojo4D: Bundle Adjustment Strikes Back in Dynamic Scenes

## 一句话定义

Jojo4D 把前馈预测作为起点，用同步多视角匹配和静态跨时轨迹优化相机，再在统一坐标系下恢复逐帧点云。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BA | Bundle Adjustment | 联合优化相机参数与三维特征点以减小重投影误差 |
| SfM | Structure from Motion | 根据多视图对应关系恢复结构和相机运动 |
| RPE | Relative Pose Error | 衡量相对旋转和相对平移方向误差 |
| ATE | Absolute Trajectory Error | 相机轨迹经规定对齐后的误差；论文用归一化形式 |
| ICP | Iterative Closest Point | 本文点云评分中的几何对齐步骤 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 苏黎世联邦理工学院（ETH Zürich） |
| 作者 | Johannes Weidenfeller、Frano Rajič、Dante Boeri、Sergey Prokudin、Siyu Tang |
| 论文 | [arXiv:2611.37946v1](https://arxiv.org/abs/2611.37946v1)，2026-11-27 |
| 输入 | 最少两路有视野交叠的同步视频；相机可固定、移动或混用，输入无需标定 |
| 输出 | 各相机内外参与共享坐标下的逐时刻稠密点云 |

## 为什么重要

在[机器人视觉感知](../methods/robot-visual-perception.md)里，相机位置错了，视觉上合理的深度预测也可能无法在三维中对齐。Jojo4D 用同一时刻的多视角匹配约束运动的物体，借助静态点维持时间方向的坐标一致性。它是对[视觉三维重建流程](../methods/visual-3d-reconstruction.md)中「学习初始化 + 几何优化」的动态场景补充，而不是实时里程计。

## 核心原理与流程

1. **初始化相机。** ARROW 分别处理单机的重叠视频块和同一时刻的多机图像，然后将每机的轨迹以相似变换对齐；对判定为静止的相机只保留一个位姿。
2. **构建匹配轨迹。** RoMa v2 双向匹配同一时刻的相机对、同机相邻帧和长距离关键帧。按置信度和往返误差过滤。同步视图里的运动点在同一时刻有共同位置，而用于跨时间优化的点应处在静态区域。
3. **两轮鲁棒 BA。** 每条使用的稀疏轨迹对应一个自由三维点，联合细化相机内参、位姿和点；两轮之间用重投影误差过滤。深度预测不是 BA 的优化目标。
4. **先三角化，再补空。** 固定相机后优先用同步匹配三角化锚点；若这一步不可靠再尝试时序匹配。保留锚点，利用全局相似对齐与局部深度校正，把可信的前馈点补到无锚点区。

```mermaid
flowchart LR
    V["同步多机视频"] --> C["ARROW 初始化并对齐相机"]
    V --> M["RoMa v2 双向稠密匹配"]
    M --> T["同步多视角轨迹与静态跨时轨迹"]
    C --> B["两轮图像重投影束调整"]
    T --> B
    B --> F["固定细化后的相机参数"]
    M --> A["按置信度和视差三角化"]
    F --> A
    A --> D["保留锚点；对齐并局部校正前馈点图"]
    V --> P["ARROW 前馈点图"]
    P --> D
    D --> P4["同一坐标系下的逐帧稠密点云"]
```

## 工程实践

- 先核对曝光同步和视场交叠，再测独立尺度基准。没有已知外部尺度时，不能把对齐后以厘米计的评分视为裸输入直接给出的绝对尺寸。
- 分别测相机与点云误差，保留锚点掩码，看清哪些表面由多视角约束，哪些来自前馈补点；动态遮挡区域尤其重要。
- [官方仓库](../../sources/repos/jojo4d.md)有 README 与示意素材，[项目页和产物](../../sources/sites/jojo4d.md)公开了点云对比。**源码运行时序图不适用**：未找到可运行的 Jojo4D 实现，未运行重建或 GPU 测试。

## 评测与对比

- 作者用 Hi4D、Perpetua、Syn4D、CHARGE、MultiCamRobolab、MV-Kubric、DexYCB 七套数据，组合 373 个 2–10 机位片段；每个设置先对场景取中位数，再在数据集内及数据集间分别取平均。Syn4D 是前馈组件 ARROW 的训练数据之一，数据来源不完全等同。
- 表 2：平均相对旋转误差 **0.36°**、相对平移方向误差 **0.54°**，初始相机分别为 **0.83° / 1.3°**；归一化轨迹误差为 **0.13%**，不是 0.13 m。
- 表 3：2 cm / 5 cm 对齐后点云 F1 为 **80.9% / 91.5%**，对比同表 π4 的 **65.9% / 84.7%**；只使用三角化锚点为 **77.1% / 86.2%**。结果衡量表面准确度与完整性，不是动作或跟踪成功率。
- 附录 D 的 Hi4D 双机 90 帧实验，离线平均 **4.92 秒/同步时刻**，报告的峰值 GPU 显存 **33.4 GiB**；不是可用作机器人实时回路的帧率。

## 结论

提升来自相机和稀疏点的几何优化，以及在锚点不够密时对前馈点图的受控补全。

1. 使用录制的多机回放评估，单列同步误差与机位重叠。
2. 对比初始化、仅锚点和补全三种输出，分开识别相机收益与覆盖率收益。
3. 用外部标尺或标定参考检验尺度；要求可仿真时另做碰撞、关节与接触资产。

## 局限与风险

- 不能估计相机间时间偏移；视野分成不相通的相机组时，组内重建可用也不代表全局可对齐。
- 大幅主体运动可能污染假定静态的时序轨迹；逐视图补点没有显式跨帧一致性，可能闪烁。
- 离线逐帧点云是几何观测，不提供物理关节、惯量或碰撞参数。单目补充实验不替代主文的同步多机协议。

## 源码运行时序图

不适用：截至 `ethz-vlg/jojo4d` 核查日，官方仓库仅含 README 与项目页对比素材，未发现可运行的 4D 重建或模型推理实现代码。

## 关联页面

- [COLMAP](./colmap.md) · [MoGe-4D](./paper-moge-4d.md) · [π4](./paper-pi4-4d-scene-geometry-motion.md)
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)

## 参考来源

- [完整论文归档](../../sources/papers/jojo4d_arxiv_2611_37946.md)
- [官方项目页与公开产物](../../sources/sites/jojo4d.md)
- [官方仓库及发布边界](../../sources/repos/jojo4d.md)

## 推荐继续阅读

- [论文图 2、表 2–5 与附录 D/I](https://arxiv.org/html/2611.37946v1)：对照对应图、消融、时延和失败案例。
- [官方交互式结果](https://ethz-vlg.github.io/jojo4d/#comparison)：对照不同方法的相机与点云结果。

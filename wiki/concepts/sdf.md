---
type: concept
title: SDF（Signed Distance Field / 有向距离场，含 SDFormat 消歧）
tags: [signed-distance, geometry, collision-avoidance, perception, simulation]
status: complete
updated: 2026-12-17
topic: [model-based-control, simulation]
summary: "SDF（Signed Distance Field，有向距离场/符号距离函数）以查询点到几何表面的带符号最近距离表示三维空间与障碍几何；在机器人仿真语境中，SDF 也常指 Gazebo 的 SDFormat（Simulation Description Format）XML 规范。"
original:
  - ../../sources/papers/trajopt-and-convex-set-distance-collision-sections.md
  - ../../sources/sites/sdformat_official_spec.md
sources:
  - ../../sources/papers/trajopt-and-convex-set-distance-collision-sections.md
  - ../../sources/blogs/wechat_shenlan_six_spatial_representations_embodied_perception.md
  - ../../sources/sites/points-as-tori.md
  - ../../sources/sites/sdformat_official_spec.md
related:
  - ./collision-distance-optimization.md
  - ./embodied-perception-six-spatial-representations.md
  - ../methods/dart-control.md
  - ../entities/paper-points-as-tori.md
  - ../entities/paper-arm-aware-dexgrasp.md
  - ../entities/paper-spotlight-wam.md
  - ../entities/dataset-ycb-sight.md
  - ../entities/paper-nphm.md
  - ../comparisons/urdf-vs-mjcf-vs-sdf-vs-openusd.md
  - ../entities/cad-skills.md
  - ../queries/simulation-physics-fidelity.md
  - ../queries/robot-perception-stack-selection-loop.md
---

# SDF：有向距离场（Signed Distance Field，含 SDFormat 消歧）

## 一句话定义

**SDF（Signed Distance Field / Function，有向距离场/符号距离函数）** 为空间中任意查询点 $\mathbf{x} \in \mathbb{R}^3$ 赋予到物体表面 $\partial\Omega$ 的带符号欧氏距离（零等值面即物体表面），既可用于可微避障与穿透惩罚，也可用于表面重建；在机器人仿真文件语境中，**SDF** 亦指 **SDFormat（Simulation Description Format）**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDF | Signed Distance Field / Function | 有向距离场/函数，零等值面定义几何边界，内外侧符号相反 |
| TSDF | Truncated Signed Distance Function | 截断符号距离场，只保留表面附近窄带距离，常用于多帧深度融合与网格提取 |
| ESDF | Euclidean Signed Distance Field | 欧氏符号距离场，给出到最近障碍的全局欧氏距离，常用于轨迹优化与安全余量 |
| SDFormat | Simulation Description Format | Gazebo 生态的仿真世界、模型与传感器 XML 规范（文件扩展名常用 `.sdf`） |
| CCD | Continuous Collision Detection | 连续碰撞检测，检查离散轨迹段之间的几何干涉 |

## 同名消歧：Signed Distance Field vs SDFormat

站内不同领域页面同时使用 `SDF` 缩写，阅读与检索时须先区分语境：

| 缩写语义 | 核心对象 | 典型上下文 | 站内主入口 |
|---|---|---|---|
| **Signed Distance Field / Function（有向距离场）** | 空间标量场 $\phi(\mathbf{x})$ | 避障规划、人体/灵巧手穿模惩罚、视触觉表面融合、世界模型距离图 | 本页、[Collision Distance Optimization](./collision-distance-optimization.md)、[具身感知六种空间表征](./embodied-perception-six-spatial-representations.md) |
| **SDFormat（Simulation Description Format，`.sdf`）** | XML 机器人与世界描述文件 | Gazebo 世界物理、多模型嵌套、显式 `<frame>`、闭链与原生传感器 | [URDF vs MJCF vs SDFormat vs OpenUSD](../comparisons/urdf-vs-mjcf-vs-sdf-vs-openusd.md)、[SDFormat 官方规范归档](../../sources/sites/sdformat_official_spec.md) |

## 为什么重要

- **把几何干涉变成可微信号**：二值碰撞检测只回答“是否相交”，无法在穿透或贴近时提供梯度；有向距离场在非退化区域提供指向脱离表面的法向梯度，使轨迹优化（如 TrajOpt）、扩散采样引导（如 [Arm-Aware Guided Dexterous Grasp Generation](../entities/paper-arm-aware-dexgrasp.md)）与全身控制正则（如 [DART Control](../methods/dart-control.md)）能直接把避障与防穿模写进目标函数或约束。
- **连接感知重建与规划控制**：同一三维几何在感知侧常以截断距离场 **TSDF** 做多帧深度/触觉融合与表面提取（如 [YCB-Sight](../entities/dataset-ycb-sight.md)），在规划侧转换为全局 **ESDF** 评估安全余量。

## 核心机制与数学形式

对封闭区域 $\Omega \subset \mathbb{R}^3$ 及其边界表面 $\partial\Omega$，常见外正内负约定下的有向距离函数定义为：

$$
\phi(\mathbf{x}) =
\begin{cases}
+\inf_{\mathbf{y} \in \partial\Omega} \|\mathbf{x} - \mathbf{y}\|_2, & \mathbf{x} \notin \Omega \\
0, & \mathbf{x} \in \partial\Omega \\
-\inf_{\mathbf{y} \in \partial\Omega} \|\mathbf{x} - \mathbf{y}\|_2, & \mathbf{x} \in \operatorname{int}(\Omega)
\end{cases}
$$

- **变量说明**：$\mathbf{x}$ 为三维空间查询点；$\Omega$ 为物体内部体积，$\partial\Omega$ 为物体边界表面，$\operatorname{int}(\Omega)$ 为内部区域；$\|\mathbf{x} - \mathbf{y}\|_2$ 为欧氏距离；$\phi(\mathbf{x})$ 在外部取正值（分离间隙）、表面取零、内部取负值（穿透深度）。
- **程函性质（Eikonal）**：在几乎处处可微（远离中轴线 / 割迹）的区域，梯度满足 $\|\nabla \phi(\mathbf{x})\|_2 = 1$，且 $\nabla \phi(\mathbf{x})$ 指向最近表面点的外法向。
- **离散化与点云直接查询**：传统工程常以体素网格存储 TSDF/ESDF；对于离散点云，也可通过局部环面拟合与卷积距离直接做无体素点查询（见 [Points as Tori（PAT）](../entities/paper-points-as-tori.md)）。

```mermaid
flowchart LR
    Src["几何输入：Mesh / 深度图 / 点云 / 触觉"] --> Form["距离场构建"]
    Form --> TSDF["TSDF（表面窄带，重融合与网格提取）"]
    Form --> ESDF["ESDF（全局距离，重安全余量与梯度）"]
    Form --> Point["无体素点云 SDF / 神经 SDF"]
    TSDF --> Use1["表面重建与视触觉融合"]
    ESDF --> Use2["轨迹避障优化与穿模惩罚"]
    Point --> Use3["灵巧抓取引导与形变建模"]
```

## 工程实践

- **接入距离场查询前先做符号与单位三点校验**：用已知“明确分离、刚接触、已穿透”三组几何样本实测接口返回值与梯度方向，避免把“内负外正”与“内正外负”接反。
- **按任务拆分 TSDF 与 ESDF**：表面重建与视触觉融合仅需截断窄带 TSDF；轨迹避障、安全余量与扩散采样引导须使用全局 ESDF 或无体素点云 SDF，并在离散路径节点之外补充连续碰撞检测（CCD）。
- **`.sdf`（SDFormat）仿真描述文件校验**：编辑 Gazebo 世界或模型描述时注意默认关节轴为 `0 0 1`（不同于 URDF 的 `1 0 0`），并使用 `libsdformat` 校验 `<sdf version="...">` 与显式 `<frame>` 参考系。

## 常见误区或局限

- **符号约定不统一**：部分图形学与神经网络文献使用“内负外正”，而部分优化器或控制器按“内正外负”或仅提供非负凸集合距离（如 Boyd & Vandenberghe §8.2 的普通集合距离不度量穿透深度，TrajOpt §4 需用分离距离减最小脱离平移量构造有符号距离）。接入任何 SDF 查询库前必须用分离、刚接触、已穿透三组样本实测符号与单位。
- **TSDF 与 ESDF 不可混用**：TSDF 在截断带外值恒定且梯度为零，不能直接用于远距避障或全局安全余量估计。
- **中轴线与体素分辨率限制**：在多面共距的中轴线（medial axis）附近梯度不连续或跳变；固定体素网格还会受分辨率限制，薄壁结构可能被体素采样漏掉，需要配合连续碰撞检测（CCD）核验。

## 与其他页面的关系

- [Collision Distance Optimization](./collision-distance-optimization.md)：讨论如何把最小距离与 SDF 写成 TrajOpt、NMPC 和 CBF 中的硬约束或软惩罚。
- [具身感知中的六种空间表征](./embodied-perception-six-spatial-representations.md)：拆解占据栅格、TSDF 与 ESDF 在感知与规划栈中的层级分工。
- [URDF vs MJCF vs SDFormat vs OpenUSD](../comparisons/urdf-vs-mjcf-vs-sdf-vs-openusd.md)：覆盖仿真描述格式 **SDFormat（`.sdf`）** 的完整横向对比。

## 参考来源

- [TrajOpt 与凸集合距离归档](../../sources/papers/trajopt-and-convex-set-distance-collision-sections.md)（凸集无符号距离与有符号穿透距离的区分及近似梯度边界）
- [具身感知六种空间表征归档](../../sources/blogs/wechat_shenlan_six_spatial_representations_embodied_perception.md)（TSDF 与 ESDF 物理量及感知/规划层级分工）
- [Points as Tori 项目页归档](../../sources/sites/points-as-tori.md)（点云无体素有符号距离查询）
- [SDFormat 官方规范归档](../../sources/sites/sdformat_official_spec.md)（同名缩写 SDFormat 一手 XML 规范）

## 关联页面

- [Collision Distance Optimization](./collision-distance-optimization.md)
- [具身感知中的六种空间表征](./embodied-perception-six-spatial-representations.md)
- [DART Control](../methods/dart-control.md) — 在人体–场景轨迹生成中输入场景 SDF 并施加穿模惩罚
- [Arm-Aware Guided Dexterous Grasp Generation](../entities/paper-arm-aware-dexgrasp.md) — 推理时接入环境 SDF 约束引导灵巧抓取采样
- [Spotlight-WAM](../entities/paper-spotlight-wam.md) — 世界动作模型中对有符号距离图（SDF）的表征
- [YCB-Sight](../entities/dataset-ycb-sight.md) — 使用 SDF 统一融合全局视觉点云与局部触觉点云
- [NPHM](../entities/paper-nphm.md) — Canonical SDF 与身份潜码结合的三维头部几何建模
- [Points as Tori（PAT）](../entities/paper-points-as-tori.md) — 面向点云的无体素快速有符号距离估计
- [URDF vs MJCF vs SDFormat vs OpenUSD](../comparisons/urdf-vs-mjcf-vs-sdf-vs-openusd.md) — 同名缩写 SDFormat（`.sdf`）格式对比
- [CAD-Skills](../entities/cad-skills.md) — 机器人描述工作流中 `sdf` skill（SDFormat）的调用语境
- [仿真物理保真度](../queries/simulation-physics-fidelity.md) — 仿真碰撞几何体、接触刚度与体素/网格离散精度的保真边界
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 深度融合与几何重建层级中 TSDF/ESDF 的选型位置

## 推荐继续阅读

- [SDFormat 官方规范主页](http://sdformat.org/) 与 [`gazebosim/sdformat`](https://github.com/gazebosim/sdformat) — 核对 Gazebo `.sdf` 仿真描述格式
- [Points as Tori 官方项目页](https://nzfeng.github.io/research/PointsAsTori/index.html) — 点云卷积有符号距离方法与实现

---
type: concept
tags: [optimization, collision-avoidance, motion-planning, signed-distance, safety]
status: complete
updated: 2026-12-12
summary: "碰撞距离计算：将几何碰撞检测表述为优化或距离场查询，是 TrajOpt、NMPC 与 cuRobo 类 GPU 规划的核心子问题。"
original: ../../sources/papers/trajopt-and-convex-set-distance-collision-sections.md
sources:
  - ../../sources/papers/trajopt-and-convex-set-distance-collision-sections.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
related:
  - ./sdf.md
  - ../entities/curobo.md
  - ../entities/paper-points-as-tori.md
  - ../concepts/safety-filter.md
  - ../methods/smooth-navigation-path-generation.md
  - ../concepts/constrained-optimization.md
---

# Collision Distance Optimization（碰撞距离优化）

**碰撞距离优化**：求机器人构型 $q$ 与障碍物之间 **最小距离** 或 **有符号距离（SDF）**，并在 TrajOpt / NMPC 中作为不等式 $d(q) \ge d_{\min}$ 或软惩罚项；高效实现是 GPU 运动规划（如 [cuRobo](../entities/curobo.md)）的关键。

## 一句话定义

> 规划不仅要「路径短」，还要「离障碍够远」——碰撞距离把几何安全变成可微/可优化的约束或代价。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDF | Signed Distance Field | 有符号距离场，内外侧符号相反 |
| NLP | Nonlinear Programming | 轨迹级碰撞约束形成 NLP |
| NMPC | Nonlinear Model Predictive Control | 在线避障约束 |
| CBF | Control Barrier Function | 用距离构造安全不变集 |
| GPU | Graphics Processing Unit | 批量 SDF / 碰撞并行查询 |
| CCD | Continuous Collision Detection | 检查离散构型之间的整段动作 |
| OBB | Oriented Bounding Box | 随对象定向的包围盒 |

## 为什么重要

二值碰撞只能告诉你候选是否越界；距离还能给出间隙，并在非退化构型附近帮助规划器找更新方向。轨迹节点均无碰撞也不意味着执行插值时无碰撞。

## 核心机制

固定构型下，可将两物体表为点集，求两集合上的最近点对。Boyd 与 Vandenberghe §8.2 的普通集合距离非负；多面体之间的欧氏目标平方后可写成凸二次规划。两物体重叠时普通距离为零，不描述穿透深度。TrajOpt §4 用分离距离减最小脱离平移量构造有符号距离；本文按**分离为正**的约定使用，不假定所有后端、场查询或库采用同一个符号。

当最近点与接触法向局部稳定时，沿法向投影最近点对的运动雅可比可线性化距离。最近点跳变或面–面等退化接触时不可把这个线性化当作可靠的全局梯度。

## 工程实践

- 先用三组已知关系检查后端的间隙单位、符号与接触阈值：明确分离、刚接触、已穿透。然后用独立检查验证规划器最终插值后的轨迹，不要只相信优化器报告。
- 复核障碍对与机器人自碰撞对的覆盖范围，分别记录离散节点的最小间隙、连续路径的最小间隙和检查时延。不把软碰撞罚项、线性化或体素分辨率当安全证明。

## 核心结构

### 距离查询

- **简单几何体距离**：球或胶囊可用解析或低成本几何查询；定向盒可用凸体距离查询。
- **Mesh / SDF 场**：预计算体素或 GPU 查表；点云可直接距离化见 [Points as Tori（PAT）](../entities/paper-points-as-tori.md)
- **连续碰撞检测（CCD）**：轨迹段上最小距离

### 进入优化

| 形式 | 用法 |
|------|------|
| 硬约束 $d(q_k) \ge d_{\min}$ | NMPC / 轨迹优化 |
| 软惩罚 $\sum \max(0, d_{\min}-d)^2$ | 软约束；具体罚函数随方法而变 |
| 线性化约束 | 凸 MPC 子问题 |

## 机器人中的用法

- **TrajOpt 与 cuRobo：** 前者原论文使用凸体有符号距离与 hinge 惩罚、并考虑扫掠区；后者的批量碰撞查询、距离场类型和优化器取决于相应版本，不能将二者算法混同。
- **Safety Filter / CBF**：距离或其 Lie 导数构造 barrier（见 [Safety Filter](./safety-filter.md)）
- **课程 5.5 实践**：复杂障碍环境安全导航 = 距离约束 + 路径优化

## 机制与关系图

```mermaid
flowchart LR
    Input["机器人构型 q 与环境几何障碍"] --> Query["距离查询方式"]
    Query --> Prim["Primitive 闭式距离 (球/胶囊/OBB)"]
    Query --> SDF["Mesh / GPU 体素 SDF 或点云距离化"]
    Query --> CCD["轨迹段连续碰撞检测 (CCD)"]
    Prim --> Dist["最小距离 d(q) 与距离梯度"]
    SDF --> Dist
    CCD --> Dist
    Dist --> Opt1["硬不等式 d(q_k) >= d_min (NMPC / 轨迹优化)"]
    Dist --> Opt2["软惩罚：将低于间隙阈值的量纳入目标"]
    Dist --> Opt3["构造安全集 h(x) = d(x) - d_safe (CBF / Safety Filter)"]
```

## 常见误区与局限

- **距离可微 everywhere**：非光滑处需 smoothing 或 subgradient。
- **只查离散点**：节点安全仍可能在段内碰撞。仅平移的凸体可用首尾形状凸包描述线性扫掠；叠加转动后原凸包可能低估体积，须保守扩大或另行检查。TrajOpt 实验没有使用论文给出的转动修正项，不宜外推为通用安全保证。
- **SDF 分辨率**：过粗导致「假安全」。

## 关联页面

- [SDF：有向距离场](./sdf.md) — 有向距离场数学定义、TSDF/ESDF 区分及符号约定
- [cuRobo](../entities/curobo.md)
- [Smooth Navigation Path Generation](../methods/smooth-navigation-path-generation.md)
- [Convex Relaxation in Robotics](../methods/convex-relaxation-robotics.md)
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md)

## 参考来源

- [集合距离与 TrajOpt 碰撞约束原文](../../sources/papers/trajopt-and-convex-set-distance-collision-sections.md)

- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 3 章 3.7、第 5 章 5.5

## 推荐继续阅读

- [Safety Filter](./safety-filter.md)
- [CLF-CBF in WBC](../queries/clf-cbf-in-wbc.md)

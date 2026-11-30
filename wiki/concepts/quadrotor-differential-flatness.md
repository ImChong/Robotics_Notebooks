---
type: concept
tags: [quadrotor, differential-flatness, trajectory-optimization, geometric-control, drone-racing]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-drone-racing.md
  - ../methods/trajectory-optimization.md
  - ../comparisons/rl-vs-geometric-control.md
  - ../entities/paper-rl-vs-gc.md
  - ../entities/paper-mighty-hermite-spline-trajectory-planning.md
  - ../formalizations/unit-quaternion-so3.md
  - ../formalizations/lie-group-rigid-body-motions.md
sources:
  - ../../sources/papers/foehn_2021_time_optimal_quadrotor_cpc.md
  - ../../sources/papers/hanover_2024_autonomous_drone_racing_survey.md
  - ../../sources/papers/leveling_playing_field_rl_vs_gc_arxiv_2506_17832.md
original:
  - ../../sources/papers/foehn_2021_time_optimal_quadrotor_cpc.md
  - ../../sources/papers/hanover_2024_autonomous_drone_racing_survey.md
  - ../../sources/papers/leveling_playing_field_rl_vs_gc_arxiv_2506_17832.md
summary: "四旋翼微分平坦性允许用三维位置与偏航角 [x, y, z, psi] 的四阶导数代数还原完整姿态、角速度与推力，是多项式/样条敏捷规划与 DFBC 几何控制的基石；但在单桨推力饱和 [T_min, T_max] 与高速 BEM 空气阻力边界处必须转向全状态约束规划或 RL。"
---

# 四旋翼微分平坦（Quadrotor Differential Flatness）

**四旋翼微分平坦** 指在无强非线性气动阻力和刚体近标称假设下，全 6-DoF 四旋翼的全部姿态矩阵 \(R \in SO(3)\)、机体系角速度 \(\boldsymbol{\omega}\)、总推力 \(f_T\) 乃至四桨控制矩，均可通过四个低维平坦输出及其有限阶时间导数无积分代数还原。

## 一句话定义

> 只要给定平滑三维轨迹与偏航曲线 \(\boldsymbol{\sigma}(t) = [x(t), y(t), z(t), \psi(t)]^\top\)，四旋翼的全部姿态、角速度、角加速度与期望推力都由加速度、加加速度（Jerk）与加加加速度（Snap）唯一代数确定。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DFBC | Differential-Flatness Based Control | 利用平坦前馈加 \(SE(3)\) 误差反馈的经典几何控制器 |
| Snap | Fourth time derivative of position | 位置四阶导数 \(\mathbf{p}^{(4)}\)，直接对应四旋翼期望角加速度 |
| Jerk | Third time derivative of position | 位置三阶导数 \(\mathbf{p}^{(3)}\)，决定机体系期望角速度 \(\boldsymbol{\omega}_d\) |
| CPC | Complementary Progress Constraints | Foehn 等提出的避开平坦多项式近似的时间最优全状态 NLP 方法 |
| BEM | Blade Element Momentum | 叶素动量高阶气动模型，用于突破高速平坦性阻力简化假设 |

## 为什么重要

- **规划维度剧降与凸化基础：** 将原本非凸强耦合的 \(SE(3)\) 刚体规划转化为在无约束或半空间安全走廊（SFC）内的低维多项式/B-spline/Hermite 优化（如最小 Snap QP、[EGO-Planner](../entities/ego-planner-swarm.md)、[MIGHTY](../entities/paper-mighty-hermite-spline-trajectory-planning.md)），实现毫秒级在线重规划。
- **公平前馈参考的理论核心：** 如 UPenn [RL vs GC](../entities/paper-rl-vs-gc.md) 所示，如果给几何控制器（DFBC）去掉基于平坦性算出的前馈加速度与期望角速度/角加速度 \(\ddot{\mathbf{p}}_d, \boldsymbol{\omega}_d, \dot{\boldsymbol{\omega}}_d\)，解析控制器在高速敏捷轨迹上就会系统性落后，因此理解平坦映射是正确搭设竞速内环与公平比对 RL 的前提。

## 核心原理

```mermaid
flowchart LR
  Flat["平坦输出 sigma = [p(t), psi(t)]<br/>及其阶导 v, a, j (Jerk), s (Snap)"] --> Acc["总加速度合矢量 a + g*e3"]
  Acc --> Zb["机体推力主轴 zB = (a + g*e3) / ||a + g*e3||"]
  Flat --> Xc["参考航向轴 xC = [cos(psi), sin(psi), 0]"]
  Zb --> Rot["构造正交姿态 R in SO(3)"]
  Xc --> Rot
  Flat --> Omega["由 Jerk 正交投影解析求角速度 omega"]
  Flat --> Alpha["由 Snap 正交投影解析求角加速度 omega_dot"]
  Rot & Omega & Alpha --> Tau["经刚体欧拉方程与混控还原四桨推力 [T1, T2, T3, T4]"]
```

1. **姿态 \(R = [\mathbf{x}_B, \mathbf{y}_B, \mathbf{z}_B] \in SO(3)\) 重建：** 设机体垂向推力方向 \(\mathbf{z}_B = (\ddot{\mathbf{p}} + g\mathbf{e}_3)/\|\ddot{\mathbf{p}} + g\mathbf{e}_3\|\)（当总推力非零且远离倒飞自由落体奇异点时），再由期望偏航构建水平向量 \(\mathbf{x}_C = [\cos\psi, \sin\psi, 0]^\top\) 施以叉积正交化，即唯一得到机体系朝向。
2. **角速度与推力–力矩：** 对力平衡方程求一阶与二阶时间导数，可把 \(\boldsymbol{\omega}\) 解析写成 \(\mathbf{p}^{(3)}\) 与 \(\dot{\psi}\) 的代数函数，而滚转/俯仰控制力矩正比于惯量矩阵乘角加速度，从而依赖最高到四阶导数 **Snap (\(\mathbf{p}^{(4)}\))**。

### 竞速极限下微分平坦为何被打破？

Science Robotics 2021（CPC）与 IEEE T-RO 2024 ADR Survey 揭示了高推重比竞速中限制纯平坦规划的三大物理真相：
- **单桨执行器耦合非凸性：** 物理受限于四个独立桨叶推力区间 \(T_i \in [T_{\min}, T_{\max}]\)。要一边急刹或陡转弯一边做高速滚转（Split-S），可用合力矢空间并非各向同性的椭球，而最小 Snap/Jerk 多项式无法直接表征这种旋转依存的多面体约束。
- **高速非平行气动阻力：** 当飞行速度突破 10–30 m/s 时，旋翼诱导入流垂直阻力（blade flapping / induced drag）与机体压差阻力不再与速度呈简单各向同性线性关系；虽在理论上若阻力只随线性比例则可保留修正平坦性，但高阶非线性 BEM 耦合仍会引入显著残差前馈失配。
- **低/负合推力奇异点：** 若轨迹要求瞬时 \(\|\ddot{\mathbf{p}} + g\mathbf{e}_3\| \to 0\)（如零推力抛物线俯冲），映射轴 \(\mathbf{z}_B\) 定义奇异、偏航失去局部可控性。

## 工程实践

- **日常导航与 10–15 m/s 级穿障：** 采用平坦性配合五次 Hermite 样条（[MIGHTY](../entities/paper-mighty-hermite-spline-trajectory-planning.md)）或 MINCO + DFBC 几何跟踪，可获得最高求解速度与毫秒级闭环响应。
- **贴物理边界的绝对最快单圈竞速：** 参考轨迹应改由 6-DoF 全状态优化（如 **CPC**, `uzh-rpg/rpg_time_optimal`）生成，或干脆采用直接针对门框进度优化的 DRL 策略（如 [Swift](../entities/paper-swift-drone-racing.md)）绕开预设多项式时间分配限制。
- **飞控衔接：** 为 [PX4](../entities/px4-autopilot.md) 或 [Betaflight](../entities/betaflight.md) 下发 CTBR / 全姿态设定点时，务必同步下发平坦性算出的前馈角速度 \(\boldsymbol{\omega}_{\text{ff}}\)，而非仅给位置或姿态角设定点。

## 局限与风险

- **奇异状态风险：** 近零推力倒飞或垂直自由落体段存在几何奇异，需要在规划与几何控制器里加小范数保护与兜底姿态策略。
- **对四阶导数噪声敏感：** 直接对感知误差或离散航点做高阶差分来反算 Snap 前馈极易放大高频抖振，必须从显式可微样条直接解析求导。
- **桨叶饱和触发失稳：** 若平坦规划给的 \(\boldsymbol{\omega}, \dot{\boldsymbol{\omega}}\) 配合较大总推力，混控后单桨极易触顶/触底饱和，导致滚转或偏航轴优先级失控（需配合控制分配饱和优先级处理）。

## 关联页面

- [自主无人机竞速](../tasks/autonomous-drone-racing.md) — 四旋翼竞速全局任务与算法图谱
- [轨迹优化](../methods/trajectory-optimization.md) — 基于平坦性的光滑规划 vs 全状态非凸规划
- [RL vs 几何控制对比](../comparisons/rl-vs-geometric-control.md) — 平坦前馈缺失如何扭曲学术界对 RL/GC 的比较
- [MIGHTY 五次 Hermite 样条规划器](../entities/paper-mighty-hermite-spline-trajectory-planning.md) — 保留局部导数控制权的现代平坦规划代表
- [单位四元数与 SO(3)](../formalizations/unit-quaternion-so3.md) — 无万向节锁姿态描述基础

## 参考来源

- [foehn_2021_time_optimal_quadrotor_cpc.md](../../sources/papers/foehn_2021_time_optimal_quadrotor_cpc.md) — Foehn et al., *Time-Optimal Planning for Quadrotor Waypoint Flight* (Science Robotics 2021)
- [hanover_2024_autonomous_drone_racing_survey.md](../../sources/papers/hanover_2024_autonomous_drone_racing_survey.md) — Hanover et al., *Autonomous Drone Racing: A Survey* (IEEE T-RO 2024)
- [leveling_playing_field_rl_vs_gc_arxiv_2506_17832.md](../../sources/papers/leveling_playing_field_rl_vs_gc_arxiv_2506_17832.md) — Kunapuli et al., *Leveling the Playing Field* (RSS 2025)

## 推荐继续阅读

- [AI 竞速无人机纵深路线（depth-drone-racing）](../../roadmap/depth-drone-racing.md)
- Mellinger & Kumar, *Minimum Snap Trajectory Generation and Control for Quadrotors* (ICRA 2011)
- Lee, Leok & McClamroch, *Geometric tracking control of a quadrotor UAV on SE(3)* (CDC 2010)

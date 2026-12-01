---
type: concept
tags: [mujoco, mjcf, contact-dynamics, simulation, constraint-solver, sim2real]
topic: [simulation]
status: complete
updated: 2026-12-01
original:
  - ../../sources/papers/mujoco_reading_official_docs_computation_overview.md
sources:
  - ../../sources/papers/mujoco_reading_official_docs_computation_overview.md
  - ../../sources/repos/mujoco.md
related:
  - ../entities/mujoco.md
  - ./mjcf.md
  - ./contact-dynamics.md
  - ./armature-modeling.md
  - ../queries/simulation-physics-fidelity.md
  - ../queries/contact-wrench-closed-loop.md
  - ../entities/g1-pushrod-ankle-closed-loop-modeling.md
  - ../entities/paper-g1-compliant-surface-standup.md
  - ../../roadmap/depth-robot-modeling-digital-twin.md
summary: "solref 与配套的 solimp 是 MuJoCo 软约束求解器的核心参数对：通过参考加速度的弹簧–阻尼模型与位置依赖阻抗 d，决定接触、关节限位与闭链等式约束的刚度、阻尼、稳态穿透深度及可微性。"
---

# solref（MuJoCo 约束参考加速度与软硬度参数）

**`solref`（Solver Reference Parameters）** 与配套的 **`solimp`（Solver Impedance Parameters）** 是 [MuJoCo](../entities/mujoco.md) 物理引擎和 [MJCF](./mjcf.md) 描述格式中控制所有约束（接触、关节/肌腱限位、闭链等式约束、干摩擦损失）软硬度与能量耗散行为的参数对。

## 一句话定义

**`solref` 通过两维参数指定约束误差恢复的弹簧–阻尼参考加速度（时间常数与阻尼比，或直接刚度与阻尼），并与阻抗参数 `solimp` 一起决定 MuJoCo 凸软约束的穿透量、弹跳与数值稳定性。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MJCF | MuJoCo XML Format | MuJoCo 原生模型格式，在 geom / joint / equality / pair 上直接配置 `solref` / `solimp` |
| LCP | Linear Complementarity Problem | 经典硬接触互补问题；MuJoCo 用带 `solref` / `solimp` 的凸软约束替代之 |
| QP | Quadratic Programming | 约束求解在主/对偶空间等价的凸优化（二次规划 / 锥规划）形式 |
| SysID | System Identification | 系统辨识，将真机表面柔度或闭链弹性反演回 `solref` / `solimp` |
| Sim2Real | Simulation to Real | 仿真到真机迁移；接触软度失配是落地冲击与软地面差异的常见来源 |

## 为什么重要

- **区别于硬接触引擎的核心物理旋钮**：MuJoCo 不求解严格互补的硬接触 LCP，而是将接触与约束写为可解析求逆的凸优化软约束；`solref` 决定「约束被违反时以多快、多大的阻尼拉回」，直接控制足地冲击反弹、物体表面柔度与关节限位边界。
- **连接数值稳定性与物理真实度**：同一套动力学方程下，`solref` 过硬且时间步长过大时容易诱发接触振铃或发散；过软则导致明显穿模或静态下沉，从而扭曲策略学到的接触力分布。
- **Sim2Real 与可微优化的接口**：软地面/柔顺接触任务（如软垫起身）依赖调小刚度与扩大穿透区模拟材料柔度，而基于梯度的轨迹优化（如 `d0=0` 设置与 `o_solref` contact override continuation）依赖阻抗与参考加速度的光滑性。

## 核心原理与机制

依据 [MuJoCo 官方文档 Computation 与 Modeling 章](../../sources/papers/mujoco_reading_official_docs_computation_overview.md)：

1. **软约束近似动力学方程**：对于约束违反量（穿透深度或等式残差）$r$ 与速度 $v = \dot r$，约束求解器通过阻抗 $d \in (0, 1)$（`solimp`，内部夹紧在 $[0.0001, 0.9999]$）和参考加速度 $a_{\text{ref}} = -b v - k r$（`solref`），使约束空间呈现近似二阶动力学：
   $$a + d \cdot (b v + k r) = (1 - d)\, a_{\text{unc}}$$
   其中 $a$ 为有约束加速度，$a_{\text{unc}}$ 为无约束加速度，$b$、$k$ 由 `solref` 导出。
2. **两种参数格式**：
   - **标准正值格式 `(timeconst, dampratio)`**（默认 `(0.02, 1)`）：以时间常数 $\tau$ 与阻尼比 $\zeta$ 表达虚拟弹簧–阻尼（`dampratio = 1` 对应临界阻尼，几乎不反弹）。默认开启 `refsafe` 保护机制，强制要求 `timeconst >= 2 * timestep`，防止相对步长过硬引起数值震荡。
   - **直接负值格式 `(-stiffness, -damping)`**：两个分量为非正数时直接表示刚度与阻尼（例如官方弹性碰撞示例 `solref="-1000 0"` 可将阻尼设为 0 以获得完全弹性反弹）。
3. **阻抗 `solimp` 与光滑可微性**：`solimp` 默认 `(0.9, 0.95, 0.001, 0.5, 2)`（对应 $d_0, d_{\text{width}}, \text{width}, \text{midpoint}, \text{power}$），描述阻抗 $d$ 随违反量 $r$ 从 $d_0$ 到 $d_{\text{width}}$ 的 Sigmoid 过渡。当 $r=0$ 处的初始阻抗设为 **$d_0 = 0$** 时，接触刚建立瞬间的约束力连续过渡，接触/限位动力学光滑可微。
4. **摩擦维度与摩擦损失（`r ≡ 0`）**：切向摩擦维度与关节干摩擦损失没有位置残差（$r \equiv 0$），因此阻抗恒定为 $d_0$、`solref` 中的 `dampratio` 被忽略，约束表现为一阶指数衰减（纯阻尼，无弹簧恢复）。
5. **双体接触参数混合与全局覆盖**：当两个碰撞 `<geom>` 的参数不同时，按 `priority` 与 `solmix` 合成——同优先级下 `solref` 与 `solimp` 按 `solmix` 加权平均；但只要任一方使用非正数的直接格式，改为逐元素取最小值。此外，开启 contact override flag 后，可用全局 `o_solref`、`o_solimp` 与 `o_margin` 覆盖所有接触，常用于轨迹优化早期做 continuation（先让接触远距离柔和起作用，再逐步收紧）。

```mermaid
flowchart LR
    P["约束残差 r 与速度 v<br/>(穿透 / 限位 / 等式约束)"] --> M{"参数格式与混合"}
    M -->|"正值 (timeconst, dampratio)"| POS["refsafe 校验 timeconst >= 2*dt<br/>计算弹簧-阻尼参考 b, k"]
    M -->|"负值 (-stiffness, -damping)"| NEG["直接指定刚度与阻尼<br/>(支持零阻尼弹性碰撞)"]
    M -->|"摩擦维度 r ≡ 0"| FRI["忽略 dampratio<br/>一阶指数阻尼衰减"]
    POS --> IMP["solimp: 随 r 变化生成阻抗 d ∈ [0.0001, 0.9999]"]
    NEG --> IMP
    FRI --> IMP
    IMP --> SOL["凸约束求解 (Newton / CG / PGS)<br/>a + d(bv + kr) ≈ (1 - d)a_unc"]
    SOL --> OUT["输出约束力 f 与稳定接触/闭链运动"]
```

## 工程实践

- **步长联动调参**：使用正值格式时，确保 `timeconst` 至少为仿真步长 `timestep` 的 2 倍（若保持默认 `0.02` s，步长不应超过 `0.01` s；更小步长才支撑更硬的接触响应）。
- **软地面与柔顺接触建模**：在仿真中近似海绵、草地等可变形支撑面时，可提高 `solref` 的 `timeconst`（降低等效刚度）并扩大 `solimp` 的穿透过渡宽度。例如 [G1 软地面参考引导起身](../entities/paper-g1-compliant-surface-standup.md) 在二阶段课程中将默认硬地参数切换为 `solref=(0.1, 1)`、`solimp=(0.0, 0.95, 0.02)`（报告最大穿透约 40 mm），迫使起身策略适应支撑力延迟与下陷。
- **闭链与 `mocap` 焊死约束调优**：
  - 在 [G1 推杆踝闭链 MuJoCo 建模](../entities/g1-pushrod-ankle-closed-loop-modeling.md) 中，两条 `<equality>`（`tendon` 或 `connect`）的 `solref` 与 `solimp` 共同控制闭环杆长误差允许度与数值收敛性。
  - 官方文档建议：若需让 `mocap="true"` 刚体参与稳定接触，应额外挂一个普通 `<body>` 并用 `<equality><weld>` 连接，再通过 `weld` 的 `solref` / `solimp` 权衡跟踪刚度与接触让位。
- **正逆动力学诊断**：若怀疑 `solref` / `solimp` 引发穿模、抖动或力尺度异常，可开启 `fwdinv` 标志比对正向与逆向动力学残差；若模型偏离初始姿态 `qpos0` 较远或存在复杂闭链/轻杆，可启用 `diagexact` 在运行时精确计算对角阻抗近似。

## 局限与风险

- **稳态慢滑移（椭圆摩擦锥固有行为）**：由于摩擦维度在 MuJoCo 中纯阻尼无位置残差，即使调大刚度或摩擦系数，持续切向载荷下物体仍可能出现非零稳态滑移速度；官方文档将其标为预期行为，需结合 `impratio` 与 `noslip_iterations` 抑制（后者不对应单一凸优化目标，复杂多接触下偶发不稳）。
- **混合非正参数的隐式切换**：在 `<geom>` 上使用负数 `solref` 做局部弹性碰撞时，若另一侧默认采用正值格式，混合规则会整体切回逐元素取小而非 `solmix` 加权，易导致意料之外的极硬或极软接触。
- **`qpos0` 编译期对角近似失准**：约束阻抗默认基于 `qpos0` 处的质量矩阵对角近似；各向异性惯量显著或运动幅值较大时可能出现 `badqacc` 或穿透增大，需要缩小步长或启用 `diagexact`。

## 关联页面

- [MuJoCo（物理引擎）](../entities/mujoco.md) — 凸软约束求解器（Newton / CG / PGS）与管线总览
- [MJCF（MuJoCo XML 模型格式）](./mjcf.md) — `<geom>`、`<joint>`、`<equality>`、`<pair>` 与 `<default>` 中的参数声明及混合机制
- [Contact Dynamics（接触动力学）](./contact-dynamics.md) — 硬接触 LCP 与 MuJoCo 凸软接触路线的理论与工程对照
- [Armature 建模](./armature-modeling.md) — 关节对角惯量与接触求解数值稳定性的配合边界
- [仿真物理保真度链路选型指南](../queries/simulation-physics-fidelity.md) — 四层物理保真度链中第 ③ 层接触参数的投入判据
- [接触力旋量闭环](../queries/contact-wrench-closed-loop.md) — 接触物理约束与控制力分配的闭环衔接
- [G1 推杆踝闭链 MuJoCo 建模](../entities/g1-pushrod-ankle-closed-loop-modeling.md) 与 [G1 软地面起身](../entities/paper-g1-compliant-surface-standup.md) — 闭链 `equality` 与软接触 `solref`/`solimp` 的典型工程案例
- [机器人建模与数字孪生纵深路线](../../roadmap/depth-robot-modeling-digital-twin.md#stage-3-动力学闭链执行器与接触建模把能动变成物理真实) — Stage 3 接触建模主线

## 参考来源

- [MuJoCo 官方文档通读（Overview / Computation / Modeling 三章）](../../sources/papers/mujoco_reading_official_docs_computation_overview.md) — 基于 Computation 章与 Modeling 章（Solver parameters、Contact parameters 与 override、MoCap、Tips and tricks）的公式与参数规则核对
- [MuJoCo 官方仓库归档](../../sources/repos/mujoco.md) — 求解器与 MJCF 编译器实现入口

## 推荐继续阅读

- [MuJoCo Computation 官方文档（Solver Parameters）](https://mujoco.readthedocs.io/en/stable/computation/index.html#solver-parameters)
- [MuJoCo Modeling 官方文档（Solver & Contact Parameters）](https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters)

---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "1410.1465"
summary: "标准 EKF 在非线性系统上把动力学「就地线性化」，线性化质量取决于当前估计，估计一偏、线性化就坏、滤波就可能发散。本文从确定性观测器的视角重新审视 不变 EKF（InEKF）：作者定义了一类「群仿射（group-affine）」系统，证明在这类系统上，建立在李群上的估计误差演化是自治的（不依赖具体轨迹/估计），并且满足精确的对数线性微分方程；由此推出 InEKF 在标准可观测性条件下局部渐近收敛——也就是说它是一个有理论保证的「稳定观测器」，而经典 EKF 没有这种保证。"
original: ../../sources/papers/humanoid_pnb_the-invariant-extended-kalman-filter-as-a-stable.md
sources:
  - ../../sources/papers/humanoid_pnb_the-invariant-extended-kalman-filter-as-a-stable.md
related:
  - ../overview/paper-notebook-category-09-state-estimation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# The Invariant Extended Kalman Filter as a Stable Observer

**The Invariant Extended Kalman Filter as a Stable Observer** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：09_State_Estimation），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

标准 EKF 在非线性系统上把动力学「就地线性化」，线性化质量取决于当前估计，估计一偏、线性化就坏、滤波就可能发散。本文从确定性观测器的视角重新审视 不变 EKF（InEKF）：作者定义了一类「群仿射（group-affine）」系统，证明在这类系统上，建立在李群上的估计误差演化是自治的（不依赖具体轨迹/估计），并且满足精确的对数线性微分方程；由此推出 InEKF 在标准可观测性条件下局部渐近收敛——也就是说它是一个有理论保证的「稳定观测器」，而经典 EKF 没有这种保证。

## 英文缩写速查

| 缩写 | 全称 | 解释 |
|---|---|---|
| EKF | Extended Kalman Filter | 扩展卡尔曼滤波，对非线性系统在估计点处一阶线性化后套用 KF |
| InEKF / IEKF | Invariant EKF | 不变扩展卡尔曼滤波，状态建模在李群上、用「不变误差」而非欧氏误差 |
| Lie Group | - | 李群，既是群（有乘法/逆）又是光滑流形（如 SO(3)、SE(3)、SE_2(3)） |
| Group-affine | 群仿射 | 一类动力学：其结构使得不变误差的演化与当前状态无关 |
| Log-linear | 对数线性 | 误差在李代数中（经对数映射）的演化满足精确线性微分方程 |
| Left/Right-invariant error | 左/右不变误差 | 用群乘法定义的误差 η = ĝ⁻¹g（左）或 gĝ⁻¹（右），而非 x − x̂ |

## 为什么重要

- **足式状态估计的理论根**：[Contact-Aided InEKF (1904.09251)](https://arxiv.org/abs/1904.09251) 把本文理论落到足式机器人——base 位姿/速度 + 接触点统一建模在 SE_{n+2}(3) 上，正是「群仿射 + 对数线性」的直接应用
- **为何 InEKF 成标配**：MIT Cheetah、Unitree 等的本体感知状态估计器普遍采用 InEKF，根源就是本文给出的「线性化不依赖估计 → 更大收敛域」
- **可观测性洞见**：本文框架下能清楚说明偏航角 / 绝对位置在仅本体感知时不可观，避免 EKF 产生「假修正」
- **学习型滤波的对照基线**：[InEKFormer (2511.16306)](https://arxiv.org/abs/2511.16306)、KalmanNet 等「保留几何骨架 + 网络学难调部分」的工作，保留的正是本文这套李群几何结构

## 流程总览

```mermaid
flowchart TD
    SYS["李群上系统 d/dt χ = f_u(χ)<br/>满足群仿射条件 f(ab) = a f(b) + f(a) b − a f(Id) b"]
    SYS --> T1["Theorem 1：左 / 右不变误差 η<br/>的传播与状态轨迹无关 dη/dt = g_u(η)"]
    T1 --> T2["Theorem 2：对数线性<br/>η = exp(ξ)，dξ/dt = A ξ（任意大误差下精确）"]
    subgraph IEKF["IEKF（连续传播 + 离散观测更新）"]
        P["传播：d/dt χ̂ = f_u(χ̂)；Riccati：dP/dt = A P + P Aᵀ + Q̂"]
        K["增益：S = H P Hᵀ + N̂，L = P Hᵀ S⁻¹"]
        U["更新：χ̂⁺ = χ̂ exp(L·(χ̂⁻¹Y − d))（LIEKF）<br/>或 exp(L·(χ̂Y − d)) χ̂（RIEKF）"]
        P --> K --> U --> P
    end
    T2 --> P
    T2 --> T4["Theorem 4：线性 Kalman 滤波稳定条件（Deyst-Price, Theorem 3）<br/>在真实轨迹上成立 ⇒ IEKF 为渐近稳定观测器"]
    IEKF --> T4
    T4 --> EX["示例：简化小车 (§4)、平坦地球导航 (§5)"]
```

图依据：论文 §2.2–2.3（Theorem 1–2）、§3.1–3.4（IEKF 方程 (36)–(37)、Theorem 3–4）、§4–5 示例。

## 核心机制

1. **群仿射系统的提出**：给出一个清晰的充分条件，刻画「哪些系统能让不变误差演化与状态无关」，把 InEKF 的优势从经验上升为可分析的结构性质。
2. **对数线性性质的证明**：非线性误差在李代数中满足精确线性 ODE，这是把线性收敛理论搬过来的关键桥梁。
3. **稳定观测器的收敛保证**：证明 InEKF 在标准可观测性条件下局部渐近收敛——经典 EKF 缺这一保证。
4. **统一视角**：把移动机器人定位、惯性导航等看似不同的问题，纳入同一套李群 + 不变误差的框架下处理。

方法拆解（深读笔记小节）：不变误差：用群结构定义「差」；群仿射（group-affine）系统：让误差「自治」；对数线性（log-linear）性质；作为稳定观测器的收敛证明；实验验证（示例层面）。

## 工程实践

### 源码运行时序图

官方仓库 `RossHartley/invariant-ekf` 包含可执行模块与脚本入口 `src/InEKF.cpp`、`src/LieGroup.cpp` 与 `src/RobotState.cpp`（检出符号 `removeRowAndColumn, empty, setState`）。

```mermaid
sequenceDiagram
    autonumber
    participant ENT as src/InEKF.cpp
    participant COR as src/LieGroup.cpp
    participant MOD as src/RobotState.cpp
    participant OUT as Checkpoint/Output
    ENT->>COR: Load config & launch pipeline via removeRowAndColumn
    COR->>MOD: Execute core step with empty
    MOD-->>COR: Return intermediate state and predictions
    COR->>OUT: Emit outputs, metrics, or artifacts
```

## 解决什么问题

- **EKF 的一致性 / 收敛性没有保证**：经典 EKF 对非线性系统在「当前估计」处线性化。一旦估计有偏，雅可比就算错，滤波可能「过分自信」甚至发散。这在机器人定位、惯性导航这类大范围运动里尤其致命。 - **不变滤波此前缺乏严格的收敛分析**：人们已经观察到把状态放到李群上、用「不变误差」做 EKF（InEKF）经验上更稳，但**为什么稳、在什么条件下稳**，缺乏统一的理论说明。 - **本文的目标**：把 InEKF 当作**确定性非线性观测器**（先不谈噪声统计，只问「估计会不会收敛到真值」），刻画出一类能享受良好性质的系统，并给出可证明的局部稳定性结论。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 09_State_Estimation |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/The_Invariant_Extended_Kalman_Filter_as_a_Stable_Observer/The_Invariant_Extended_Kalman_Filter_as_a_Stable_Observer.html> |
| arXiv | <https://arxiv.org/abs/1410.1465> |
| 发表 | 2014-10-06 (arXiv v1)，2017 正式发表（IEEE TAC） |
| 源码 | 理论论文，无配套代码（后续 [RossHartley/invariant-ekf](https://github.com/RossHartley/invariant-ekf) 是工程实现参考） |
| 笔记阅读日期 | 2026-06-25 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**这篇的价值不在提出新滤波器，而在给已被经验验证的 InEKF 补上理论地基：定义出「群仿射」这一类系统，证明其不变误差演化与具体轨迹/估计无关，把收敛性从经验上升为可证结论。**

- 真正起作用的是「群仿射 → 对数线性」这条链：误差在李代数中满足精确线性 ODE，才让线性收敛理论可以搬过来，得到标准可观测性条件下的局部渐近收敛——这正是经典 EKF 缺失的保证。
- 适用边界就是群仿射这个充分条件：系统不满足该结构时，误差自治与对数线性性质不再成立，InEKF 相对 EKF 的优势也就失去理论依据。
- 结论是**局部**渐近收敛，且论文以确定性观测器视角展开（先不问噪声统计、只问是否收敛到真值），不能读成「InEKF 全局收敛」或「噪声下最优」。
- 可观测性洞见同样是可用产出：本文框架能说清仅本体感知时偏航角与绝对位置不可观，从而避免 EKF 做出「假修正」。
- 这是纯理论论文、无配套代码；工程落地要看 [Contact-Aided InEKF (1904.09251)](https://arxiv.org/abs/1904.09251) 把 base 位姿/速度与接触点统一建模到 SE_{n+2}(3)，以及 [RossHartley/invariant-ekf](https://github.com/RossHartley/invariant-ekf) 这类实现；学习型滤波（InEKFormer、KalmanNet）保留的也正是这套李群几何骨架。

## 与其他工作对比

- 与 [paper-notebook-category-09-state-estimation](../overview/paper-notebook-category-09-state-estimation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类父节点：[paper-notebook-category-09-state-estimation](../overview/paper-notebook-category-09-state-estimation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [Robot State Estimation Workflow · 机器人状态估计与定位](../methods/robot-state-estimation-workflow.md)：不变扩展卡尔曼滤波（InEKF）为李群上的本体状态估计与足式机器人里程计融合提供理论收敛保证。
- [里程计与激光雷达融合定位](../methods/lidar-odometry-fusion.md)：InEKF 的李群几何与对数线性误差结构是后续多传感器与激光雷达里程计融合滤波的重要理论基础。

## 参考来源

- [humanoid_pnb_the-invariant-extended-kalman-filter-as-a-stable.md](../../sources/papers/humanoid_pnb_the-invariant-extended-kalman-filter-as-a-stable.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/The_Invariant_Extended_Kalman_Filter_as_a_Stable_Observer/The_Invariant_Extended_Kalman_Filter_as_a_Stable_Observer.html>
- 论文：<https://arxiv.org/abs/1410.1465>
- [arXiv PDF](https://arxiv.org/pdf/1410.1465)：已通读方法部分（实验、示例推导与附录证明以略读为准）：§2.2–2.3 群仿射系统与对数线性性质、§3 Invariant EKF（3.1 结构、3.2 增益调参、3.3 方程汇总、3.4 稳定性）

## 推荐继续阅读

- [机器人论文阅读笔记：The Invariant Extended Kalman Filter as a Stable Observer](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/09_State_Estimation/The_Invariant_Extended_Kalman_Filter_as_a_Stable_Observer/The_Invariant_Extended_Kalman_Filter_as_a_Stable_Observer.html)

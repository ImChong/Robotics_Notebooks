---
type: formalization
tags: [kinematics, inverse-kinematics, jacobian, embodied-ai, shenlan, manipulation]
status: complete
updated: 2026-12-05
related:
  - ../overview/shenlan-embodied-ai-fundamentals-series.md
  - ./forward-kinematics.md
  - ./robot-jacobian.md
  - ./homogeneous-coordinates-transform.md
  - ../comparisons/rl-inverse-kinematics-five-approaches.md
  - ../concepts/tsid.md
  - ../entities/mink-ik.md
  - ../entities/pink-ik.md
  - ../entities/ssik.md
  - ../entities/modern-robotics-book.md
  - ../methods/newtons-method.md
  - ../concepts/null-space-control.md
  - ../methods/foot-locking-ik-orangeduck.md
  - ../entities/genoview-inverse-kinematics.md
sources:
  - ../../sources/blogs/wechat_shenlan_inverse_kinematics.md
  - ../../sources/raw/wechat_shenlan_inverse_kinematics_2026-07-23.md
  - ../../sources/papers/modern_robotics_textbook.md
  - ../../sources/papers/newton_raphson_method_primary_refs.md
  - ../../sources/papers/null_space_control.md
  - ../../sources/blogs/orangeduck_inverse_kinematics_foot_locking.md
  - ../../sources/blogs/zane-hub-arm-singularities.md
original:
  - ../../sources/papers/modern_robotics_textbook.md
  - ../../sources/blogs/zane-hub-arm-singularities.md
summary: "逆运动学求使末端达到目标 SE(3) 位姿的关节角：解可能不存在、不唯一或无穷多。工程主路径是解析（Pieper）→ 雅可比迭代+DLS → 冗余零空间；高维再用生成式候选池。"
---

# 逆运动学（Inverse Kinematics）

## 一句话定义

已知末端目标位姿 $T^\star$，反求关节角 $q$，使 [FK](./forward-kinematics.md) 输出等于 $T^\star$；位置目标可以在奇异构型处可达，但局部逆映射不再保证唯一、平滑或能实现任意任务速度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IK | Inverse Kinematics | 目标位姿 → 关节角 |
| DLS | Damped Least Squares | 奇异附近给 $JJ^\top$ 加阻尼的稳定伪逆 |
| SVD | Singular Value Decomposition | 读 $J$ 的最小奇异值，判断接近奇异 |
| DoF | Degrees of Freedom | $n>6$ 时零空间可做次级任务 |
| WBC | Whole-Body Control | 多任务 IK/ID 的全身版 |

## 为什么重要

抓取、焊接、拧螺丝、全身手脚约束，人给的都是任务空间目标，电机却只认关节角。IK 是感知–规划–执行之间的接口：解的速度、多样性和鲁棒性直接卡住上层规划。

## 核心原理

目标：找 $q\in\mathcal{Q}$（限位内）使 $f(q)=T^\star$。难点：

| 现象 | 含义 |
|------|------|
| 无解 | 目标在工作空间外 |
| 有限多解 | $n=6$ 时通常有限多组：一般 6R 开链最多 16 组（Lee & Liang；Raghavan & Roth，*Modern Robotics* §6.7）；带偏置的 PUMA 型臂位置逆解 4 组（左/右肩 × 肘上/肘下，§6.1.1），腕部角再由 ZYX 欧拉角解出 |
| 无穷多解 | 冗余 $n>6$ |
| 逆解病态 | 近奇异处，小奇异值方向上的目标速度可能放大关节速度；真正失秩时，只有落在 $J$ 像空间的任务速度仍可实现 |

误差不要对两个 $T$ 做欧式减：位置用 $p^\star-p$，姿态用 $R^\star R^\top$ 再映到轴角（SE(3) 不是平坦空间）。

### 1. 解析解（能闭式就别迭代）

满足 **Pieper 条件**（后三轴共点；教材未用此名，§6.1 的 PUMA / Stanford 臂正是这类「腕心 + 肩肘」可拆结构）时可拆：腕心位置解 $\theta_{1,2,3}$ → 由 $R_{36}$ 解姿态关节 → 滤限位 → 选相对当前 $q$ 位移最小的一组。微秒级，换构型要重推（IKFAST 一类代码生成）。

### 2. 数值解：雅可比是武器

$$
v = J(q)\,\dot q
$$

每步：FK 得当前 $T$ → 6D 误差 $e$（或 SE(3) 上 body twist $V_b=\log(T_{bs}^{-1}T_{sd})$）→ $\Delta q = J^+ e$ 或 DLS → 限幅/限位。此即 [**Newton–Raphson 数值 IK**](../methods/newtons-method.md) 的 Jacobian 形式；*Modern Robotics* Example 6.1（平面 2R，三步收敛）见该页算例表。热启动（用上一拍 $q$）比随机初值重要得多——教材（§6.2.2）的解释是：多解时迭代收敛到离初值「最近」的那组解，每组解有自己的吸引域，初值不在任何吸引域内可能不收敛。

教材的数值 IK 只用 Moore–Penrose 伪逆 $J^\dagger$（$n>m$ 时 $J^\dagger=J^\top(JJ^\top)^{-1}$，$n<m$ 时 $(J^\top J)^{-1}J^\top$）：满秩时每步是 $\Delta\theta=J^\dagger e$；SE(3) 误差不能直接用 $T_{sd}-T_{sb}$ 相减，而取使 $T_{sb}$ 一单位时间走到 $T_{sd}$ 的体旋量 $\mathcal V_b$。**阻尼最小二乘（DLS）不在教材内**，下面这一式是工程常用的奇异附近稳定化，推导可对照 [Buss 的原文 §5–6](https://mathweb.ucsd.edu/~sbuss/ResearchWeb/ikmethods/)。

**DLS**：最小奇异值小时

$$
\Delta q = J^\top (JJ^\top + \lambda^2 I)^{-1} e
$$

其中 $I$ 为与任务空间同维的单位矩阵（零空间投影 $I-J^+J$ 里则是与关节维数同阶的单位阵）。在固定正阻尼下，各奇异方向的增益由 $1/\sigma_i$ 换为 $\sigma_i/(\sigma_i^2+\lambda^2)$。靠近奇异时可平滑增加阻尼，代价是退化方向的任务误差增大；DLS 不保证每轴速度约束，限速或其他约束仍须显式纳入。

### 3. 奇异与操纵度

当 $J$ 相对该机构与任务可达到的最大秩下降时，构型奇异；若任务原本可满行秩，此时 $\det(JJ^\top)=0$。天生少轴的任务不能用该行列式是否恒为零来判断奇异。教材 §5.4 定义可操作度椭球（$A=JJ^\top$）及三个标量度量：$\mu_1=\sqrt{\lambda_{\max}/\lambda_{\min}}$、$\mu_2=\lambda_{\max}/\lambda_{\min}$（条件数）、$\mu_3=\sqrt{\det A}$（体积，越大越好）；满秩时 $\mu_3=\prod\sigma_i$，即常说的 Yoshikawa 操纵度 $w$（该名字只在教材 §5.7 附注出现，等式 $\mu_3=\prod\sigma_i$ 是本页由 $\sigma_i=\sqrt{\lambda_i(JJ^\top)}$ 推出）。线速度与角速度量纲不同，教材建议分开画两个椭球。规划阶段可把 $w$ 当代价，让轨迹绕开奇异。工业常见坑：球腕 4 轴与 6 轴接近同轴还走直线。

#### 伸直为什么容易抖：先分清失去的是哪个方向

平面 2R 仅控制末端平移。令两杆长为 $l_1,l_2$，相对肘角为 $q_2$，则 $\det J=l_1l_2\sin q_2$。在 $q_1=q_2=0$ 时两杆沿 $x$ 轴，$J$ 第一行全零，第二行是 $[l_1+l_2,\ l_2]$。因此**沿杆径向瞬时不可达，垂直于杆的切向仍可达**；折叠位形也是理论奇异，是否可到达由实际关节范围与自碰约束决定。这修正了 [Zane Hub 文章](../../sources/blogs/zane-hub-arm-singularities.md) 的方向描述。长时间直行并不等于每一瞬都需要丢失的方向，不能仅凭抖动诊断奇异。

```mermaid
flowchart TD
    A["用同一坐标系和任务尺度计算 J"] --> B["SVD：看最小奇异值及目标在弱方向的投影"]
    B --> C{"速度余量或路径容差不足？"}
    C -->|"否"| D["核对跟踪误差、构型与速度后继续"]
    C -->|"是"| E["改工位、轨迹或构型；过渡段可评估关节插补"]
    E --> F["必要时用阻尼与显式约束，并复核 TCP 偏差"]
```

**现场对照：** 离线回放时，同步记录 $\sigma_{\min}$、目标在弱方向的投影、各轴速度指令与实测值、限幅标志、TCP 轨迹误差和 IK 分支。六维 twist 混合平移与旋转，条件数取决于长度尺度和权重，阈值不能跨机构或任务照搬；使用同一尺度比较候选路径，必要时分看平移与转动。

- **布局优先：** 若工具路径逼近退化区域，先验证修改工位、工具姿态或分支能否同时满足路径和姿态公差。
- **区分插补：** 不要求末端走直线的过渡段可考虑关节插补；这只是避免在每个插补周期求笛卡尔逆速度，不会消除机构奇异，也不保证端点求解、路径净空或碰撞安全。
- **机型差异：** 球腕轴对齐、肘部伸直与肩部退化是典型例子，不是通用关节角规则。是否支持穿越、怎样改变工具姿态及速度，以具体型号、运动指令和固件为准；见 [Mecademic 原厂教程](https://mecademic.com/insights/academic-tutorials/what-are-singularities-6-axis-robot-arm/) 和 [Meca500 操作手册](https://resources.mecademic.com/en/doc/MC-UM-MECA500/2026.B/manual/operating-the-robot-system.html)。先做离线轨迹验收，本文不提供通用真机阈值。

### 4. 冗余零空间

$$
\dot q = J^+ \dot x + (I-J^+J)z
$$

第一项完成主任务，第二项不改末端。教材 §6.3 的对应结果是：伪逆解使 $\|\dot\theta\|_2$ 最小；若改最小化动能 $\tfrac12\dot\theta^\top M\dot\theta$，则 $\dot\theta=M^{-1}J^\top(JM^{-1}J^\top)^{-1}V_d$（质量加权伪逆），还可再加势能变化率项。上式的 $(I-J^+J)z$ 写法是标准零空间参数化，教材未逐字给出。零空间可用于最大化操纵度、关节居中、或沿障碍距离梯度避障。7 轴力矩阻抗、投影器选型与开源入口见 [零空间控制](../concepts/null-space-control.md)。

### 5. 学习型候选池

高维灵巧手（20+ DoF）数值 IK 收敛慢。IKFlow 一类条件流模型：给定 $T^\star$ 并行采样 $K$ 组 $q$，用 FK 误差过滤后再择优——适合「批量候选 + 约束筛选」的分层规划，而不是替换工业闭式解。

```mermaid
flowchart TB
  T["目标位姿 T*"] --> Q{构型?}
  Q -->|Pieper 球腕 / 节拍≤1ms| A["解析 IK"]
  Q -->|通用 / 热启动| N["雅可比迭代 + DLS"]
  Q -->|n>6 避障| R["主任务伪逆 + 零空间 z"]
  Q -->|20+ DoF 手| L["生成式采样 K 组"]
  A --> F["限位过滤 / 最小位移"]
  N --> F
  R --> F
  L --> F
```

## 工程实践

| 场景 | 选型 | 关键 |
|------|------|------|
| 传送带分拣 ≤1 ms | 闭式 + 多解查表 | 余弦定理 $|D|>1$ 即工作空间外 |
| 7 轴沿缝焊接避障 | 零空间次级任务 | $z \propto \nabla_q d_{\mathrm{obs}}$ |
| 灵巧手精细装配 | 学习型多候选 | 接触不确定下单解不够鲁棒 |
| 人形浮基全身 | 任务空间 QP / [Pink](../entities/pink-ik.md) / [Mink](../entities/mink-ik.md) | 见 [TSID](../concepts/tsid.md)，不要只跑单臂牛顿法 |
| 动画/重定向后脚滑 | 两骨 IK + 惯性化足锁 / 离线约束 | 见 [足锁 IK（Orange Duck）](../methods/foot-locking-ik-orangeduck.md)；与机器人 Jacobian IK 分层 |

开源入口：[ssik](../entities/ssik.md)（解析 6R/7R）、[Pink](../entities/pink-ik.md)（Pinocchio 任务 IK）、[Mink](../entities/mink-ik.md)（MuJoCo QP IK）、[GenoView-InverseKinematics](../entities/genoview-inverse-kinematics.md)（动画足锁示例）。RL 何时介入见 [五类方案对比](../comparisons/rl-inverse-kinematics-five-approaches.md)。

## 局限与风险

1. **把 IK 当全局规划** — 数值 IK 是局部修正，过奇异、穿障碍要外层处理。
2. **忽略热启动** — 轨迹中途从零初值重解，会跳到另一套肘部解。
3. **纯伪逆过奇异** — 必须 DLS 或操纵度回避。
4. **学习型不解约束** — 采样后仍要用 FK + 碰撞检查过滤。
5. **冗余臂的闭合末端轨迹不保证关节空间闭合** — 教材 §6.4：对冗余机器人，无论位置层还是速度层数值 IK 都可能使 $\theta(0)\neq\theta(t_f)$，需要闭环重复性时要加额外条件。

## 关联页面

- [正向运动学](./forward-kinematics.md) — 每步误差从这里来
- [雅可比矩阵](./robot-jacobian.md) — $J$、$J^+$、零空间
- [零空间控制](../concepts/null-space-control.md) — 7 轴投影、静力学/动力学一致与开源实现
- [RL 求解 IK 的五类方案](../comparisons/rl-inverse-kinematics-five-approaches.md)
- [TSID](../concepts/tsid.md) — 任务空间逆动力学，IK 的力/加速度升级
- [《具身智能基础》专栏](../overview/shenlan-embodied-ai-fundamentals-series.md) — 本篇为专栏 09
- [足锁 IK（Orange Duck）](../methods/foot-locking-ik-orangeduck.md) — 动画侧两骨 IK + 足锁，与雅可比迭代互补

## 经典出处与现代实现

| 要查的问题 | 原始文献或实现 |
| --- | --- |
| 哪些机械臂构型能做解析归约 | [Pieper 1968 博士论文](../entities/paper-pieper-1968-manipulator-kinematics.md) |
| 奇异附近为何不强求精确任务速度 | [Nakamura–Hanafusa 奇异鲁棒逆](../entities/paper-nakamura-hanafusa-singularity-robust-ik.md)；[Wampler 阻尼最小二乘](../entities/paper-wampler-damped-least-squares-ik.md) |
| 将位姿误差闭合到关节参考生成 | [Siciliano 1990，Robotica](../entities/paper-siciliano-1990-closed-loop-ik.md)；[Pinocchio 官方局部迭代示例](../entities/pinocchio.md)（并非同一个二阶控制器） |
| 多任务和不等式约束如何进入一步更新 | [Mink：MuJoCo 上的微分 IK](../entities/mink-ik.md) |
| 用指数积到逆解和奇异性 | [Murray、Li、Sastry 教材](../entities/painode-025-amathematicalintroductiontorobot.md) |

## 参考来源

- [Zane Hub：机械臂伸直与奇异点（含核对记录）](../../sources/blogs/zane-hub-arm-singularities.md)
- [深蓝具身智能：逆运动学五个关键点](../../sources/blogs/wechat_shenlan_inverse_kinematics.md)
- [抓取落盘](../../sources/raw/wechat_shenlan_inverse_kinematics_2026-07-23.md)
- [Modern Robotics 教材摘录](../../sources/papers/modern_robotics_textbook.md)（Ch 6）
- [零空间控制论文簇](../../sources/papers/null_space_control.md)
- [Orange Duck 足锁 IK 博文](../../sources/blogs/orangeduck_inverse_kinematics_foot_locking.md)

## 推荐继续阅读

- Lynch & Park, *Modern Robotics* Ch 6
- 运动控制路线 [L1.2](../../roadmap/motion-control.md)
- [Modern Robotics 官方 PDF](https://hades.mech.northwestern.edu/images/7/7f/MR.pdf) — Ch 6 与 §5.4 可操作度

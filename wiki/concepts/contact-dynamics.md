---
type: concept
status: complete
original:
  - ../../sources/sites/mujoco_computation_docs.md
  - ../../sources/papers/modern_robotics_textbook.md
  - ../../sources/papers/caron_2015_contact_wrench_cone_rectangular_arxiv_1501_04719.md
  - ../../sources/papers/herzog_2016_momentum_control_hierarchical_inverse_dynamics_arxiv_1410_7284.md
sources:
  - ../../sources/sites/mujoco_computation_docs.md
  - ../../sources/papers/modern_robotics_textbook.md
  - ../../sources/papers/caron_2015_contact_wrench_cone_rectangular_arxiv_1501_04719.md
  - ../../sources/papers/herzog_2016_momentum_control_hierarchical_inverse_dynamics_arxiv_1410_7284.md
  - ../../sources/papers/contact_dynamics.md
  - ../../sources/papers/gentlehumanoid_upper_body_compliance.md
summary: "Contact Dynamics 研究接触力 (Contact Force)、摩擦锥 (Friction Cone) 和物理约束如何改变机器人动力学，是 locomotion 与操作控制的核心物理基础。"
updated: 2026-12-11
---

# Contact Dynamics

**Contact Dynamics（接触动力学）**：研究机器人与环境交互时，**接触力 (Contact Force)**、**摩擦锥 (Friction Cone)** 约束和系统运动之间关系的动力学框架。

## 一句话定义

如果说 Floating Base Dynamics 研究的是“机器人底座不固定时整机怎么动”，那 **Contact Dynamics** 研究的就是：

> 机器人一旦和环境发生接触，这些**接触力**和**摩擦锥**等接触约束会怎样改变系统动力学。

一句话说白了：

> 对腿式机器人来说，接触不是场景细节，而是系统动力学本身的一部分。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| TSID | Task-Space Inverse Dynamics | 任务空间逆动力学求解关节力矩的 WBC 实现 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

很多机器人问题一旦进入真实世界，核心难点马上从“自由空间运动”变成“接触”。

比如：
- 人形机器人站立
- 双足机器人迈步
- 四足机器人跑动
- 机械臂抓取
- 全身操作时身体支撑墙面或桌面

这些问题都离不开一个事实：

> **一旦有接触，运动不再只由关节驱动决定，而是同时由接触约束和接触力共同决定。**

所以 Contact Dynamics 重要的原因是：
- 它解释为什么腿式机器人能站住
- 它解释为什么接触切换会让控制难度暴涨
- 它解释为什么 WBC / TSID / MPC 里接触力是核心变量
- 它解释为什么 locomotion 本质上不是单纯轨迹跟踪，而是接触组织问题

## 什么叫接触

在机器人里，“接触”不只是碰到了某个物体。

更准确地说，接触意味着：
- 某些自由度被环境约束
- 系统可施加 / 承受的力发生改变
- 运动学和动力学方程都要变

### 常见接触形式
- 足底接触地面
- 机械臂末端接触物体
- 手或肘支撑环境
- 多点接触（双脚 + 手）
- 接触建立与断开（impact / lift-off）

## 接触为什么让问题突然变难

### 1. 运动不再是自由运动
如果机器人完全在空中，它的运动只受自身动力学和控制输入影响。

一旦接触建立：
- 某些点不应该再乱动
- 系统开始受到外部反作用力
- base motion 会被接触力强烈影响

### 2. 接触力不是你随便指定就行
接触力必须满足：
- 法向力不能把地面“拉起来”
- 摩擦锥约束要满足，不然会打滑
- 接触点速度 / 加速度约束要满足

也就是说，接触力不是任意变量，而是受物理约束严格限制的。

### 3. 接触切换带来不连续性
最难的地方之一是：
- 脚抬起
- 脚落地
- 双脚切成单脚支撑
- 冲击发生

这些时刻往往会让动力学、约束和控制目标一起变化。

## 核心原理：接触如何进入动力学方程

在 floating base 系统里，经典动力学通常写成：

$$
M(q) \ddot{q} + h(q, \dot{q}) = S^T \tau + J_c^T f
$$

这里接触通过两部分进入：

### 1. 接触力项

$$
J_c^T f
$$

表示环境通过接触对机器人施加广义力。

其中：
- \( J_c \) 是接触雅可比
- \( f \) 是接触力

这部分告诉你：

> 地面反力、墙面反力、抓取接触力，都会直接改写机器人动力学。

### 2. 接触约束项

当某个接触点固定在环境上时，通常有：

$$
J_c \ddot{q} + \dot{J}_c \dot{q} = 0
$$

意思是：
- 接触点不能乱加速
- 它的运动要满足接触一致性

这相当于给系统额外施加了运动学 / 动力学约束。

这是**固定接触（sticking）**假设下的形式。Caron et al. (2015) 把一般情形写成互补关系：以一个自由度为例，固定接触时加速度 $\ddot x=0$ 而接触力满足 $|f_t|\le\mu f_n$；滑动时 $\ddot x>0$ 而 $f_t=-\mu_kf_n$——一个量被等式约束时，另一个量只受不等式约束。给定状态下存在满足固定接触模式的 $(\ddot q,\tau_a,f)$ 称为**弱接触稳定**（所有解都满足才是强稳定，Pang & Trinkle 的术语）。*Modern Robotics* 的接触运动学则用不可穿透约束 $F^\top(\mathcal V_A-\mathcal V_B)\ge0$ 并把每个接触标成滚动 / 粘着 R、滑动 S 或分离 B（接触模式 = 各接触标签的拼接）。

## 最重要的几个接触概念

### 1. Normal Force（法向力）
地面只能“推”机器人，通常不能“拉”机器人。

所以常见约束是：

$$
f_n \ge 0
$$

### 2. Friction Cone（摩擦锥）
如果切向力太大，就会打滑。*Modern Robotics* §12.2 用库仑模型：$\mu$ 取决于两种材料，硬质干燥材料常在 0.1–1；静摩擦系数 $\mu_s\ge$ 动摩擦系数 $\mu_k$；滑动时摩擦力在锥边上且与滑动方向相反（耗散能量）。仿真里常用棱锥近似圆锥：内接棱锥低估可用摩擦，外接高估。

所以接触力必须满足摩擦锥约束：

$$
\|f_t\| \le \mu f_n
$$

这里：
- \( f_t \) 是切向力
- \( f_n \) 是法向力
- \( \mu \) 是摩擦系数

### 3. Support Polygon（支撑多边形）
在腿式机器人里，接触区域决定稳定余地。

### 4. Contact Schedule（接触时序）
什么时候哪只脚接触地面，什么时候抬起，是 locomotion 的核心变量之一。

## 仿真器如何处理接触：硬接触 LCP vs 凸软接触

库仑摩擦加不可穿透约束会得到互补问题（教材 §12.5 明说这类 LCP / NCP 仿真方法不在其讲述范围内）。MuJoCo 官方文档（Computation 一章）给出了另一种立场：

- **丢掉严格互补约束，改成凸优化**（棱锥锥为 QP，椭圆锥为锥规划）。无摩擦时与 LCP 的 KKT 条件等价；有摩擦时不同——法向力与法向速度可同时为正、摩擦不一定最大耗散、起滑伴随一点法向运动。文档认为这些效应数值上很小，且对本来就软的机器人接触反而更真实。
- 文档指出带摩擦 LCP 对应最坏情形 NP-hard，因此许多引擎靠文档不全的捷径；在其典型机器人模型上 PGS 迭代 10 次与全局最小「实际上无法区分」，困难问题可用共轭梯度或 Newton 求解器（默认）。
- 摩擦接触在连续时间下不适定（Painlevé 悖论），所以硬接触引擎多用离散时间速度步进；MuJoCo 的模型定义在连续时间的力与加速度上，并用 `solref`/`solimp` 的弹簧–阻尼参考与阻抗 $d$ 调整软度；NoSlip 后处理可压低打滑，但文档承认它不再对应单一优化问题。

这些取舍就是 [物理保真度](../queries/simulation-physics-fidelity.md) 里「接触模型」一层的具体内容。

## 和 Floating Base Dynamics 的关系

Floating Base Dynamics 解释了：
- base 不固定
- 整机动力学怎么组织

Contact Dynamics 进一步解释：
- 接触力怎样改变这套动力学
- 接触约束怎样改变系统运动可能性

所以关系是：

```text
Floating Base Dynamics
    ↓
Contact Dynamics
    ↓
Centroidal Dynamics / TSID / WBC / Locomotion
```

见：[Floating Base Dynamics](./floating-base-dynamics.md)

## 和 Centroidal Dynamics 的关系

Centroidal Dynamics 非常依赖接触力，因为：
- 线动量变化由接触力决定
- 角动量变化也由接触力和力臂决定

很多 centroidal planner 本质上就是：
- 优化接触力
- 满足摩擦锥与支撑约束
- 让质心和动量按目标演化

见：[Centroidal Dynamics](./centroidal-dynamics.md)

## 和 TSID / WBC 的关系

TSID / WBC 常常在做：
- 接触力分配
- 接触一致性约束
- 末端任务和接触约束的协调

所以接触动力学不是它们的附属知识，而是核心前置。

见：[TSID](./tsid.md)

见：[Whole-Body Control](./whole-body-control.md)

## 和 Contact-Rich Manipulation 的关系

接触丰富型操作同样依赖接触力、摩擦锥和接触切换建模，只是接触对象从地面扩展到门把手、插孔、箱体和双手协同物体。

见：[Contact-Rich Manipulation](./contact-rich-manipulation.md)

## 和 Locomotion 的关系

locomotion 本质上可以看成是：

> 在不断变化的接触时序下，组织平衡、动量、足端和接触力的一系列动作。

所以接触动力学几乎就是 locomotion 的骨架之一。

见：[Locomotion](../tasks/locomotion.md)

## 和 State Estimation 的关系

接触不只是控制问题，也是估计问题：
- 脚到底有没有接触地面
- 接触点是不是在滑
- 当前支撑状态是什么

这些都直接影响：
- base velocity estimation
- gait phase 判断
- 控制器是否信任接触约束

见：[State Estimation](./state-estimation.md)

## 工程实践：在机器人中的典型应用

- **控制侧：** 把 $\lambda$ 与 $\ddot q$ 一起作优化变量，约束为运动方程 + 固定接触约束 + 单边 / 摩擦锥（棱锥线性化）+ CoP 在支撑面内（Herzog et al. 2016；Caron et al. 2015 给出矩形脚的 6 维 [接触力旋量锥](../formalizations/contact-wrench-cone.md)）。
- **仿真侧：** 选接触模型时先分清硬 / 软、LCP / 凸、棱锥 / 椭圆锥；调 `solref`、`solimp` 或摩擦系数前，先确认两侧（仿真与真机）用的是同一种摩擦锥近似。
- **安全裕度：** 控制器里的 $\mu$ 取小于真实值（Caron 的实验用 0.4，对应仿真真值 0.8），并缩小有效接触面。

### 1. 人形站立与行走
双足机器人几乎所有稳定控制都离不开接触力与支撑约束。

### 2. 四足跑动
四足 locomotion 对接触切换、摩擦约束和地面适应非常敏感。

### 3. 抓取与操作
机械臂抓住物体之后，系统动力学会因为接触而改变。

### 4. 全身操作
身体、手、脚同时接触环境时，接触动力学复杂度会明显上升。

## 机制与关系图

```mermaid
flowchart TD
    FB["浮动基整机动力学: M(q)q_ddot + h = S^T τ + J_c^T f"] --> Cons["接触物理与互补约束"]
    Cons --> C1["固定接触 (sticking): J_c q_ddot + J_c_dot q_dot = 0"]
    Cons --> C2["法向非负 f_n >= 0 与摩擦锥 ||f_t|| <= μ f_n"]
    Cons --> C3["支撑多边形与接触时序 (impact / lift-off)"]
    C1 --> Sim["仿真求解两条路线"]
    C2 --> Sim
    Sim --> S1["硬接触 LCP/NCP (离散时间速度步进)"]
    Sim --> S2["MuJoCo 凸软接触 (QP/锥规划 + solref/solimp)"]
    C1 --> Ctrl["控制与估计闭环: WBC/TSID 力分配, Centroidal MPC, 状态估计"]
    C2 --> Ctrl
    C3 --> Ctrl
```

## 局限与常见误区

- 本页的方程为刚体 + 库仑摩擦 + 固定接触形式；冲击（碰撞瞬间的速度跳变）与柔性接触需要额外模型，页内未展开。
- 摩擦系数 $\mu$ 通常取常数，真实 $\mu(x,y)$ 随位置变化（Caron et al. 的说明）。

### 常见误区

### 1. 以为接触只是“碰撞检测”
不止。碰撞检测只是接触建立的一部分，真正难的是接触后的力和约束怎么进系统。

### 2. 以为接触力是控制器想给多少就给多少
不行，必须满足法向力、摩擦锥、接触一致性等物理约束。

### 3. 以为接触问题只影响足式机器人
机械臂抓取、全身操作、支撑动作同样强依赖接触动力学。

### 4. 低估接触切换的难度
脚抬起和落地那一瞬间，往往是最容易炸控制器的地方。

## 推荐使用建议

### 如果你做人形 / 四足
这页是必须懂的，因为 locomotion 的本质就是接触组织问题。

### 如果你做 WBC / TSID / MPC
必须理解接触如何进入动力学方程，不然会一直觉得“接触力”只是某种优化变量，而不是物理核心量。

### 如果你做 RL locomotion
即使策略是端到端学的，也建议懂接触动力学，不然 reward、observation、termination 条件很容易设计得很盲。

## 关联页面

- [Irrotational Contact Fields](../entities/paper-irrotational-contact-fields.md)：用势函数构造无旋接触近似，分别处理凸性、摩擦与可微求解。

- [solref（MuJoCo 约束参考加速度与软硬度参数）](./solref.md) — MuJoCo 凸软接触与等式约束的弹簧–阻尼参考与阻抗 `solimp` 参数化
- [Floating Base Dynamics](./floating-base-dynamics.md) — 接触力作用的整机动力学
- [Centroidal Dynamics](./centroidal-dynamics.md) — 接触力决定动量变化
- [接触力旋量锥](../formalizations/contact-wrench-cone.md) — 面接触的 6 维凸约束
- [Contact Complementarity](../formalizations/contact-complementarity.md) — LCP 数学框架
- [Modern Robotics 教材](../entities/modern-robotics-book.md) — Ch 12 接触运动学与摩擦

## 参考来源

- [MuJoCo 官方文档 Computation（原文归档）](../../sources/sites/mujoco_computation_docs.md) — 软接触 / 凸模型 / 摩擦锥 / 求解器
- [Modern Robotics 教材归档](../../sources/papers/modern_robotics_textbook.md) — §12.2 库仑摩擦、摩擦锥、接触模式
- [Caron et al. 2015 原文归档](../../sources/papers/caron_2015_contact_wrench_cone_rectangular_arxiv_1501_04719.md) — 互补条件、接触稳定性、面接触
- [Herzog et al. 2016 原文归档](../../sources/papers/herzog_2016_momentum_control_hierarchical_inverse_dynamics_arxiv_1410_7284.md) — 固定接触约束与 CoP / 摩擦锥约束进 QP

- [sources/papers/contact_dynamics.md](../../sources/papers/contact_dynamics.md) — ingest 档案（Featherstone 2008 / Stewart LCP 2000 / Todorov MuJoCo 2012）
- [sources/papers/gentlehumanoid_upper_body_compliance.md](../../sources/papers/gentlehumanoid_upper_body_compliance.md) — GentleHumanoid 对 upper-body multi-link contact / compliance 的原始资料摘录
- [GentleHumanoid（方法页）](../entities/paper-gentlehumanoid.md) — 统一弹簧式 resistive/guiding 交互力与 5–15 N 力阈值
- [机器人论文阅读笔记：GentleHumanoid](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/GentleHumanoid__Learning_Upper-body_Compliance_for_Contact-rich_Human_and_Object/GentleHumanoid__Learning_Upper-body_Compliance_for_Contact-rich_Human_and_Object.html)
- Featherstone, *Rigid Body Dynamics Algorithms* — 刚体接触动力学核心算法参考（本批未取得原书，未核对）
- Murray et al., *A Mathematical Introduction to Robotic Manipulation* — 接触约束与闭链建模（未核对）
- Mirtich & Canny, *Impulse-based Simulation of Rigid Bodies* (1995) — 冲量接触建模基础（未核对）

## 推荐继续阅读

- [MuJoCo Computation 文档](https://mujoco.readthedocs.io/en/stable/computation/index.html) — 软接触、凸模型与 LCP 的官方对比
- Featherstone, *Rigid Body Dynamics Algorithms*
- [Floating Base Dynamics](./floating-base-dynamics.md)
- [Centroidal Dynamics](./centroidal-dynamics.md)
- [TSID](./tsid.md)
- [Contact Complementarity](../formalizations/contact-complementarity.md) — 接触动力学的 LCP 数学框架
- [Contact Wrench Cone](../formalizations/contact-wrench-cone.md) — 面接触可行 wrench 集合的凸锥形式化
- [仿真物理保真度链路](../queries/simulation-physics-fidelity.md) — 接触模型属第 ③ 层，硬 LCP 与可微性的取舍
- [Physics Fidelity ↔ Sim2Real Gap](./physics-fidelity-sim2real-gap.md) — 接触简化如何转化为打滑/冲击失配

## 一句话记忆

> Contact Dynamics 研究的是“机器人一旦和环境发生接触，接触力和接触约束如何改写系统动力学”，它是 locomotion、WBC、TSID、state estimation 和 sim2real 的共同前置。

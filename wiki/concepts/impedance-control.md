---
type: concept
tags: [control, manipulation, impedance-control, force-control, contact-rich, whole-body-control]
status: complete
updated: 2027-01-02
summary: "Impedance Control 通过把末端行为写成质量-弹簧-阻尼关系，让机器人在接触任务中既能跟踪目标又能保持柔顺。"
original:
  - ../../sources/papers/mayr_cartesian_impedance_reading_arxiv_2212_11215_imp1.md
sources:
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
  - ../../sources/papers/contact_dynamics.md
  - ../../sources/papers/contact_planning.md
  - ../../sources/papers/rigid_soft_hybrid_link_humanoid_arxiv_2610_15073.md
related:
  - ../entities/paper-bioinspired-leg-electrical-impedance.md
  - ../comparisons/robot-control-eight-paradigms-taxonomy.md
  - ../overview/robot-control-paradigm-hybrid-position-force.md
  - ../methods/admittance-control.md
  - ../queries/contact-wrench-closed-loop.md
  - ./contact-force-loop-bandwidth.md
  - ./contact-rich-manipulation.md
  - ./whole-body-control.md
  - ./null-space-control.md
  - ./tsid.md
  - ./gravity-compensation.md
  - ../methods/tactile-impedance-control.md
  - ../formalizations/damped-systems.md
  - ../tasks/manipulation.md
  - ../queries/contact-rich-manipulation-guide.md
---

# Impedance Control（阻抗控制）

**阻抗控制**：不直接要求机器人“精确走到某个位姿”，而是规定当机器人与环境之间出现位置误差或接触力时，系统应该表现出怎样的 **质量-弹簧-阻尼（Mass-Spring-Damper）** 响应。

## 一句话定义

阻抗控制的核心不是把误差压到零，而是预先设计好“**误差会产生什么力、以多快速度衰减**”。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| IL | Imitation Learning | 从专家演示学习策略，奖励难定义时的主路线 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| TSID | Task-Space Inverse Dynamics | 任务空间逆动力学求解关节力矩的 WBC 实现 |

## 为什么重要

在机器人与物理环境发生交互（如插拔、装配、抛光）时，纯位置控制极其危险：即使是 1mm 的示教误差，在刚性环境下也会产生巨大的接触力，导致硬件损坏。

阻抗控制通过将机器人末端建模为一个虚拟的物理系统，赋予了机器人 **主动柔顺性（Active Compliance）**。这使得机器人在碰到障碍物时不是“硬顶”，而是像弹簧一样退让，并在撤去外力后恢复目标位置。它是当前具身智能（VLA/IL）输出动作指令后，底层执行器最稳健的接口。

## 核心数学模型

在任务空间（Task Space）中，期望的阻抗行为通常描述为：
$$ M_d (\ddot{x} - \ddot{x}_d) + B_d (\dot{x} - \dot{x}_d) + K_d (x - x_d) = f_{ext} $$
其中：
- $x, x_d$：当前位姿与期望位姿。
- $M_d, B_d, K_d$：**期望的质量、阻尼、刚度矩阵**。这是控制器的核心参数。
- $f_{ext}$：机器人末端受到的外部环境力。

### 简化形式（准静态）
在低速操作中，通常忽略质量项，阻抗控制简化为力映射：
$$ f = K_d (x_d - x) + B_d (\dot{x}_d - \dot{x}) $$
然后通过雅可比转置映射到关节力矩：$\tau = J^T f$。

## 阻抗控制 vs. 导纳控制（Admittance Control）

两者都是为了实现阻抗行为，但实现路径相反：

- **阻抗控制（Impedance Control）**：
  - **输入**：位移误差（Position/Velocity）。
  - **输出**：力/力矩（Force/Torque）。
  - **实现**：通常需要机器人支持力矩控制（Torque-controlled），直接调节电机输出。
  - **优点**：响应极快，可以处理高频碰撞。

- **导纳控制（Admittance Control）**：
  - **输入**：外部力（Force/Torque）。
  - **输出**：修正后的位移目标（Modified Position）。
  - **实现**：在标准位置控制机器人上通过外接力传感器实现。
  - **优点**：适合大负载、刚性强的工业机器人，实现简单。

## 在人形机器人中的应用

1. **足端阻抗**：在步行过程中，足端阻抗控制可以吸收地形不平带来的冲击力，起到虚拟减震器的作用，提高平衡鲁棒性。
2. **双臂协同操作**：当两只手共同搬运一个刚性物体时，两臂的阻抗控制可以吸收相互之间的挤压力，防止因几何闭链约束过紧而导致的电机过热或保护停机。
3. **安全人机交互**：当人类推搡机器人时，阻抗控制允许机器人顺着外力方向移动，确保不会对人造成二次伤害。

## 调参建议（Tuning Tips）

- **刚度 $K_d$**：决定了机器人的“硬度”。
  - 任务需要高精度（如搬运）时调高。
  - 任务涉及未知接触（如摸索孔位）时调低。
- **阻尼 $B_d$**：决定了运动的平稳性。
  - 通常设置为 **临界阻尼** 状态（$B_d \approx 2\sqrt{M_d K_d}$），以防止系统在受到扰动后产生长久的往复振荡。
- **奇异点处理**：在接近机构奇异点时，雅可比转置映射可能失效，需要增加正则项或限制最大输出力。

## 机制与关系图

```mermaid
flowchart LR
    subgraph IMP["阻抗控制 (适用力矩控制机器人)"]
        DX["位姿与速度误差 (x_d - x, dx_d - dx)"] --> MSD["虚拟质量-弹簧-阻尼 (M_d, B_d, K_d)"]
        MSD --> JT["雅可比转置映射 J^T f"]
        NULL["零空间阻抗投影 (I - J^T J^T+) tau_0"] --> SUM["关节力矩叠加 + 重力补偿 + 前馈 wrench"]
        JT --> SUM
        SUM --> ROBOT1["直接力矩输出"]
    end
    subgraph ADM["导纳控制 (适用位置控制机器人)"]
        FEXT["外部接触力 f_ext"] --> ADMF["导纳滤波输出修正位移"]
        ADMF --> POS["底层位置伺服执行"]
    end
```

## 常见误区

- **误区 1：刚度越大越稳。** 事实上，环境越硬，机器人刚度必须越低，否则系统闭环特征值会移向不稳定区。
- **误区 2：阻抗控制需要精确环境模型。** 阻抗控制的初衷就是为了应对环境的不确定性，它不需要知道环境的具体几何信息。

## 核心原理

综合上文数学模型与 Mayr & Salt-Ducaju（arXiv:2212.11215）的实现，阻抗律落到关节力矩的典型叠加为：

$$ \tau_c = J^T(-K\Delta\xi - D J\dot q) + (I - J^T (J^T)^\dagger)\tau_0 + J^T F^{ext}_c $$

- **任务空间项**：虚拟弹簧-阻尼经雅可比转置映射到关节力矩。
- **零空间项**：冗余臂的关节阻抗 $\tau_0$ 投影到 $\ker J$，不干扰末端柔顺（Moore–Penrose 投影不含动力学，非静平衡时可能漏出干扰力）。
- **前馈 wrench 项**：在阻抗框架内叠加期望接触力。

## 工程实践

- 优先用力矩控制机器人；位置/速度指令机器人上难以得到稳定柔顺行为（原文引 Lawrence 1988），此时改用导纳。
- 在线修改参考位姿、$K_d$、$B_d$、期望力时做低通滤波，对刚度/阻尼/力做饱和，并对指令力矩做周期间变化限速。
- 重力未被本体补偿时，须在指令力矩中加入重力补偿项（见 [Gravity Compensation](./gravity-compensation.md)）。

## 局限

- 阻抗律本身不保证接触力精度：力由位置误差与刚度间接决定，需要精确力时须叠加期望 wrench 或改用混合控制。
- 零空间用伪逆投影时不含惯量加权，动态运动下存在耦合（推断：高动态场景宜用动力学一致投影）。
- 稳定性取决于环境刚度、带宽与执行器特性，参数需按接触对象整定。

## 继续阅读

- [Mayr 笛卡尔阻抗实现论文归档](../../sources/papers/mayr_cartesian_impedance_joss_2024.md)
- [论文实体：Cartesian Impedance Controller](../entities/paper-cartesian-impedance-controller.md)
- Hogan (1985) 原文见下方参考来源

## 参考来源

- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝八大控制体系：阻抗控制代表算法
- Hogan, N. (1985). *Impedance Control: An Approach to Manipulation*. Journal of Dynamic Systems, Measurement, and Control.
- [Mayr 笛卡尔阻抗 + 零空间开源实现](../../sources/papers/mayr_cartesian_impedance_joss_2024.md)
- [sources/papers/contact_dynamics.md](../../sources/papers/contact_dynamics.md) — 接触力与柔顺执行基础
- [sources/papers/contact_planning.md](../../sources/papers/contact_planning.md) — 接触任务中的执行层组织
- [刚-软混合链路人形论文归档](../../sources/papers/rigid_soft_hybrid_link_humanoid_arxiv_2610_15073.md) — PCS 柔性段 + 柔顺优化控制（arXiv:2610.15073）
- [GentleHumanoid（方法页）](../entities/paper-gentlehumanoid.md) — RL motion tracking 中嵌入虚拟弹簧–阻尼参考动力学与力阈值

## 关联页面

- [电调机械阻抗仿生腿](../entities/paper-bioinspired-leg-electrical-impedance.md) — 物理机电耦合调制与电磁伺服软件虚拟阻抗的对照。
- [MIT 模式模拟 CSP 的前馈优先整定](../methods/mit-mode-csp-emulation-tuning.md)

- [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md)
- [位置/力混合控制（体系⑤）](../overview/robot-control-paradigm-hybrid-position-force.md)
- [Admittance Control](../methods/admittance-control.md)
- [Query：接触力旋量闭环知识链](../queries/contact-wrench-closed-loop.md) — 本页是四层闭环里的 **③ 控制层**（阻抗/导纳对偶这条路线）
- [Contact-Force-Loop Bandwidth（力控闭环带宽）](./contact-force-loop-bandwidth.md) — 「环境越硬刚度越低」反直觉法则的稳定性来源
- [SEA 谐振抑制](./sea-resonance-suppression.md) — 被动弹性模态影响实际力控带宽，区分机械谐振与期望主动阻抗
- [Contact-Rich Manipulation](./contact-rich-manipulation.md)
- [Whole-Body Control](./whole-body-control.md)
- [人形关节驱控三层框架](./humanoid-joint-drive-control-framework.md) — 阻抗律在关节层（FOC 电流环 → 力矩环 → 阻抗层）中的位置与实时约束
- [零空间控制](./null-space-control.md) — 7 轴笛卡尔阻抗的次级关节弹簧走 $\ker J$
- [Force Control Basics (力控制基础)](./force-control-basics.md) — 阻抗控制的理论背景
- [Tactile Impedance Control](../methods/tactile-impedance-control.md) — 由触觉信号在线驱动 $K_d, B_d$ 的变参数推广
- [TSID](./tsid.md)
- [Gravity Compensation](./gravity-compensation.md) — 柔顺环先扣掉 $g(q)$，否则弹簧在扛自重
- [MIT 关节阻抗模式参数整定](../methods/mit-joint-impedance-mode-tuning.md) — 关节 $K_p,K_d,\tau_{ff}$ bring-up 清单
- [Manipulation](../tasks/manipulation.md)
- [Query：接触丰富操作实践指南](../queries/contact-rich-manipulation-guide.md)
- [LAC](../entities/paper-lac.md) — 人形上身线+角刚度命令；角通道走被动运动链（部分开源）
- [GentleHumanoid（上半身柔顺运动跟踪）](../entities/paper-gentlehumanoid.md)
- [刚-软混合链路人形建模与控制](../entities/paper-rigid-soft-hybrid-link-humanoid.md) — 已有被动黏弹性（板簧假肢腿）时联合优化主动关节柔顺矩阵
- [阻尼系统（M–B–K 与 ζ）](../formalizations/damped-systems.md) — 临界阻尼 $B_d\approx 2\sqrt{M_d K_d}$ 的理论背景

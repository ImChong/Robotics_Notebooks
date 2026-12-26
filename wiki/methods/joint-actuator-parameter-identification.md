---
type: method
tags: [system-identification, actuator, friction, armature, sim2real, identification]
status: complete
updated: 2026-12-07
related:
  - ./ssrm-steady-state-response-method.md
  - ../concepts/system-identification.md
  - ../concepts/humanoid-closed-loop-inertia-calibration.md
  - ../concepts/joint-friction-models.md
  - ../concepts/robot-link-and-rotor-inertia.md
  - ../concepts/armature-modeling.md
  - ../concepts/friction-compensation.md
  - ../concepts/gravity-compensation.md
  - ./cma-es.md
  - ../entities/flobaroid.md
  - ../entities/motorfit.md
  - ../entities/paper-bam-extended-friction-servo-actuators.md
  - ./sim2real-joint-sysid-experiment-design.md
  - ../entities/paper-pace-sim2real-legged-robots.md
  - ../entities/paper-notebook-sampling-based-system-identification-with-active.md
  - ../entities/pinocchio.md
  - ../queries/actuator-drive-chain-selection-loop.md
  - ../overview/hub-actuator-drive-chain.md
sources:
  - ../../sources/blogs/wechat_freedof_sim2real_dynamics_identification.md
  - ../../sources/papers/ssrm_steady_state_response_method.md
  - ../../sources/papers/joint_actuator_parameter_identification.md
  - ../../sources/papers/bam_extended_friction_servos_arxiv_2410_08650.md
  - ../../sources/repos/flobaroid.md
  - ../../sources/sites/bam-readthedocs.md
  - ../../sources/repos/motorfit.md
  - ../../sources/repos/rhoban_bam.md
  - ../../sources/repos/pace-sim2real.md
original:
  - ../../sources/papers/bam_extended_friction_servos_arxiv_2410_08650.md
  - ../../sources/repos/motorfit.md
summary: "关节执行器参数辨识：从实验数据估计转子反射惯量 Ia 与库仑/粘滞等摩擦项；Fourier+线性回归需要力矩，CMA-ES 仿真对齐只需编码器。"
---

# Joint Actuator Parameter Identification（关节执行器参数辨识）

**关节执行器参数辨识**：用激励轨迹和测量，估计写在**关节坐标**上的动力学参数——首先是 **转子反射惯量 $I_a$（armature）** 与 **摩擦（库仑 / 粘滞 / 可选 Stribeck）**，常再带延迟、偏置或电气常数。它回答的是「这些数怎么从数据里来」，不是「$I_a$ 物理上是什么」（那是 [连杆 vs 转子惯量](../concepts/robot-link-and-rotor-inertia.md)）。

## 一句话定义

**先决定测力矩还是只测编码器，再选线性回归或 CMA-ES；输出是每关节的 $I_a,b,\tau_c$ 一类小数，写进 MuJoCo `armature`/`damping`/`frictionloss` 或 URDF。** 若参数在同一条阶跃上纠缠（延迟↔惯量、库仑↔黏性），先做 [实验设计](./sim2real-joint-sysid-experiment-design.md)，不要一上来把全部参数丢给优化器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SysID | System Identification | 本页是 SysID 里「关节执行器层」的算法子集 |
| OLS | Ordinary Least Squares | 线性回归 $\tau=Y\pi$ 的默认求解 |
| MLE | Maximum Likelihood Estimation | Swevers 1997 在周期激励上的统计估计 |
| CMA-ES | Covariance Matrix Adaptation Evolution Strategy | 无梯度拟合仿真轨迹，BAM / PACE 默认优化器 |
| FIM | Fisher Information Matrix | 激励是否「能看见」参数；SPI-Active 主动最大化它 |
| SDP | Semidefinite Programming | 给惯性参数加物理一致 LMI 约束（FloBaRoID） |

## 为什么重要

- **CAD 给不了这两项。** URDF `<inertial>` 没有转子；手册 $J_r$ 乘 $G^2$ 只是初值。摩擦几乎只能测。
- **Sim2Real 的高频/低速两端。** 缺 $I_a$ 仿真关节过轻、PD 发脆；缺摩擦则换向抖动、悬空掉不稳。
- **不要和刚体 10 参数混在一个最小二乘里乱改质量。** $I_a$ 是关节对角附加惯量，摩擦是关节局部非线性；混进 link 质量会把重力项 $g(q)$ 也带偏（Pinocchio `computeGeneralizedGravity` 会跟着错）。

## 核心原理

待估对象（每关节，最小集）：

$$
\tau \approx I_a\ddot q + b\dot q + \tau_c\,\mathrm{sign}(\dot q) + \underbrace{Y_{\mathrm{rb}}(q,\dot q,\ddot q)\pi_{\mathrm{rb}}}_{\text{连杆刚体}}
$$

$I_a\ddot q$ 就是 MuJoCo `armature` 对力矩的贡献。扩展模型再加 Stribeck、负载相关摩擦、电气 $k_t/R$、延迟（见 [BAM](../entities/paper-bam-extended-friction-servo-actuators.md) / [PACE](../entities/paper-pace-sim2real-legged-robots.md)）。

## 主要技术路线

| 路线 | 机制 | 需要什么 | 开源入口 |
|------|------|----------|----------|
| SSRM 稳态响应法 | 恒速 → $b,\tau_c$；恒扭矩 → 阈值/偏置；$J$ 配 TRM | 单关节、最好有力矩/电流 | 见 [SSRM](./ssrm-steady-state-response-method.md)；BAM 摆锤补 $J$ |
| 解耦台架 | 匀速 → LS 拟合 $b,\tau_c$；摆锤/自由振荡估 $I_a$ | 单关节可控、最好有电流/力矩 | 自己写十几行；BAM 把摆锤自动化 |
| 线性回归 + Fourier | Swevers：周期 Fourier 激励；$Y$ 含惯性与 Coulomb/Viscous 列；OLS/MLE | **关节力矩**（或可靠电流×$K_t$） | [FloBaRoID](../entities/flobaroid.md)；$Y_{\mathrm{rb}}$ 用 Pinocchio `computeJointTorqueRegressor` |
| 两步浮动基 | Ayusawa：基座 wrench **不含关节摩擦** → 先估惯性，再对关节残差拟合摩擦 | 浮动基 + 基座 IMU/力或等效 | FloBaRoID `identifier.py` |
| CMA-ES 仿真对齐 | 把 $I_a,b,\tau_c,\ldots$ 塞进仿真，最小化 $q$ 轨迹误差 | **不必力矩传感** | BAM 摆锤；PACE 悬空 chirp |
| 采样 + 主动 FIM | GPU 抽参数 + 专门采高信息轨迹 | 腿足、要质量/电机一起估 | [SPI-Active](../entities/paper-notebook-sampling-based-system-identification-with-active.md) |

```mermaid
flowchart TB
  Q{"有关节力矩/电流吗"}
  LIN["Fourier 激励 + OLS/MLE<br/>FloBaRoID / Pinocchio Y"]
  CMA{"对象是舵机摆锤还是整机悬空"}
  BAM["BAM：CMA-ES 拟合 Jm + 摩擦 M1–M6"]
  PACE["PACE：CMA-ES 拟合 Ia, d, τc, 偏置, 延迟"]
  Q -->|有| LIN
  Q -->|无，只有编码器| CMA
  CMA -->|单电机台架| BAM
  CMA -->|足式/人形挂起| PACE
```

**线性回归怎么把 $I_a$ 和摩擦塞进 $Y$。** Pinocchio 的 `computeJointTorqueRegressor` 只给出 **连杆 10 参数** 的 $Y_{\mathrm{rb}}$。关节执行器列要自己拼：

- armature：$Y_{I_a}$ 的第 $i$ 列是 $\ddot q_i$（只出现在第 $i$ 个力矩方程）
- 粘滞：$Y_b$ 第 $i$ 列是 $\dot q_i$
- 库仑：$Y_c$ 第 $i$ 列是 $\mathrm{sign}(\dot q_i)$（零速要死区，否则矩阵病态）

浮动基不要把这三列写进基座行——基座方程看不到关节摩擦（Ayusawa 2014）。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 操作者
  participant X as excite.py
  participant D as 测量数据
  participant I as identifier.py
  participant P as Identification
  U->>X: 按机器人模型和配置生成或执行激励
  X->>D: 采集路径写入关节运动与力矩测量
  U->>I: 传入配置、URDF 和测量文件
  I->>D: 读入训练测量序列
  I->>P: 初始化模型与辨识数据
  P->>P: 构造回归矩阵并估计惯性参数
  P->>I: 返回参数拟合与力矩重构结果
```

以 FloBaRoID 的离线辨识为例。激励轨迹生成和数据采集属于前段，辨识输入是已记录的测量文件。

> 核对依据（2026-12-07，静态阅读）：[`kjyv/FloBaRoID@268749d4`](https://github.com/kjyv/FloBaRoID/tree/268749d46e24d29247371df797e305ebae4db2b1) 的 [`excite.py`](https://github.com/kjyv/FloBaRoID/blob/268749d46e24d29247371df797e305ebae4db2b1/excite.py)、[`identifier.py`](https://github.com/kjyv/FloBaRoID/blob/268749d46e24d29247371df797e305ebae4db2b1/identifier.py)。

## 工程实践

### 基于一手资料的辨识与验证边界

[BAM 论文原文（arXiv:2410.08650v1）](https://arxiv.org/html/2410.08650v1)的辨识过程使用不同负载、长度和控制增益的四类摆锤轨迹，以 CMA-ES 最小化仿真与实测位置 MAE；数据按 75%/25% 分成拟合/验证。论文明确指出：Dynamixel 在单电机辨识时 M5 拟合更好，但迁移到 2R 臂时 M4 更好，提示**不能只看辨识训练集误差**；原论文未建模温度、径向力及 dwell time。

[MotorFit 官方源码归档](../../sources/repos/motorfit.md)提供 BAM 方法的另一工程实现，包含真实电机记录、留出记录独立评估与冻结模型回放。其跨引擎 `replay` 目前限于 **M1 + torque-MIT + 单摆**，不应将 BAM M1–M6 拟合支持误写成所有摩擦模型都可跨引擎仿真。


### 选型（先读这一表）

| 你的硬件 | 优先算法 | 不要一上来就 |
|----------|----------|----------------|
| 工业臂 + 关节力矩 | FloBaRoID Fourier + SDP | 用 CMA-ES 拟合 50 维黑盒 |
| 舵机 / Dynamixel / STS | [BAM 文档站](https://bam.readthedocs.io/) 摆锤流程 | 把 $I_a$ 写进 URDF 质量 |
| 足式、只有编码器 | PACE `data_collection.py` → `fit.py` | 站在地上辨识（接触力会吞掉 $I_a$） |
| 高精度跳跃等技能 | SPI-Active 再叠加执行器层 | 只 DR 质量 ±20% 却不碰摩擦 |

### 调试指标

- **匀速段：** $\tau$ 对 $\dot q$ 应接近仿射（斜率为 $b$，截距为 $\tau_c$）；弯折说明 Stribeck/齿槽，改 BAM M4+。
- **悬空 chirp：** 辨识后仿真 $q(t)$ 与真机重叠；PACE 文档用拟合分数作门槛。
- **重力抽检：** 改完 $I_a$ 后 $g(q)$ **不应**大变；若肩关节重力矩跳了，说明你把转子惯量塞进了 link 质量。
- **写回仿真：** MuJoCo 三件套分开：`armature`、`damping`、`frictionloss`。BAM `to_mujoco()` 按此导出。

## 局限与风险

1. **零速库仑列不可辨识** — $\mathrm{sign}(0)$ 无定义；激励必须反复穿越，或改连续摩擦模型。
2. **高增益 PD 会藏参数** — 闭环把极点推高，Chirp 看不见 $I_a$；PACE/BAM 都强调辨识时用低增益。
3. **接触污染惯性** — 站立辨识时地面力矩和摩擦缠在一起；足式先悬空。
4. **线性模型装不下谐波减速箱** — Swevers 自己报告 Coulomb–Viscous 残差大于测量噪声；这时换 BAM 扩展摩擦，而不是加大 OLS 权重。
5. **FloBaRoID ≠ Pinocchio 生态** — 它走 iDynTree；只要回归矩阵，也可以只调用 Pinocchio 再自己做 LS。

## 关联页面

- [Certified SysId](../entities/paper-certified-sysid-humanoid.md) — H1-2固定底座参数与effort校准、独立轨迹验证。

- [FastWhirl](../entities/paper-fastwhirl.md)：以电机相电流和编码器联合拟合手部系统，区分摩擦、驱动力及耦合拇指。

- [ShadowMimic：冻结本体预测器做等效执行器辨识](../entities/paper-shadowmimic.md) — 用机载命令与本体日志拟合，不需要辨识时滚动模拟器；用留出闭环而不是一步拟合误差选模型。

- [PINN 原论文](../entities/paper-raissi-pinn-2019.md) — 物理残差联合拟合连续场与未知参数；用作方法对照，不能代替机器人台架可辨识性验证。

- [SSRM（稳态响应法）](./ssrm-steady-state-response-method.md) — 恒速/恒扭矩先拆 $B,T_c,T_{\mathrm{bias}}$，再进动态段
- [关节动力学辨识实验设计](./sim2real-joint-sysid-experiment-design.md) — 可辨识性与分级实验（延迟→摩擦→惯量→柔性）
- [System Identification](../concepts/system-identification.md) — 更宽的 SysID 层级（刚体 / 执行器 / 接触）
- [人形整机闭环惯量标定](../concepts/humanoid-closed-loop-inertia-calibration.md) — 台架 \(I_a\) 覆盖不了装机后分布式质量；整机用闭环辨识
- [Joint Friction Models](../concepts/joint-friction-models.md) / [Friction Compensation](../concepts/friction-compensation.md)
- [连杆与转子惯量](../concepts/robot-link-and-rotor-inertia.md) / [Armature Modeling](../concepts/armature-modeling.md)
- [CMA-ES](./cma-es.md) — BAM/PACE 的优化器
- [FloBaRoID](../entities/flobaroid.md) — Fourier + 两步摩擦开源箱
- [MotorFit（电机台架辨识与验证工具）](../entities/motorfit.md) — 在 Rhoban BAM M1–M6 参数模型上增加 RobStride/达妙 SocketCAN 采集、独立记录评估和 M1 单摆跨引擎回放，区别于论文中的模型方法
- [BAM](../entities/paper-bam-extended-friction-servo-actuators.md) / [BAM 论文](../entities/paper-bam-extended-friction-servo-actuators.md)
- [PACE](../entities/paper-pace-sim2real-legged-robots.md) / [SPI-Active](../entities/paper-notebook-sampling-based-system-identification-with-active.md)
- [Pinocchio](../entities/pinocchio.md) / [Pinocchio 快速上手](../queries/pinocchio-quick-start.md)
- [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md) — 本页是 ③ 层「数从哪来」
- [执行器驱动链枢纽](../overview/hub-actuator-drive-chain.md)
- [Actuator Network](./actuator-network.md) — 解析参数不够时的残差网络
- [Gravity Compensation](../concepts/gravity-compensation.md) — 辨识时不要把 $I_a$ 和 $g(q)$ 绑死

## 参考来源

- [自由度FreeDof：Sim2Real 动力学辨识实验设计](../../sources/blogs/wechat_freedof_sim2real_dynamics_identification.md) — 纠缠参数与分级实验
- [SSRM 稳态响应法论文簇](../../sources/papers/ssrm_steady_state_response_method.md)
- [关节执行器参数辨识论文簇](../../sources/papers/joint_actuator_parameter_identification.md)
- [FloBaRoID 仓库](../../sources/repos/flobaroid.md)
- [BAM 文档站](../../sources/sites/bam-readthedocs.md)
- [BAM 扩展摩擦模型论文原文归档](../../sources/papers/bam_extended_friction_servos_arxiv_2410_08650.md) — 已核查模型、辨识、实验与局限
- [MotorFit 官方源码归档](../../sources/repos/motorfit.md) — BAM 方法落到真实电机采集、拟合及固定模型回放的工程实现
- [Rhoban/bam](../../sources/repos/rhoban_bam.md)
- [PACE 仓库](../../sources/repos/pace-sim2real.md)

## 推荐继续阅读

- Swevers et al., *Optimal robot excitation and identification*, IEEE T-RA 1997：<https://doi.org/10.1109/70.631234>
- BAM Identification 文档：<https://bam.readthedocs.io/en/latest/identification/index.html>
- PACE `fit.py` 指南：<https://pace.filipbjelonic.com/usage/>
- FloBaRoID README：<https://github.com/kjyv/FloBaRoID>

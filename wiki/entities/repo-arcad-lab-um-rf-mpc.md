---
type: entity
status: complete
project_id: repo-arcad-lab-um-rf-mpc
updated: '2026-12-10'
tags:
- repo
- github
summary: ARCaD-Lab-UM/RF-MPC 的独立仓库级详情；基于旋转矩阵变分线性化（VBL）与单刚体模型的 MATLAB 无表征四足机器人模型预测控制框架。
code: https://github.com/ARCaD-Lab-UM/RF-MPC
repository_owner: ARCaD-Lab-UM
original:
- ../../sources/repos/repo-arcad-lab-um-rf-mpc.md
sources:
- ../../sources/repos/repo-arcad-lab-um-rf-mpc.md
related:
- ../methods/sim2real-transfer-workflow.md
- ../methods/robot-policy-learning.md
---

# RF-MPC 仓库详情 | ARCaD-Lab-UM/RF-MPC

## 一句话定义

`ARCaD-Lab-UM/RF-MPC` 是基于 MATLAB 的四足机器人无表征模型预测控制（RF-MPC）仿真框架，直接在 $SO(3)$ 旋转矩阵流形上做变分线性化并求解凸二次规划以生成高动态步态。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RF-MPC | Representation-Free Model Predictive Control | 无表征模型预测控制，直接以旋转矩阵 $R \in SO(3)$ 避免欧拉角奇异 |
| VBL | Variation-Based Linearization | 变分线性化，围绕操作点旋转矩阵构造误差向量 $\eta$ 的线性动力学 |
| SRB | Single Rigid Body | 单刚体模型，将四足机身等效为受足端地面反力作用的集中刚体 |
| QP | Quadratic Program | 二次规划，用于求解带摩擦锥与接触力约束的最优地面反力增量 |

## 为什么重要

传统四足机器人凸 MPC 多使用欧拉角（如 roll-pitch-yaw）并假设小俯仰/横滚角，在跳跃、后空翻或大姿态机动时会遭遇万向锁奇异或线性化失真。`ARCaD-Lab-UM/RF-MPC`（T-RO 2021 论文配套代码）给出了一套结构精简的 MATLAB 参考实现，完整展示了如何用局部指数坐标变分 $\eta$ 线性化 $SO(3)$ 刚体动力学，并在标准 QP 中联合约束四足摩擦锥和支撑相切换。

## 核心机制与资料入口

- **单刚体动力学（`fcns/dynamics_SRB.m`）**：30 维状态向量 `Xt = [pc; dpc; vR; wb; pf]` 依次包含质心位置、质心速度、向量化的 $3\times 3$ 旋转矩阵 `R`、体坐标系角速度 `wb` 以及四足足端位置 `pf`。足端地面反力 `Ut`（12 维）通过力臂 `r34 = pf34 - pc` 产生世界系合力矩，再转换至体坐标系驱动角加速度，摆动足端按期望轨迹比例增益更新。
- **变分线性化（`fcns_MPC/fcn_get_ABD_eta.m`）**：在当前状态操作点 `(xop, Rop, wop)` 与参考力 `Ut` 处，通过 `eta_co_xv`、`eta_co_R` 和 `eta_co_w` 将 12 维误差状态 `q = [pc; dpc; eta; wb]` 与 12 维输入增量写为离散线性方程 $q_{k+1} = A q_k + B \delta u_k + D$，其中旋转误差矩阵采用 `veeMap`/`hatMap` 与矩阵 `N = fcn_get_N` 映射到三维旋转扰动 $\eta$。
- **QP 组装与求解（`fcns_MPC/fcn_get_QP_form_eta.m` & `MAIN.m`）**：沿预测时域 `predHorizon` 构造含时间衰减因子 `decayRate` 的 Hessian `H` 与梯度 `g`（旋转误差项通过 `veeMap(logm(Rd' * Rt))` 计算），等式约束强迫满足离散动力学，不等式约束针对四条腿分别施加多面体摩擦锥（`mu * Fz >= ±Fx, ±Fy`）及垂直力上下界（`-Fzd <= Fz <= 2*Fzd`）。在 `MAIN.m` 中，`use_qpSWIFT = 0` 调用 MATLAB 内置 `quadprog`，`use_qpSWIFT = 1` 调用外部 `qpSWIFT` 稀疏求解器，并将首步输出 `zval(1:12)` 叠加至 `Ut` 后交由 `ode45` 积分 `dynamics_SRB`。

### 项目流程

```mermaid
flowchart LR
  PARAM["参数与初始轨迹<br/>(get_params + fcn_bound_ref_traj)"] --> FSM["步态有限状态机<br/>(fcn_FSM / fcn_FSM_bound)"]
  FSM --> VBL["变分线性化矩阵生成<br/>(fcn_get_ABD_eta -> A, B, D)"]
  VBL --> QPFORM["组装 QP 矩阵与摩擦锥约束<br/>(fcn_get_QP_form_eta)"]
  QPFORM --> SOLVE["QP 求解<br/>(quadprog / qpSWIFT)"]
  SOLVE --> ODE["ode45 积分单刚体动力学<br/>(dynamics_SRB)"]
  ODE --> ANIM["记录日志与动画渲染<br/>(fig_animate)"]
  ODE -->|"下一控制步"| FSM
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Main as "MAIN.m"
  participant FSM as "fcn_FSM_bound / fcn_FSM"
  participant ABD as "fcn_get_ABD_eta.m"
  participant QP as "fcn_get_QP_form_eta.m"
  participant Solver as "quadprog / qpSWIFT"
  participant Plant as "ode45(dynamics_SRB.m)"
  Main->>Main: "get_params(gait) 与初始轨迹生成"
  loop "ii = 1 : MAX_ITER"
    Main->>FSM: "计算当前时域期望状态 Xd, Ud"
    Main->>QP: "fcn_get_QP_form_eta(Xt, Ut, Xd, Ud, p)"
    QP->>ABD: "fcn_get_ABD_eta(Xt, Ut, p) 计算 A, B, d"
    ABD-->>QP: "返回离散线性动力学矩阵"
    QP-->>Main: "返回 H, g, Aineq, bineq, Aeq, beq"
    Main->>Solver: "求解 QP 获取力增量 zval"
    Main->>Main: "Ut = Ut + zval(1:12)"
    Main->>Plant: "ode45 积分 [tstart, tend] 状态 Xt"
    Plant-->>Main: "更新 Xt 并记录日志"
  end
  Main->>Main: "fig_animate 绘制仿真动画"
```

*图依据：基于 `MAIN.m`、`fcns/dynamics_SRB.m`、`fcns_MPC/fcn_get_ABD_eta.m` 与 `fcns_MPC/fcn_get_QP_form_eta.m` 源码整理。*

## 工程实践

- **运行环境与零外部安装**：基础仿真仅需 MATLAB 与 MATLAB Optimization Toolbox（提供 `quadprog`），克隆后在仓库根目录执行 `MAIN` 即可；如需更快求解，在 `MAIN.m` 中设置 `use_qpSWIFT = 1` 并预先安装第三方 `qpSWIFT`。
- **步态与实验参数**：`MAIN.m` 注释给出 6 种步态编号（`0-trot; 1-bound; 2-pacing; 3-gallop; 4-trot run; 5-crawl`），默认示例配置为 `gait = 1`（bounding 步态）、`SimTimeDuration = 0.5` 秒，并允许通过 `fcn_get_disturbance` 注入外力扰动（默认 `u_ext = 0*u_ext`）。
- **状态维度与坐标约定**：`dynamics_SRB.m` 中 `Xt` 为 30 维，第 7–15 维直接存储按列向量化的旋转矩阵，角速度 `wb` 与惯量张量 `J` 均在体坐标系 `{B}` 中表示，移植到 C++ 或真机控制器时需严格核对坐标系与步态相序切换逻辑。

## 局限

- 本页是对提交 `e85899bf` 的静态源码核对，未在 MATLAB 中实际运行 `MAIN.m`、复现视频结果或验证 `qpSWIFT` 接口兼容性。
- 该仓库为纯仿真单刚体原型代码，不包含关节级全身控制（WBC）、电机力矩限幅或真实四足硬件通信驱动。

## 关联页面

- [sim2real-transfer-workflow](../methods/sim2real-transfer-workflow.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/ARCaD-Lab-UM/RF-MPC)
- [核对的 README](https://github.com/ARCaD-Lab-UM/RF-MPC/blob/e85899bf0ea81613ea374aeccc4a41e1b36f1ff8/README.md)
- [主入口 MAIN.m](https://github.com/ARCaD-Lab-UM/RF-MPC/blob/e85899bf0ea81613ea374aeccc4a41e1b36f1ff8/MAIN.m)
- [单刚体动力学 dynamics_SRB.m](https://github.com/ARCaD-Lab-UM/RF-MPC/blob/e85899bf0ea81613ea374aeccc4a41e1b36f1ff8/fcns/dynamics_SRB.m)
- [变分线性化 fcn_get_ABD_eta.m](https://github.com/ARCaD-Lab-UM/RF-MPC/blob/e85899bf0ea81613ea374aeccc4a41e1b36f1ff8/fcns_MPC/fcn_get_ABD_eta.m)
- [QP 构造 fcn_get_QP_form_eta.m](https://github.com/ARCaD-Lab-UM/RF-MPC/blob/e85899bf0ea81613ea374aeccc4a41e1b36f1ff8/fcns_MPC/fcn_get_QP_form_eta.m)
- [档案与版本信息](../../sources/repos/repo-arcad-lab-um-rf-mpc.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

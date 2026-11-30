---
type: method
tags: [optimization, motion-planning, time-optimal, trajectory-optimization, manipulation]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-car-racing.md
  - ../concepts/vehicle-tire-dynamics-friction-circle.md
  - ../comparisons/grip-racing-vs-drifting-control.md
  - ../formalizations/symmetric-cone-programming.md
  - ./trajectory-optimization.md
  - ../entities/curobo.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/papers/topp_ra_arxiv_1707_07239.md
  - ../../sources/courses/numerical_optimization_foundations_robotics.md
original:
  - ../../sources/papers/topp_ra_arxiv_1707_07239.md
summary: "时间最优路径参数化 TOPP：几何路径固定，优化沿路径的速度曲线以满足关节/加速度极限并最小化时间。"
---

# Time-Optimal Path Parameterization（TOPP）

**TOPP（时间最优路径参数化）**：给定关节空间或任务空间 **几何路径** $q(s)$（$s$ 为路径参数），求速度 $\dot{s}(t)$ 或 $\dot{s}(s)$ 曲线，使 **总时间最小** 且满足各关节速度/加速度/torque 限幅——常表述为 **凸 SOCP 或 LP** 子问题。

## 一句话定义

> 路径形状已定，只问「沿这条路多快跑」——机械臂 pick-and-place 与 AGV 时间标定的经典步骤。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| TOPP | Time-Optimal Path Parameterization | 沿路径的时间最优速度规划 |
| TOPP-RA | TOPP with Reachability Analysis | 考虑动力学可达性的变体 |
| SOCP | Second-Order Cone Program | TOPP 常见凸形式 |
| OCP | Optimal Control Problem | 完整 TrajOpt 含路径+时间联合 |
| FK | Forward Kinematics | 路径常先在关节或笛卡尔空间给定 |

## 为什么重要

- **将棘手的多维时间最优轨迹规划降维成可保证成功的凸/LP 问题：** 无论是机械臂关节空间插值，还是自主赛车在既定最小曲率赛车线（Raceline）上决定何处加速/何处贴 Kamm 摩擦圆刹车入弯，只要路径几何 \(q(s)\) 给定，TOPP 就能在数毫秒到百毫秒级算得物理最优速度曲线 \(\dot{s}^*(s)\)。
- **TOPP-RA 实现 O(mN) 与 100% 求解成功率：** 相比早期容易在零惯性奇异切换点失败的数值积分法（TOPP-NI）以及大规模全局凸优化（TOPP-CO），Pham & Pham（IEEE T-RO 2018）基于可达性分析的 TOPP-RA 仅靠两遍超小 2-变量 LP 扫描即获得全离散最优解，对冗余执行器和线性化摩擦锥无需昂贵二维投影。

## 核心原理

```mermaid
flowchart LR
  P["固定几何路径 q(s)<br/>+ 速度/加速度/力矩/线性化摩擦圆界"] --> TR["路径导数离散化<br/>x = (ds/dt)^2, u = d^2s/dt^2, x_{i+1}=x_i+2*d_i*u_i"]
  TR --> BW["Pass 1 后向可达性分析<br/>递归求解 2-变量小 LP 计算可控集 K_i"]
  BW --> FW["Pass 2 前向贪心最大加速<br/>u_i* = max u s.t. x_i + 2*d_i*u in K_{i+1}"]
  FW --> OUT["输出时间最优速度剖面 s(t) -> 下发运动/竞速控制器"]
```

路径参数化：$q(t) = q(s(t))$，则 $\dot{q} = q'(s)\dot{s}$，$\ddot{q} = q''(s)\dot{s}^2 + q'(s)\ddot{s}$。一般二阶约束（驱动力矩、足式/轮式接触摩擦锥多面体约束）投影后写为线性凸集条件 \(\mathbf{a}_i u_i + \mathbf{b}_i x_i + \mathbf{c}_i \in \mathcal{C}_i\)。TOPP-RA（[arXiv:1707.07239](../../sources/papers/topp_ra_arxiv_1707_07239.md)）在后向遍历中构建永不致后续不可行的可控区间 \(K_i\)，随后前向每步直接贪心选最大可控加速 \(u_i^*\)，整体复杂度仅为 \(\mathcal{O}(mN)\)（比 TOPP-NI 的 \(\mathcal{O}(m^2 N)\) 在约束多时快一个量级且达成 100% 成功率）。

目标：$\min T = \int_0^S \frac{1}{\dot{s}(s)} ds$ 或离散时间等价形式。

## 工程实践

- **从纯 Collocation 切向 `TOPP-RA-intp` 或样条后平滑：** TOPP 理论最优解呈 Bang-Bang 加速度切换（等价于无限 Jerk），在零惯性点附近离散配置（Collocation）会产生微幅抖动；实车赛车速度剖面规划建议启用一阶线性插值版 `TOPP-RA-intp`（约束违反误差 \(O(\Delta^2)\) 远低于配置法的 \(O(\Delta)\)）或在切换点后加局部三次样条平滑，同时留足摩擦圆保守裕量。
- **竞速线生成两步流水线：** 先在赛道内外边界约束下通过二次规划生成 **最小曲率几何路径**，再沿路径弧长 \(s\) 结合速度相关侧向离心限界 \(v^2 \kappa(s) \le \mu g\) 与电机驱动曲线运行 TOPP-RA 计算基准速度轮廓，最后交由 MPCC / LQR 等跟踪器线上随对抗与微偏差修正（详见 [AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 2）。

## 机器人中的用法

- 机械臂 **time-scaling**（MoveIt / `toppra` 后处理）
- 自主赛车沿最小曲率中心线或避障走廊的时间最优抓地速度剖面生成
- 课程 4.3：对称锥规划应用入口

## 与 TrajOpt 的关系

| TOPP / TOPP-RA | 全轨迹优化（TrajOpt / CPC） |
|------|-----------|
| 路径固定，只优化时间律 | 路径与时间联合优化（可以自适应微调路线曲率） |
| 线性/可达集 LP，百毫秒级且 100% 鲁棒 | 高度非凸，较慢且依赖初值 |
| 抓地赛车基准线标定、工业机械臂后处理 | 竞速四旋翼全姿态穿门、变道/超车联合规划 |

## 局限与风险

- **忽略 Jerk 限制的 Bang-Bang 冲击**：纯加速度/力矩极限往往要求瞬间满刹车切换满加速，直接跟踪易激振机械传动与导致车辆轮胎载荷转移冲击；论文指出 Jerk 硬约束会破坏凸性。
- **固定几何路径束缚**：TOPP 无法修复自碰撞路径，在需要通过切内弯或甩尾重塑路径形状的强动态极限域必须回退到全轨迹联合优化（如 MPCC / CPC）。
- **与 TOP（task-space time-optimal policy）混淆**：本页指路径参数化，非 RL 策略名。

## 主要分类

| 表述 | 求解 |
|------|------|
| LP 时间参数化 | 线性规划 |
| TOPP-RA 可达性分析 | 两遍 2-变量小 LP 递推（开源 `hungpham2511/toppra`，100% 鲁棒） |
| SOCP 速度/加速度锥 | 锥规划 |
| NLP 联合路径+时间 | 全 TrajOpt / CPC |

## 关联页面

- [自主赛车竞速（任务页）](../tasks/autonomous-car-racing.md) — 全局赛车线 + 速度曲线标定的核心下游场景
- [车辆轮胎动力学与摩擦圆](../concepts/vehicle-tire-dynamics-friction-circle.md) — 提供路径投影二阶约束的侧向/纵向力学上限
- [抓地竞速 vs 漂移控制](../comparisons/grip-racing-vs-drifting-control.md)
- [Symmetric Cone Programming](../formalizations/symmetric-cone-programming.md)
- [Trajectory Optimization](./trajectory-optimization.md)
- [Numerical Optimization Curriculum](../entities/numerical-optimization-curriculum.md)

## 参考来源

- [topp_ra_arxiv_1707_07239.md](../../sources/papers/topp_ra_arxiv_1707_07239.md) — Pham & Pham, *A New Approach to Time-Optimal Path Parameterization based on Reachability Analysis* (IEEE T-RO 2018)
- [sources/courses/numerical_optimization_foundations_robotics.md](../../sources/courses/numerical_optimization_foundations_robotics.md) — 第 4 章 4.3 TOPP

## 推荐继续阅读

- [AI 竞速赛车纵深路线（depth-car-racing）Stage 2](../../roadmap/depth-car-racing.md)
- [hungpham2511/toppra](https://github.com/hungpham2511/toppra) — 官方开源 Python/C++ 库
- Modern Robotics Ch 9 时间缩放（简化版）

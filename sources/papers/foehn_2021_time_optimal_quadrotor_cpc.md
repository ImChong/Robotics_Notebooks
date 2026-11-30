# Time-Optimal Planning for Quadrotor Waypoint Flight（Science Robotics 2021 / CPC）

> 论文来源归档（ingest）

- **标题：** Time-Optimal Planning for Quadrotor Waypoint Flight
- **缩写：** CPC（Complementary Progress Constraints）
- **类型：** paper / time-optimal-planning / trajectory-optimization / quadrotor / drone-racing
- **作者：** Philipp Foehn、Angel Romero、Davide Scaramuzza
- **机构：** 苏黎世大学 Robotics and Perception Group（UZH-RPG）
- **期刊：** *Science Robotics*，Vol. 6, Issue 56, 2021-07-21
- **DOI：** <https://doi.org/10.1126/scirobotics.abh1221>
- **arXiv：** <https://arxiv.org/abs/2108.04537>（v3）
- **代码：** <https://github.com/uzh-rpg/rpg_time_optimal>（**已开源**，GPL-3.0；主入口 `example/optimization.py`，CasADi + IPOPT）
- **核对范围：** 全文通读（§Introduction–§Discussion + Materials & Methods）及官方开源仓 `README.md` / `example/optimization.py`
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 提出互补进度约束（CPC），在考虑真实单桨推力上下界 `[T_min, T_max]` 形成的非凸加速度空间的条件下，首次在固定门框序列赛道上求解出真正时间最优（而非多项式最小 snap 近似）的四旋翼全姿态竞速轨迹，真机击败人类职业飞手。

---

## 开源与复现核查（步骤 2.5）

- **仓库状态：** `uzh-rpg/rpg_time_optimal` **已开源**（GPL-3.0），提供 Python + CasADi（IPOPT / HSL MA27）离散时间 NLP 求解脚本 `example/optimization.py` 与默认赛道配置。
- **算力与在线性：** 单条 7 门赛道离线全局优化约耗时 ~40 分钟，不可用于高频在线重规划，但可作为时间最优性能上界（oracle）与 NMPC/RL 教师参考。

## 核心摘录（来自论文全文）

### 1. 为什么微分平坦 + 最小 Snap 多项式不能给出真正时间最优轨迹

- 传统多项式（如 Mellinger 2011）依赖固定或启发式时间分配，并且只在平坦输出导数（snap/jerk）空间施加平滑或椭圆界；真实四旋翼加速极限取决于**四个独立单桨推力区间 \([T_{\min}, T_{\max}]\)** 经由机体系姿态旋转后的多面体包络。
- 即使在直线加速—急转—俯冲组合中，最小 snap 会人为限制高阶导数，无法充分利用全推力饱和边界与快速滚转–俯仰配合（Split-S、高速切门）。

### 2. 互补进度约束（CPC）公式化与优化器

- **无预设航点时间戳：** 将多段门框穿过的顺序匹配建模为离散进度变量 \(\lambda_k^j \in [0, 1]\) 与松弛距离变量 \(\nu_k^j\) 的互补约束：
  \[
  \mu_k^j \cdot (\|\mathbf{p}_k - \mathbf{p}_{w_j}\|^2 - \nu_k^j) = 0
  \]
  允许优化器自由决定飞行器在何离散时刻穿过哪个门框、以何角速度和滚转姿态过门。
- **状态与输入：** 直接离散 6-DoF 刚体动力学，约束单桨推力 \(T_i \in [T_{\min}, T_{\max}]\) 与机体角速度上限。

### 3. 7-Gate Vicon 实验结果与真实边界

- **实验场：** 25 × 30 × 8 m 室内动捕（Vicon）7 门竞速赛道，对比两种推重比（TWR ≈ 3.15 与 3.30）及两位资深人类竞速飞手。
- **圈速：** 在两套硬件配置下，CPC 轨迹均取得优于人类飞手最快单圈的成绩（TWR 3.15 下 6.27 s vs 人类 6.79 s；TWR 3.30 下 6.12 s vs 人类 6.99 s）。
- **物理误差诊断：** 实飞跟踪 RMSE 约 ~0.7 m（外环 NMPC 跟踪），论文明确分析源于三项未充分建模效应：机载通信/执行延迟、线性阻力在高雷诺数下的失配，以及 Betaflight 内环低通滤波/PID 调参滞后。

## 对 wiki 的映射

- 概念页：[四旋翼微分平坦（Quadrotor Differential Flatness）](../../wiki/concepts/quadrotor-differential-flatness.md)
- 任务页：[自主无人机竞速](../../wiki/tasks/autonomous-drone-racing.md)
- 纵深路线：[AI 竞速无人机纵深路线](../../roadmap/depth-drone-racing.md) Stage 0 & Stage 2

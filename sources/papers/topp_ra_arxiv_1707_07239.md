# A New Approach to Time-Optimal Path Parameterization based on Reachability Analysis（IEEE T-RO 2018 / TOPP-RA）

> 论文来源归档（ingest）

- **标题：** A New Approach to Time-Optimal Path Parameterization based on Reachability Analysis
- **缩写：** TOPP-RA
- **类型：** paper / time-optimal-planning / trajectory-optimization / topp / reachability-analysis
- **作者：** Hung Pham、Quang-Cuong Pham
- **机构：** 南洋理工大学（NTU Singapore）
- **期刊：** *IEEE Transactions on Robotics (T-RO)*，Vol. 34, No. 3, pp. 645–659，2018（arXiv:1707.07239v2）
- **arXiv：** <https://arxiv.org/abs/1707.07239>
- **PDF：** <https://arxiv.org/pdf/1707.07239v2>
- **代码：** <https://github.com/hungpham2511/toppra>（**已开源**）
- **核对范围：** 全文主体通读（§I–§VII 问题描述、路径投影线性离散化、后向可控集+前向贪心策略、复杂度 O(mN) 证明、与 TOPP-NI / TOPP-CO 数值基准及多接触动力学/不确定鲁棒扩展；Appendix §A–B）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 通过沿预设几何路径离散递推可控速度区间（后向求解 2-变量小规模 LP 构造可控集，前向贪心取最大可行加速度），提出复杂度仅为 \(\mathcal{O}(mN)\) 且实现 **100%** 求解成功率的 **TOPP-RA**，彻底取代易在零惯性奇异点发散的传统数值积分法（TOPP-NI）。

---

## 核心摘录（来自论文全文）

### 1. 为什么赛车与机械臂需要先“解耦几何路线”，再做时间最优参数化？

给定已知无碰平滑几何路径 \(\mathbf{q}(s),\, s \in [0, s_{\text{end}}]\)（例如通过最小曲率优化求得的赛车中心线），所有二阶约束（电机扭矩上下界、Kamm 摩擦圆/多边锥近似、向心侧向加速度上限 \(v^2 \kappa(s) \le \mu g\)）均可通过求导关系 \(\dot{\mathbf{q}} = \mathbf{q}'\dot{s},\; \ddot{\mathbf{q}} = \mathbf{q}''\dot{s}^2 + \mathbf{q}'\ddot{s}\) 投影为关于状态 \(x_i = \dot{s}_i^2\) 与控制 \(u_i = \ddot{s}_i\) 的离散线性约束凸多面体：
\[
x_{i+1} = x_i + 2\Delta_i u_i,\qquad \mathbf{a}_i u_i + \mathbf{b}_i x_i + \mathbf{c}_i \in \mathcal{C}_i
\]

### 2. 两遍扫描（Backward Reachability + Forward Greedy Pass）

1. **后向可控集递推（\(i = N-1 \to 0\)）：** 令终端容许方速区间 \(K_N = \{\dot{s}_N^2\}\)，在每个离散弧长节点通过求解仅 2 个变量、\(m+2\) 个不等式的超小型 LP（`qpOASES`），递推计算一步前驱可控集 \(K_i = Q_i(K_{i+1})\)。
2. **前向贪心最大加速（\(i = 0 \to N-1\)）：** 在保证下一步状态 \(x_i + 2\Delta_i u_i \in K_{i+1}\) 绝对有退路的条件下，贪心地选出最大容许加速度 \(u_i^*\)，一次扫描给出时间最优速度曲线 \(\dot{s}^*(s)\)。
- **相比 TOPP-NI 与 TOPP-CO 的优势：**
  - 对冗余驱动/摩擦锥约束无需做高维多面体降维投影；
  - 理论复杂度 \(\mathcal{O}(mN)\)（约束数 \(m \ge 22\) 时实测比 TOPP-NI 显著更快）；
  - 跨网格尺度测试取得 **100% 求解成功率**，彻底消除数值积分切换奇异点崩溃，并可自然推广到参数不确定鲁棒包络（Robust LP/CQP）。
- **局限：** 与传统 TOPP 一样，假定**几何路径本身固定**（不会为换取更快速度重新调整走线曲率），且理论 Bang-Bang 加速度切换会导致无限 Jerk（工程上需加一阶插值 `TOPP-RA-intp` 或样条后平滑）。

## 对 wiki 的映射

- 方法页：[时间最优路径参数化（TOPP / TOPP-RA）](../../wiki/methods/time-optimal-path-parameterization.md)
- 任务页：[自主赛车竞速](../../wiki/tasks/autonomous-car-racing.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 2

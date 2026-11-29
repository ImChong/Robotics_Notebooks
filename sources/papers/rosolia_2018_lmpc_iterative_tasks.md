# Learning Model Predictive Control for Iterative Tasks（IEEE TAC 2018 / LMPC）

> 论文来源归档（ingest）

- **标题：** Learning Model Predictive Control for Iterative Tasks: A Data-Driven Control Framework
- **缩写：** LMPC（Learning Model Predictive Control）
- **类型：** paper / lmpc / iterative-control / safe-set / autonomous-car-racing / barc
- **作者：** Ugo Rosolia、Francesco Borrelli
- **机构：** 加州大学伯克利分校 Model Predictive Control Lab（MPC-Berkeley）
- **期刊：** *IEEE Transactions on Automatic Control (TAC)*，Vol. 63, No. 7, pp. 1883–1896，2018（arXiv:1609.01387v7）
- **arXiv：** <https://arxiv.org/abs/1609.01387>
- **PDF：** <https://arxiv.org/pdf/1609.01387v7>
- **代码：** 与 BARC 测试平台 `MPC-Berkeley/barc`（MIT）及上游竞速分支配合，开源参考详见 `sources/repos/barc.md` 与 UPenn `mlab-upenn/LearningMPC`。
- **核对范围：** 核心章节与定理通读（§I–§IV 安全集与值函数理论保证、§V 凸松弛近似与 BARC 竞速算例、§VI 结论）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 提出面向重复性任务的 **LMPC**——利用历史迭代成功轨迹构造终端**样本安全集 \(SS^j\)** 与**终端值函数 \(Q^j(x)\)**，在可证明递归可行性与迭代单调非增代价的前提下，使自主赛车每一圈自动压缩圈速、逼近轮胎摩擦边界。

---

## 核心摘录（来自论文全文）

### 1. 理论支柱：样本安全集与终端值函数递归迭代（§III）

针对周期性/多圈竞速任务，若已有若干条历史可行轨迹 \(j-1\) 跑通全圈：
- **样本安全集（Sampled Safe Set, \(SS^j\)）：** 所有历史上成功到达终点/完成闭环圈的状态轨迹集合。若当前预测轨迹末状态落入 \(SS^j\)，则保证此后必定存在至少一条可行后续序列使车辆留在赛道与约束内。
- **终端值函数（Terminal Cost, \(Q^j(x)\)）：** 记录从历史轨迹上任意状态 \(x \in SS^j\) 到终点所需的实际累计代价（在竞速里即剩余圈时/步数），在多圈数据叠加下逐圈取下包络（Bellman-like 递减）。
- **两大理论性质：** (1) **递归可行性（Recursive Feasibility）** — 只要第 0 圈给出一条保守慢速可行轨，之后每一圈优化均不会陷入死路；(2) **迭代代价非增（Non-Increasing Iteration Cost）** — 随圈数增加，全圈总耗时单调下降或收敛。

### 2. 竞速中的实车可行化（凸松弛 + 重心坐标近似）（§V）

- 直接对离散散点集 \(SS^j\) 施加终端约束会引入整数规划（MIP）；为满足赛车高频实时计算，论文在 BARC（1/10 Dubins + 摩擦圆动力学）实验中提出：
  - 将终端集合松弛为局部近邻历史状态的**凸包（Convex Hull / Barycentric 权重组合）**；
  - 用对应状态的代价凸组合作为终端代价上界近似，将问题退化为快速连续 QP / NLP 求解，成功在 BARC 上演示越跑越快贴近内弯与摩擦圆边缘而不冲出赛道。

### 3. 适用条件与局限

- **静态假设：** 原版 LMPC 严格依赖系统动力学和赛道几何在多圈之间**时不变**；路面突变或前车动态挡路时会破坏历史 \(SS^j\) 的严格安全性，需要结合遗忘窗口或 CBF/避障走廊重构造安全集。

## 对 wiki 的映射

- 实体页：[BARC](../../wiki/entities/barc.md)
- 任务页：[自主赛车竞速](../../wiki/tasks/autonomous-car-racing.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 3 & Stage 6

# Multiple Shooting for Gradient-Based Planning with World Models（arXiv:2612.27954）

> 来源归档（paper · JEPA / 世界模型 / 多重打靶规划）

- **标题：** Multiple Shooting for Gradient-Based Planning with World Models
- **类型：** paper
- **作者：** Oumayma Bounou, Yann LeCun
- **机构：** New York University, AMI Labs
- **发表信息：** arXiv 预印本（v1: 2026-12-17）
- **arXiv：** <https://arxiv.org/abs/2612.27954>
- **HTML：** <https://arxiv.org/html/2612.27954v1>
- **开源状态：** **宣称将开源（截至 2026-12-29 无官方仓库）** — 附录 A.2.10 写明 “Code, configuration files, and trained world-model checkpoints will be released upon publication.”；GitHub 搜索发现第三方基准仓 `drmysore/jepa-planner-benchmark`，非官方发布，不作官方 `code:`。
- **核对范围：** arXiv:2612.27954v1（2026-12-17）HTML 正文 §1–§5、Algorithm 1、Table 1 及附录 A.1–A.6（评测集、世界模型架构、PALM/GRASP/LatCo/基线超参、消融 Table 5–6、PushT 分项 Table 7、停止条件与偏差 Table 8、同预算 SS-Grad 对照 Table 9、倒立摆案例）。
- **通读：** 已完成
- **沉淀到 wiki：** [PALM（潜空间增广拉格朗日多重打靶规划）](../../wiki/entities/paper-palm-multiple-shooting-wm.md)

## 核心内容摘录

### 1. 问题与动机

仅用于预测训练的世界模型在推理时才指定目标，规划器直接决定能力上限。标准 single shooting 仅优化动作 $\bm{u}$ 并通过自回归展开 $f^{[T]}(z_0,\bm{u})$ 评估目标代价，导致：① 预测误差沿时间步累积；② 目标非凸、多局部极小；③ 时间串行无法并行且梯度须穿过 $T$ 次雅可比链。传统多重打靶（multiple shooting）通常用二阶求解器（$\mathcal{O}(T\cdot d^3)$），在高维潜空间（如 $n=1578$）不可扩展。

### 2. 方法：PALM（Planning with Augmented-Lagrangian Multiple shooting）

- **多重打靶重述：** 将中间潜状态 $\bm{z}=[z_1,\dots,z_{T-1}]$ 作为显式优化变量，与动作 $\bm{u}=[u_0,\dots,u_{T-1}]$ 联合优化，动力学作为等式约束 $z_{t+1}=f(z_t,u_t)$；每个约束只调用一次单步预测器（支持多步历史扩展且可跨时间步并行）。
- **多模态增广拉格朗日：** 定义逐时间步、逐模态残差 $c_t^m = S_m(z_{t+1}^m - f(z_t,u_t)^m)$，缩放 $S_m = I/\sqrt{n_m}$（视觉 $n_v=1568$，本体 $n_p=10$），维护**逐维度**乘子 $\lambda_t^m$ 与逐时间步/模态惩罚 $\rho_t^m$：
  $$\mathcal{L}(\bm{u},\bm{z},\bm{\lambda}) = \frac{\alpha_g}{2}\|z_g - f(z_{T-1},u_{T-1})\|_2^2 + \frac{\alpha_u}{Td}\sum_t\|u_t\|_2^2 + \sum_{t,m}(\lambda_t^m)^\top c_t^m + \sum_{t,m}\frac{\rho_t^m}{2}\|c_t^m\|_2^2.$$
- **一阶原始–对偶迭代（Algorithm 1）：**
  - 内层（primal）：固定 $\bm{\lambda},\bm{\rho}$，对 $(\bm{z},\bm{u})$ 跑 $K=5$ 步不精确 Adam（动作投影到边界 $\mathcal{U}$）；
  - 外层（dual，遵循 Nocedal & Wright Algorithm 17.4）：若 $\|c_t^m\|_2^2 > \tau_t^m$ 且 $\rho_t^m < \rho_{\mathrm{limit}}$ 则 $\rho_t^m \leftarrow \gamma\rho_t^m$；否则若超过下限 $\tau_{\min}^m$（设为验证集单步预测 MSE 中位数的一半），更新 $\lambda_t^m \leftarrow \lambda_t^m + \eta\rho_t^m c_t^m$；同步收紧/放宽容差 $\tau_t^m$；
  - 停止判据：所有容差抵达 $\tau_{\min}^m$、或最大总残差 $<\tau_{\mathrm{conv}}=10^{-3}$、或达到 $K_{\max}=800$ 轮外层迭代。
- **物理直觉：** 早期放松动力学约束允许状态节点穿过不可行区域（如穿墙、倒立摆直奔直立点），随后随着 $\rho,\lambda$ 增长逐渐拉回到动力学一致轨迹。

### 3. 实验设置与主要结果（DINO-WM 骨干，开环规划，单张 A100）

- **世界模型：** 冻结 DINOv2-S（$14\times14\times384$）+ 可训练 CNN projector（$14\times14\times8=1568$）+ 10 维本体嵌入（$n=1578$）+ 6 层因果 ViT 预测器；训练用 $H=3$，规划用 $H=1$（`frameskip=5`）。
- **专家目标评测集：** 目标取自专家轨迹后第 $k$ 步（区别于此前非最优数据集采样），Wall $k\in\{25,30,40,50\}$（同侧/穿门）、PointMaze passthrough $k\in\{10,15,20,25\}$ / rest $k\in\{25,30,35,40\}$、PushT $k=25$（9 组平移×旋转）。
- **Table 1 成功率（%，3 seeds 均值±标准差；LatCo 单 seed）：**

| Planner | Wall 同侧 | Wall 穿门 | PointMaze passthrough | PointMaze rest | PushT |
|---|---:|---:|---:|---:|---:|
| CEM（采样） | 99.8±0.1 | 97.4±0.1 | 91.7±0.4 | 86.8±0.4 | 39.7±0.5 |
| MPPI（采样） | 99.3±0.1 | 96.0±0.5 | 90.2±1.0 | 96.8±0.6 | 30.4±0.2 |
| SS-Grad（单打靶） | 82.8±0.5 | 61.7±0.8 | 55.3±1.0 | 29.5±0.9 | **40.3±0.4** |
| GRASP（纯惩罚） | 74.3±0.6 | 55.0±0.4 | 71.1±0.8 | 35.6±1.3 | 37.9±0.2 |
| LatCo†（二阶 GN） | **99.7** | 27.2 | 63.7 | 15.9 | 28.8 |
| **PALM** | 98.6±0.3 | **85.6±0.1** | **87.9±0.8** | **60.6±0.5** | 37.6±0.3 |

- **注：** 摘要称最长 Wall 穿门任务为 `82%` vs 其余梯度法至多 `31%`；正文 §4.2 具体报告 $k=50$ 穿门为 **78.1%** vs SS-Grad 31.1%、GRASP 26.1%、LatCo 7.3%（保留两处原文表述差异以备核查，以正文分项表为准）。
- **墙钟效率（50 对 batch，A100）：** PointMaze passthrough $k=25$ 达到 70% 成功率 PALM 需 **8.5 s**（MPPI 13.7 s / CEM 30.7 s）；Wall crossing $k=50$ 达到 50% 需 **14.4 s**（MPPI 19.7 s / CEM 26.3 s）。
- **逃离不良驻点：** Wall 上 47.3% 的样本 SS-Grad 目标损失 $>0.1$ 而 PALM $<0.1$（反向仅 3.3%）；PointMaze 为 54.7% vs 1.0%。同目标同预算（$\alpha_u=0$，4000 步）下 SS-Grad 成功率反而再降 5–6 个点。
- **关键消融（Table 5，25 集均值）：** 完整 PALM **74.1%**；去掉乘子（纯惩罚）68.2%（−6 pp，rollout loss 翻倍多）；改为 LatCo 式标量范数约束 61.1%（−13 pp）；固定 $\rho$ 调优后 73.5% 但对 $\rho$ 极其敏感（$\rho=1$ 跌至 32.9%）且残差高 $2.1\times$。

### 4. 局限

- 仅评测**开环规划**，未验证闭环 MPC。
- 仅在 2D 导航/操作与 2 维连续动作（frameskip 后 10 维）及单一世界模型骨干（DINO-WM）上评测；PushT 上所有规划器均约 37–41%，PALM 无明显优势且 48.2% 触发迭代上限。
- 存在世界模型利用（model exploitation）失败案例：节点与模型 rollout 穿墙抵达目标，但真实仿真被墙阻挡（Figure 10）。
- PointMaze 最难 rest 集（$k=40$）节点–滚动最大相对偏差达 0.340，存在误差积累。
- 官方代码、配置与权重尚未公开。

---
type: entity
project_id: palm-multiple-shooting-wm
arxiv: "2612.27954"
venue: "arXiv 2026"
tags: [paper, jepa, world-model, planning, trajectory-optimization, nyu, ami-labs]
status: complete
updated: 2026-12-29
original:
  - ../../sources/papers/palm_multiple_shooting_arxiv_2612_27954.md
sources:
  - ../../sources/papers/palm_multiple_shooting_arxiv_2612_27954.md
  - ../../sources/blogs/wechat_deepblue_lecun_jepa_10_papers_2026-12-29.md
related:
  - ./paper-temporal-straightening.md
  - ./paper-lewm.md
  - ./paper-shooting-for-contact.md
  - ../methods/trajectory-optimization.md
  - ../methods/model-predictive-control.md
  - ../methods/generative-world-models.md
summary: "PALM（arXiv:2612.27954，NYU/AMI Labs）：面向高维学习潜动力学的一阶增广拉格朗日多重打靶规划器，将中间潜状态显式列为优化变量，避免长链反向传播与误差累积；截至 2026-12-29 官方代码待发布。"
---

# PALM（潜空间世界模型的一阶增广拉格朗日多重打靶规划）

**Multiple Shooting for Gradient-Based Planning with World Models**（[arXiv:2612.27954](https://arxiv.org/abs/2612.27954)，v1 2026-12-17）由 **纽约大学（NYU）** 与 **先进机器智能实验室（AMI Labs）**（Oumayma Bounou、Yann LeCun）提出：将经典最优控制的多重打靶法改写为适合高维潜空间的一阶原始–对偶增广拉格朗日求解器 **PALM**。注意区分于同名语言模型 PaLM 及具身模型 [PaLM-E](./paper-palm-e-embodied-language-model.md)。

## 一句话定义

**一种面向高维学习潜动力学的一阶多重打靶规划器：将中间潜状态与动作联合优化，并通过逐维度增广拉格朗日乘子与自适应惩罚系数逐步收紧单步动力学约束，以绕开单次打靶的局部极小与误差累积。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PALM | Planning with Augmented-Lagrangian Multiple shooting | 本文提出的一阶增广拉格朗日多重打靶规划器 |
| SS-Grad | Single-Shooting Gradient descent | 仅优化动作、沿预测器自回归展开求梯度的基线 |
| CEM | Cross-Entropy Method | 通过群体采样与精英重拟合搜索动作序列的规划器 |
| MPPI | Model Predictive Path Integral | 基于指数加权精英采样的随机轨迹优化规划器 |
| LatCo | Latent-Space Collocation | 采用二阶阻尼 Gauss–Newton 与标量乘子的潜空间配点基线 |
| GRASP | (Lifted-state penalty planner baseline) | 用纯二次惩罚加噪声/stop-grad/单打靶精炼的状态提升规划基线 |

## 为什么重要

- **直击单次打靶三大结构性瓶颈：** 世界模型仅按预测目标训练，推理时单次打靶自回归展开 $f^{[T]}(z_0,\bm{u})$ 会累积模型误差、陷入不良局部极小且强制时间串行。
- **把经典多重打靶搬进高维潜空间：** 传统二阶多重打靶（如 SQP/IPOPT/LatCo）复杂度达 $\mathcal{O}(T\cdot d^3)$，难以直接用于 $n=1578$ 维视觉潜状态；PALM 用一阶 Adam 求解内层子问题，免除 Hessian 分解。
- **揭示“乘子更新”与“逐维约束”的决定性作用：** 消融证明仅把状态列为变量远远不够——去掉乘子退化为纯惩罚掉 6 pp，退回标量范数约束掉 13 pp。
- **与表征拉直正交：** [Temporal Straightening](./paper-temporal-straightening.md) 从训练期塑造潜几何，PALM 从推理期改变优化转录，两者共同补全基于梯度潜规划的方法谱系。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 纽约大学（NYU）、先进机器智能实验室（AMI Labs） |
| 发表 | arXiv 预印本 v1（2026-12-17） |
| 骨干世界模型 | DINO-WM（冻结 DINOv2-S + $14\times14\times8$ CNN projector + 10 维本体嵌入 = $n=1578$ + 6 层因果 ViT） |
| 评测协议 | 开环规划，专家轨迹构造难度分级目标（Wall / PointMaze / PushT） |
| 开源状态 | **宣称将开源（截至 2026-12-29 无官方仓库）** — 论文附录 A.2.10 声明录用后发布代码、配置与检查点；第三方复现基准仓不作官方 `code:` |

## 核心原理

### 多重打靶约束重述与多模态增广拉格朗日

引入中间潜状态 $\bm{z}=[z_1,\dots,z_{T-1}]$ 与动作 $\bm{u}=[u_0,\dots,u_{T-1}]$ 共同优化，使每个动力学约束仅调用一次单步预测器（支持多步历史扩展且可跨时间步并行）：

$$\min_{\bm{u},\bm{z}}\;\frac{\alpha_g}{2}\|z_g - f(z_{T-1},u_{T-1})\|_2^2 + \frac{\alpha_u}{Td}\sum_{t=0}^{T-1}\|u_t\|_2^2\quad\text{s.t.}\quad z_{t+1}=f(z_t,u_t),\;u_t\in\mathcal{U}.$$

对多模态潜状态（视觉 $n_v=1568$、本体 $n_p=10$），定义按维度逆平方根缩放 $S_m=I/\sqrt{n_m}$ 的残差 $c_t^m=S_m(z_{t+1}^m-f(z_t,u_t)^m)$，构造含**逐维度**乘子 $\lambda_t^m$ 与逐时间步/模态惩罚 $\rho_t^m$ 的增广拉格朗日：

$$\mathcal{L}(\bm{u},\bm{z},\bm{\lambda}) = \frac{\alpha_g}{2}\sum_m\|c_{T-1}^m\|_2^2 + \frac{\alpha_u}{Td}\sum_t\|u_t\|_2^2 + \sum_{t=0}^{T-2}\sum_m\left[(\lambda_t^m)^\top c_t^m + \frac{\rho_t^m}{2}\|c_t^m\|_2^2\right].$$

### 流程总览

```mermaid
flowchart LR
  Init["初始化动作 u (高斯) 与潜节点 z (起终点插值加噪)"] --> Primal["内层 Primal: K=5 步 Adam 联合更新 (z, u) 并投影动作边界"]
  Primal --> Res["并行单步调用预测器 f 计算残差 c_t^m"]
  Res --> Check{"残差 > 容差 tau_t^m 且 rho < rho_limit?"}
  Check -- "是" --> Grow["惩罚系数放大: rho <- gamma * rho"]
  Check -- "否且 >= tau_min" --> Dual["对偶更新: lambda <- lambda + eta * rho * c"]
  Grow --> Tol["自适应收紧/放宽容差 tau_t^m"]
  Dual --> Tol
  Tol --> Stop{"满足地板/收敛阈值或达 K_max=800?"}
  Stop -- "否" --> Primal
  Stop -- "是" --> Out["输出动作序列 u (开环执行)"]
```

早期动力学约束较松时，潜节点可直接“穿过”墙壁或直奔倒立摆直立点，避免被单一前向 rollout 卡在墙前；随着 $\rho,\lambda$ 增大，真实动作 rollout 逐步向节点收敛直至满足动力学一致。

## 源码运行时序图

**不适用** — 截至 2026-12-29，官方论文附录 A.2.10 仅声明 “Code, configuration files, and trained world-model checkpoints will be released upon publication.”，尚无公开官方源码仓库可核对。待官方仓库发布后再补写基于实际源码入口的时序图。

## 工程实践

| 参数（论文 Table 3） | 设定与工程含义 |
|---|---|
| 容差地板 $\tau_{\min}^m$ | 设为验证集单步预测 MSE 中位数的一半（避免强行拟合模型固有噪声） |
| 惩罚调度 | $\rho_{\mathrm{init}}=1$，增长倍率 $\gamma=5$，上限 $\rho_{\mathrm{limit}}=2\times10^4$，乘子步长 $\eta=0.1$ |
| 容差调度 | 首轮按 $r=0.95$ 标定，收缩/放宽因子 $\beta_-=0.5$ / $\beta_+=1.1$，全局收敛 $\tau_{\mathrm{conv}}=10^{-3}$ |
| 内/外层预算 | 内层 $K=5$ 步不精确 Adam，最多 $K_{\max}=800$ 外层迭代（`lr_z=1`，`lr_a` 按任务取 `1e-2`/`2e-1`/`2e-2`） |
| 终端权重与动作正则 | $\alpha_g = 10^4\cdot\max(1,T-4)$ 随视界线性增大；$\alpha_u=0$ |
| 停止判据 | 全部容差抵达 $\tau_{\min}^m$、或最大总残差 $<\tau_{\mathrm{conv}}$、或达迭代上限；batch 内已收敛样本冻结等待其余样本 |

> 核查提示：GitHub 搜索可见第三方基准仓 `drmysore/jepa-planner-benchmark`，非作者官方发布，复现与数值口径请以官方后续开源为准。

## 实验与评测

### 1. 成功率总表（Table 1，%，开环执行，3 seeds 均值±标准差；LatCo 单 seed）

> **评测集口径提醒：** 本文从**专家轨迹**后第 $k$ 步采样目标（保证 $k$ 严格刻画难度），与 DINO-WM / [Temporal Straightening](./paper-temporal-straightening.md) 的数据集轨迹采样协议不同，**数字不可直接横比**。

| 规划器 | 类型 | Wall 同侧 | Wall 穿门 | PointMaze passthrough | PointMaze rest | PushT |
|---|---|---|---|---|---|---|
| CEM | 采样 | 99.8±0.1 | 97.4±0.1 | 91.7±0.4 | 86.8±0.4 | 39.7±0.5 |
| MPPI | 采样 | 99.3±0.1 | 96.0±0.5 | 90.2±1.0 | 96.8±0.6 | 30.4±0.2 |
| SS-Grad | 梯度（单打靶） | 82.8±0.5 | 61.7±0.8 | 55.3±1.0 | 29.5±0.9 | **40.3±0.4** |
| GRASP | 梯度（纯惩罚） | 74.3±0.6 | 55.0±0.4 | 71.1±0.8 | 35.6±1.3 | 37.9±0.2 |
| LatCo† | 二阶 GN（配点） | **99.7** | 27.2 | 63.7 | 15.9 | 28.8 |
| **PALM** | **一阶 AL 多重打靶** | 98.6±0.3 | **85.6±0.1** | **87.9±0.8** | **60.6±0.5** | 37.6±0.3 |

- **摘要与正文数值核对说明：** 摘要写最长 Wall 穿门任务为 `82%`（对比其余梯度法至多 `31%`）；正文 §4.2 具体报告 $k=50$ 穿门为 **78.1%**（vs SS-Grad 31.1%、GRASP 26.1%、LatCo 7.3%）。阅读与引用时以正文分项表为准并标注 v1 存在该表述差异。
- **墙钟效率（单张 A100，50 对 batch）：** PointMaze passthrough $k=25$ 达到 70% 成功率 PALM 需 **8.5 s**（MPPI 13.7 s / CEM 30.7 s）；Wall crossing $k=50$ 达到 50% 需 **14.4 s**（MPPI 19.7 s / CEM 26.3 s）。但在最难任务上采样规划器最终成功率仍最高。
- **逃离不良驻点：** Wall 上 **47.3%** 的样本 SS-Grad 目标损失 $>0.1$ 而 PALM $<0.1$（反向 3.3%）；PointMaze 为 **54.7%** vs 1.0%。同目标同预算（$\alpha_u=0$，4000 步）下 SS-Grad 成功率反而再降 5–6 pp（Table 9）。
- **组件消融（Table 5，25 集均值）：** 完整 PALM **74.1%**；去掉乘子 68.2%（−6 pp，rollout 损失翻倍多）；改为标量范数约束 61.1%（−13 pp）；固定 $\rho$ 调优后 73.5%，但未调优时（$\rho=1$）骤降至 32.9% 且动力学残差高 $2.1\times$。

## 结论

**PALM 证明一阶增广拉格朗日多重打靶可直接扩展到高维学习潜空间（$n=1578$），在不堆砌噪声或 stop-grad 技巧的前提下显著优于单打靶与其他梯度规划器，并在长距离导航中比采样规划器更快达到高成功率。**

1. **变量提升本身不够，必须配逐维乘子与自适应惩罚：** 去乘子掉 6 pp，退回标量约束掉 13 pp，固定 $\rho$ 极度敏感。
2. **用模型单步误差标定容差地板：** 把 $\tau_{\min}^m$ 设为验证集 MSE 中位数一半，既确保近似可行又避免过度拟合预测器误差。
3. **采样规划器仍是绝对上限：** 难题最终成功率仍由 CEM/MPPI 领跑；PALM 的核心优势是更低墙钟开销达到可用解，适合未来接入闭环 MPC 或作热启动。
4. **对模型漏洞更敏感：** 放松约束虽能绕过墙体卡点，但也可能利用预测器失真“穿墙”（Figure 10），高保真动力学与分布内约束仍不可缺。
5. **当前验证边界严格停留在开环 2D 仿真：** 未测闭环 MPC、PushT 上无显著优势、官方代码尚未公开。

## 与其他工作对比

| 规划器 | 状态变量 | 动力学约束方式 | 求解阶数 | 核心局限 |
|---|---|---|---|---|
| SS-Grad | 无（仅动作） | 自回归展开 | 一阶 | 长视界梯度链长、误差累积、易卡壁障 |
| CEM / MPPI | 无（仅动作） | 自回归群体评估 | 零阶采样 | 采样量随动作维数增长，耗时高 |
| GRASP | 显式潜状态 | 纯二次惩罚 + 噪声 / stop-grad / 单打靶精炼 | 一阶 | 缺乘子导致目标损失偏高、需多套启发式 |
| LatCo | 显式潜状态 | 标量范数约束 + 标量乘子 | 二阶阻尼 GN | $\mathcal{O}(T\cdot d^3)$ 扩展性差，穿墙任务仅 27.2% |
| **PALM** | **显式潜状态** | **逐维度增广拉格朗日 + 自适应 $\rho$** | **一阶 Adam** | **仅开环 2D；易利用模型漏洞；PushT 无优势** |
| [Temporal Straightening](./paper-temporal-straightening.md) | （模型训练侧） | 曲率正则拉直潜轨迹 | — | 正交方法：改善几何地形，可与 PALM 叠加 |

## 局限与风险

- **仅开环规划：** 尚未验证闭环 MPC 重规划下的热启动收益与鲁棒性。
- **单一骨干与 2D 动作：** 仅在 DINO-WM（冻结 DINOv2）与 2 维连续动作（frameskip 后 10 维）上评测；PushT 上所有规划器均约 37–41%，48.2% 的 PALM 回合触发迭代上限。
- **模型利用风险：** Figure 10 展示节点与世界模型 rollout 穿墙抵达目标但真实仿真撞墙；缺少把状态节点拉回训练分布内的机制。
- **节点–滚动偏差：** PointMaze 最难 rest 集（$k=40$）上单步微差累积使最大相对偏差达 **0.340**。
- **源码未公开：** 截至 2026-12-29 无官方仓库，暂不可直接复现实验表格。

## 关联页面

- [Temporal Straightening](./paper-temporal-straightening.md) — 同组从模型表征几何侧互补改善梯度规划地形
- [LeWorldModel（LeWM）](./paper-lewm.md) — 端到端像素 JEPA 世界模型基座，可作为 PALM 的潜在替换骨干
- [Shooting for Contact](./paper-shooting-for-contact.md) — 机器人全身运动重定向中的接触隐式直接多重打靶（二阶 NLP 对照）
- [Trajectory Optimization](../methods/trajectory-optimization.md) — 单次打靶、多重打靶与配点法基础方法页
- [Model Predictive Control](../methods/model-predictive-control.md) — 未来接入闭环重规划的目标控制框架
- [Generative World Models](../methods/generative-world-models.md) — 世界模型总体方法入口
- [WAM 纵深路线](../../roadmap/depth-wam.md) — Stage 1 世界模型与动力学基座

## 参考来源

- [PALM v1 原文通读归档（arXiv:2612.27954v1）](../../sources/papers/palm_multiple_shooting_arxiv_2612_27954.md)
- [深蓝AI 2026 年度十篇 JEPA 盘点归档](../../sources/blogs/wechat_deepblue_lecun_jepa_10_papers_2026-12-29.md)

## 推荐继续阅读

- [arXiv:2612.27954v1 HTML 全文](https://arxiv.org/html/2612.27954v1)
- [Oumayma Bounou 主页（跟踪后续代码发布）](https://oumayb.github.io/)
- [Nocedal & Wright, Numerical Optimization（Algorithm 17.4 增广拉格朗日调度来源）](https://doi.org/10.1007/978-0-387-40065-5)

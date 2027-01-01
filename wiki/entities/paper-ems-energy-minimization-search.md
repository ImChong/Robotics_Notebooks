---
type: entity
project_id: ems-energy-minimization-search
tags: [paper, planning, optimization, energy-based-model, reasoning, harvard]
status: complete
updated: 2027-01-01
arxiv: "2612.07853"
project: https://energy-based-model.github.io/ems/
code: https://github.com/energy-based-model/ems
original:
  - ../../sources/papers/ems-arxiv-2612-07853.md
related:
  - ../methods/trajectory-optimization.md
  - ../methods/graph-search-dijkstra-astar.md
  - ../concepts/diffusion-model.md
  - ./paper-compositional-generalization-diffusion-planning.md
sources:
  - ../../sources/papers/ems-arxiv-2612-07853.md
  - ../../sources/sites/ems.md
summary: "EMS 用平衡匹配与可选对比监督学习固定能量面，以候选梯度搜索统一离散推理与轨迹规划；四项推理 NFE 明显减少，但大迷宫轨迹拼接显著落后扩散基线。"
---

# EMS：Unifying Reasoning and Planning through Energy Minimization

## 一句话定义

EMS（Energy Minimization Search）把推理与规划统一成对条件化候选的能量最小化：训练时学习既能打分又能给出修正方向的固定能量面，推理时再分配候选数量与迭代预算。作者 Adrian Rodriguez、Angelica Kim、Yunhui Guo、Yilun Du（UT Dallas、Harvard），arXiv v1 首页标注 NeurIPS 2026。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| EMS | Energy Minimization Search | 固定能量面搜索 |
| EqM | Equilibrium Matching | 平衡匹配梯度监督 |
| EBM | Energy-Based Model | 能量模型 |
| NFE | Number of Function Evaluations | 网络前向评估次数 |
| GD / ULA / PEM | Gradient Descent / Unadjusted Langevin Algorithm / Parallel Energy Minimization | 三种候选优化方法 |

## 为什么重要

同一个函数兼顾候选排序和修正方向，可用推理算力探索多个可能解，不必训练不同噪声时间条件下的多个能量面；提供学习代价与经典规划器结合的思路。

## 核心机制

1. 条件 $x$ 是图约束、线索或起止位置；候选 $y$ 是连续松弛的离散赋值或轨迹。定义非负能量 $E_\theta(x,y)=\frac12\|z_\theta(x,y)\|^2$。
2. EqM（Equilibrium Matching）：从干净示范 $y$ 和标准高斯噪声 $\epsilon$ 随机构造 $y_\gamma=\gamma y+(1-\gamma)\epsilon$，梯度监督目标为 $\lambda(1-\gamma)(\epsilon-y)$；沿负梯度修正。网络不接收 $\gamma$，所以推理不必跨噪声时间调度。
3. 可选 CL（Contrastive Learning）：任务特定破坏构造负例，正负共用噪声与插值；使正例能量更低。总损失为 EqM 加 $\beta$ 倍 CL。填字与迷宫取 $\beta=0$。
4. 全局候选能量可直接学习；也可把边、子句、行列的局部能量求和，由共享变量累计梯度。GD（梯度下降）、ULA（带噪 Langevin 更新）、PEM（并行重采样与修正）在同一固定能量面搜索，再选择低能候选并解码。轨迹拼接例外：逐段条件更新，按重叠误差选择。

```mermaid
flowchart TD
  A["示范与任务条件"] --> B["随机插值与任务负例"]
  B --> C["EqM 梯度监督与可选对比损失"]
  C --> D["固定时间无关能量面"]
  D --> E["多个噪声初始化候选"]
  E --> F["梯度搜索或重采样"]
  F --> G["排序 选择 解码"]
  G --> H["离散解或轨迹"]
```

## 评测证据

| 任务 | EMS | 主要对照及限定 |
|---|---|---|
| 图染色 | 8 分布中平均冲突均最低；Holme Kim Large 3.4 | DiffEBM 59.0；每分布仅 5 图 |
| 8 皇后 | 100/100 | DiffEBM 97/100；9、10 皇后需重新训练 |
| 3-SAT | 64.7/100；子句 99.41% | 预训练 DiffEBM 57/100、99.51%；全式微调 DiffEBM 91/100 |
| 填字 | 字母 80.4%，单词 51% | DiffEBM 80.4/50.5%；ToT 单词 60% |
| 最短路 | 15/25 节点首动作 93.18/94.03% | IRED 92.6/91.9%，同为 110 次 refinement NFE，不是整路成功率 |
| Ghugare 完整轨迹 | Medium/Large 33.67/8.86% | DD 30/0%，绝对成功率低 |
| OGBench 拼接 | Medium/Large/Giant 100/70/8% | CompDiffuser 100/100/68%；EMS 单种子 vs 基线五种子均值 |

Table 8 中四个推理任务模型参数少约 33–40%；图染色总 NFE 64,128 vs 64,320,128，8 皇后 2,688 vs 5,377,024，3-SAT 103,424 vs 5,377,024，填字 501 vs 5,377,024。比较针对给定 DiffEBM+PEM 实现（多次扩散内循环），不是所有扩散推理的普遍加速，也不是实际壁钟时延。不同候选或约束规模影响计算量。

## 与经典图搜索和扩散规划的对比

- Dijkstra / A* 在给定边代价及适当启发式条件下具有明确的最优性保证；EMS 通过学习能量与连续候选梯度搜索，适合组合约束但没有相同保证，不能仅凭首动作准确率替代图搜索。
- 对 DiffEBM+PEM，固定能量面避免多重时间条件搜索的开销；对 CompDiffuser，大迷宫拼接反而明显落后，说明局部能量的协调并未解决长程规划困难。

## 工程实践与源码

- 公开训练、推理、评估配置：`reasoning/` 四任务；`planning/ired-eqm/` 最短路；`planning/compeqm/` OGBench 拼接。根许可 Apache-2.0，上游子目录许可单独遵守。仓库未见模型权重或 Ghugare 完整轨迹独立实现目录；数据部分外部下载，非一键复现实验全部结果。
- `reasoning/eqm.py` 实现插值与梯度目标；`samplers.py` 对候选求 autograd 梯度；推理按任务配置选步长、步数与候选数。最短路 `infer.py` 最后额外评分一次。
- 拼接实现每段 160 点、邻段重叠 56 点，40 候选、50 次从左至右的迭代，起止位置钉住。相邻片段条件更新时冻结上下文，候选按重叠误差选取再指数混合；并非对全轨迹能量联合求导。低层控制器以位置比例控制执行；大迷宫允许重规划，未显式检查碰撞。
- 复现应记录随机种子、数据/权重、NFE（含最终排序）、壁钟、成功及碰撞率；先小规模任务验证能量排序是否与真实可行性一致。当前未复现训练/评测，无 PyTorch 环境。

## 局限与风险

- 统一的是学习形式而非单一模型或跨任务权重；架构、梯度尺度、步长、候选数等仍需按任务选择。
- 能量不是安全或可行性证明；N 皇后空对角线可能被行能量错误惩罚，必须解码校验。3-SAT 去掉 CL 后消融无法求解任何整式。
- 大迷宫拼接性能明显落后扩散对照，增加搜索步数未带来稳定提升；没有真实机器人部署证据。

## 关联页面

- [轨迹优化](../methods/trajectory-optimization.md)：将手工代价换成学习兼容性目标，但物理约束与安全仍应显式验证。
- [Dijkstra 与 A* 图搜索](../methods/graph-search-dijkstra-astar.md)：给定显式图和边代价时可作确定性规划基线，与学习能量搜索的可行性和最优性口径不同。
- [扩散模型](../concepts/diffusion-model.md)：固定能量面区别于噪声时间条件化的去噪轨迹。
- [组合泛化扩散规划](./paper-compositional-generalization-diffusion-planning.md)：对照局部条件与长时域拼接的结构设计。

## 结论

EMS 证明固定能量面可作为离散推理与连续规划的共同学习接口，但不是单一通用控制器。最有说服力的结果在局部约束组合与推理预算，真实机器人部署及长程拼接的可靠性仍待验证。

## 继续阅读

先读原文 §3 和附录 A.3 理解与扩散搜索的 NFE 比较，再读 C.3 核查拼接失败机制。

## 参考来源

- [原文归档](../../sources/papers/ems-arxiv-2612-07853.md)
- [项目与代码归档](../../sources/sites/ems.md)

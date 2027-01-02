---
type: entity
tags:
  - paper
  - domain-randomization
  - sim2real
  - bayesian-optimization
status: complete
updated: 2027-01-02
arxiv: "2003.02471"
related:
  - ../methods/reinforcement-learning.md
  - ../methods/model-based-rl.md
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/freedof_sim2real_15_muratore-bayesian-optimization-domain-randomization.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "用贝叶斯优化调 DR 分布，只需成功率等稀疏表现信号，无需逐时刻轨迹对齐。"
original: ../../sources/papers/freedof_sim2real_15_muratore-bayesian-optimization-domain-randomization.md
authors:
  - "Fabio Muratore"
  - "Christian Eilers"
  - "Michael Gienger"
  - "Jan Peters"
---

# Data-efficient domain randomization with Bayesian optimization

**Data-efficient domain randomization with Bayesian optimization**（[arXiv:2003.02471](https://arxiv.org/abs/2003.02471)）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[15/44]**，归类 **域随机化**。

> 署名核对（2027-01-02）：[arXiv:2003.02471v4 作者元数据](https://arxiv.org/abs/2003.02471v4)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

用贝叶斯优化调 DR 分布，只需成功率等稀疏表现信号，无需逐时刻轨迹对齐。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BO | Bayesian Optimization | 贝叶斯优化 |
| DR | Domain Randomization | 域随机化 |
| Sim2Real | Simulation to Real | 仿真到真机 |

## 为什么重要

- 降低真机数据代价的 DR 调参路线。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **域随机化** 节点。
- 开源结论：**待核实**（步骤 2.5，2026-09-20）。

## 流程总览

```mermaid
flowchart TD
    A["初始化阶段：从 Φ 随机采样 n_init 组<br/>域分布参数 φ"] --> B["下层：PolOpt 在随机化仿真器 ν(ξ;φ) 中训练策略 θ*"]
    B --> C["在目标域（真机）评估 n_τ 次 rollout<br/>得到回报估计 Ĵreal(θ*)"]
    C --> D["把 (φ, Ĵreal) 加入数据集 D<br/>更新高斯过程 GP 后验"]
    D --> E["上层：最大化 acquisition function<br/>得到新的 φ*"]
    E --> F["PolOpt 在 ν(ξ;φ*) 中训练策略 θ*"]
    F --> G["目标域评估 Ĵreal(θ*)"]
    G --> H["增广 D 并更新 GP"]
    H --> I{"Ĵreal ≥ J_succ<br/>或达到最大迭代数？"}
    I -->|"否"| E
    I -->|"是"| J["输出 MAP 域分布参数 φ* 与策略 π(θ*)"]
```

图依据：论文 §III 与 Algorithm 1（BayRn）。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | arXiv 2020 |
| **文内章节** | 域随机化 |
| **要点** | BO 搜索随机化超参，以任务表现作为黑盒目标。 |
| **开源** | **待核实** |


## 源码运行时序图

**不适用（待核实）** — 截至 2026-09-20 以项目页/论文 Code availability 为准；入库未核验可运行入口。


## 实验与评测

- **本页为索引级节点**（FreeDof 44 篇梳理 [15/44]）：正文固化文内角色与机制要点，**未转存原文实验表**。
- **回原文须核对的证据**：本页要点是「BO 搜索随机化超参，以任务表现作为黑盒目标」，对应证据是 BO 迭代过程的黑盒目标曲线，以及与随机 / 网格搜索基线的**样本效率**对比。
- **读法：** 先对齐平台、任务、指标定义与成功阈值，再读任何数字；勿从公众号摘录外推。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **域随机化**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | BO 的收益与随机化参数维度、单次评估噪声强相关；低维低噪声下的加速比不可外推到高维设置。 |
| **开源状态** | **待核实** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 结论

**真机数据贵时，稀疏奖励 BO 比全轨迹拟合更可行，但样本效率仍有限。**

1. 文内角色：域随机化 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：BO 搜索随机化超参，以任务表现作为黑盒目标。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 关联页面

- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：BayRn 利用目标域稀疏回报通过贝叶斯优化迭代更新域随机化分布，以系统性缩小 Sim2Real 迁移差距。
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：该方法将下层随机化仿真中的强化学习策略优化嵌入上层高斯过程与采集函数驱动的黑盒调参闭环。

## 工程实践

要分别计算每个候选在仿真内训练的开销和贝叶斯优化外环的真实评估成本；实机随机种子和安全停止条件应固定。

## 局限与风险

外环仍需要真机交互和事先给定的分布参数化范围；随参数维数与有噪真实评价扩展未在两平台小维度实验中证实。

### 固定版本证据

BayRn 以随机化分布参数为贝叶斯优化输入，以该分布内仿真训练所得策略的真机累计回报为观测；在 Furuta 摆和 Barrett WAM 接球验证，不需要逐时刻真机轨迹对齐。

## 参考来源

- [freedof_sim2real_15_muratore-bayesian-optimization-domain-randomization.md](../../sources/papers/freedof_sim2real_15_muratore-bayesian-optimization-domain-randomization.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)
- [arXiv PDF](https://arxiv.org/pdf/2003.02471)：已通读方法部分（实验与附录以略读为准）：§II 背景、§III BayRn 与 Algorithm 1、§IV 实验设定开头

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2003.02471)
- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)

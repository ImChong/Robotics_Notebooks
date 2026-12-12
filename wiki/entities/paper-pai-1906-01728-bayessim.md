---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-12
arxiv: "1906.01728"
summary: "对参数采样、在模拟器中运行策略，用轨迹摘要与参数配对训练条件密度模型；再用代表观测系统的轨迹摘要推断多模态后验，采样该后验训练或评估控制器。"
related:
  - ../methods/sim2real-joint-sysid-experiment-design.md
  - ../methods/sim2real-transfer-workflow.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../tasks/locomotion.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
sources:
  - ../../sources/papers/primary_pai_1906_01728.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/papers/pai_awesome_1906_01728_bayessim.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
original:
  - ../../sources/papers/primary_pai_1906_01728.md
---

# BayesSim · BayesSim：由观测轨迹估计仿真参数后验

## 一句话定义

对参数采样、在模拟器中运行策略，用轨迹摘要与参数配对训练条件密度模型；再用代表观测系统的轨迹摘要推断多模态后验，采样该后验训练或评估控制器。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| ABC | Approximate Bayesian Computation，近似贝叶斯计算 |
| RFF | Random Fourier Features，随机傅里叶特征 |

## 为什么重要

在多个参数组合都能解释观测时，后验比单点标定更适合表达不确定性。

## 流程总览

```mermaid
flowchart TD
  PRIOR["提议先验 p̃(θ)\n采样仿真器参数 θn"] --> SIM["仿真器运行 xn=g(θn)\n轨迹提取统计量 ψ(S,A)"]
  SIM --> DATA["数据集 (θn, xn)"]
  DATA --> TRAIN["最大化对数似然 L(φ)\n训练 qφ(θ|x)：混合高斯密度网络\n特征 Φ(x)：QMC 随机傅里叶特征或两层 NN"]
  REAL["真实轨迹 xr\n同样提取统计量"] --> POST
  TRAIN --> POST["后验恢复\n对 qφ(θ|xr) 按 p(θ)/p̃(θ) 修正"]
  POST --> SAMPLE["从后验采样 θ\n先采混合分量 k，再采高斯"]
  SAMPLE --> POLICY["域随机化策略训练\n最大化 J(β)，实验中用 PPO"]
```

图依据：§III–IV、表 I、Fetch Push/Slide 实验与附录。这是论文方法图，不是源码运行时序图。

## 评测与指标

表 I 的 Fetch Slide 摩擦参数评估中，RFF 后验在真实参数处的对数密度为 2.391 ± 0.06，ε-free 为 1.614 ± 0.12；这里的目标物理参数来自模拟实验，不是实体机械臂标定。

## 工程实践

固定辨识用策略与轨迹特征，在不同动作激励下检查多解是否可区分；用未参与推断的轨迹评估生成后验。

## 局限与复现状态

论文提供 rafaelpossas/bayes_sim 作者仓，未核实固定版本；不可观测参数可能仍不可辨识。

## 与其他工作对比

BayesSim 估计仿真参数的条件后验，SimOpt 则依托特定策略的轨迹差异迭代更新仿真分布。

## 结论

后验范围应保留不可辨识性，不把最可能参数称作直接实测的物性。

## 关联页面

- [Sim2Real Joint SysID Experiment Design（关节动力学辨识实验设计）](../methods/sim2real-joint-sysid-experiment-design.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [Locomotion](../tasks/locomotion.md)
- [Sim2Real 四条路线：44 篇参考文献阅读坐标](../overview/freedof-sim2real-44-papers-technology-map.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/1906.01728v1)
- [原文核对记录](../../sources/papers/primary_pai_1906_01728.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)
- [pai_awesome_1906_01728_bayessim.md](../../sources/papers/pai_awesome_1906_01728_bayessim.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/1906.01728v1)
- [Sim2Real Joint SysID Experiment Design（关节动力学辨识实验设计）](../methods/sim2real-joint-sysid-experiment-design.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)

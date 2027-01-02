---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2027-01-02
arxiv: "1810.05687"
summary: "用相同策略在真实和模拟系统上运行，以可比较的轨迹统计量计算模拟偏差，再用带 KL 约束的分布优化更新仿真参数，交替重训策略。得到的是对任务有用的参数分布，不是唯一的物理辨识解。"
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/sim2real-joint-sysid-experiment-design.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../tasks/locomotion.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
sources:
  - ../../sources/papers/primary_pai_1810_05687.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/papers/pai_awesome_1910_13325_simopt.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
original:
  - ../../sources/papers/primary_pai_1810_05687.md
authors:
  - "Yevgen Chebotar"
  - "Ankur Handa"
  - "Viktor Makoviychuk"
  - "Miles Macklin"
  - "Jan Issac"
  - "Nathan Ratliff"
  - "Dieter Fox"
institutions: [nvidia, usc, uw]
---

# SimOpt · SimOpt：用真实轨迹更新仿真参数分布

> 署名核对（2027-01-02）：[arXiv:1810.05687v4 作者元数据](https://arxiv.org/abs/1810.05687v4)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:1810.05687v4 同版本原文署名区](https://arxiv.org/html/1810.05687v4)，核对论文标题；明确匹配的已注册机构：NVIDIA、University of Southern California、University of Washington。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

用相同策略在真实和模拟系统上运行，以可比较的轨迹统计量计算模拟偏差，再用带 KL 约束的分布优化更新仿真参数，交替重训策略。得到的是对任务有用的参数分布，不是唯一的物理辨识解。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| REPS | Relative Entropy Policy Search，相对熵策略搜索 |
| Sim2Real | Simulation to Reality，仿真到真实迁移 |

## 为什么重要

把域随机化从一次性手调变为随数据迭代的过程，重点是策略在真机上的表现。

## 流程总览

```mermaid
flowchart TD
    A["初始仿真参数分布 p_φ0（Gaussian）"] --> B["构建仿真环境 Simulation(p_φi)"]
    B --> C["并行 PPO 训练策略 π(θ, p_φi)"]
    C --> D["真机 rollout 得到真实观测轨迹 τ_real"]
    C --> E["从 p_φi 采样 ξ，仿真 rollout 得到 τ_ξ"]
    D --> F["观测差异 c(ξ) = D(τ_ξ, τ_real)<br/>加权 l1 与 l2 范数"]
    E --> F
    F --> G["gradient-free 更新分布（基于 REPS）<br/>满足 KL(p_φi+1 ‖ p_φi) ≤ ε"]
    G --> H["新分布 p_φi+1"]
    H --> B
```

图依据：§III–V、Algorithm 1、开抽屉与摆动插柱实验。这是论文方法图，不是源码运行时序图。

## 评测与指标

真机验证包括开抽屉和摆动插柱。轨迹距离的下降是拟合观测的证据，并不单独证明策略成功，仍需对真实回合评分。

## 工程实践

选择真实和仿真都能观测的任务信号，记录每轮使用的真实轨迹和分布变化。加一个不做在线校准的域随机化对照并使用相同评测预算。

## 局限与复现状态

不保证匹配未观察到的动力学；官方项目页不是完整可运行的训练仓。

## 与其他工作对比

不同于发布前用轨迹一次性辨识点估计，SimOpt 按策略实际执行的轨迹重复更新仿真分布。

## 结论

采用这条路线前要有少量可比较的实机轨迹，并记录复位与交互预算。

## 关联页面

- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [Sim2Real Joint SysID Experiment Design（关节动力学辨识实验设计）](../methods/sim2real-joint-sysid-experiment-design.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)
- [Locomotion](../tasks/locomotion.md)
- [Sim2Real 四条路线：44 篇参考文献阅读坐标](../overview/freedof-sim2real-44-papers-technology-map.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/1810.05687v4)
- [原文核对记录](../../sources/papers/primary_pai_1810_05687.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)
- [pai_awesome_1910_13325_simopt.md](../../sources/papers/pai_awesome_1910_13325_simopt.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/1810.05687v4)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [Sim2Real Joint SysID Experiment Design（关节动力学辨识实验设计）](../methods/sim2real-joint-sysid-experiment-design.md)

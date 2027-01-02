---
type: entity
tags:
  - paper
  - sim2real
  - off-dynamics
  - reinforcement-learning
status: complete
updated: 2027-01-02
arxiv: "2006.13916"
related:
  - ../methods/reinforcement-learning.md
  - ../methods/model-based-rl.md
  - ../comparisons/sim2real-four-routes-identifiability.md
  - ../overview/freedof-sim2real-44-papers-technology-map.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/freedof_sim2real_35_eysenbach-off-dynamics-rl.md
  - ../../sources/papers/freedof_sim2real_44_catalog.md
  - ../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md
summary: "训练分类器判断仿真轨迹在真机上的可信度，无需显式目标动力学模型即可面向迁移训练。"
original: ../../sources/papers/freedof_sim2real_35_eysenbach-off-dynamics-rl.md
authors:
  - "Benjamin Eysenbach"
  - "Swapnil Asawa"
  - "Shreyas Chaudhari"
  - "Sergey Levine"
  - "Ruslan Salakhutdinov"
---

# Off-dynamics reinforcement learning: training for transfer with domain classifiers

**Off-dynamics reinforcement learning: training for transfer with domain classifiers**（[arXiv:2006.13916](https://arxiv.org/abs/2006.13916)）收录于 [自由度FreeDof · Sim2Real 四条路线梳理](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md) 参考文献 **[35/44]**，归类 **残差学习**。

> 署名核对（2027-01-02）：[arXiv:2006.13916v2 作者元数据](https://arxiv.org/abs/2006.13916v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

训练分类器判断仿真轨迹在真机上的可信度，无需显式目标动力学模型即可面向迁移训练。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| Sim2Real | Simulation to Real | 仿真到真机 |
| OOD | Out-of-Distribution | 分布外 |

## 为什么重要

- 文内真机微调/离策略迁移代表之一。
- 在 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) 中作为 **残差学习** 节点。
- 开源结论：**待核实**（步骤 2.5，2026-09-20）。

## 流程总览

```mermaid
flowchart TD
    A["源域 Msource（仿真/练习环境）<br/>目标域 Mtarget（仅有限交互）"] --> B["初始化策略 π、回放池 Dsource / Dtarget<br/>与两个分类器 q(target|s,a,s') 和 q(target|s,a)"]
    B --> C["用 π 在源域 rollout<br/>写入 Dsource"]
    B --> D["每 r 次迭代用 π 在目标域 rollout<br/>写入 Dtarget"]
    C --> E["更新两个分类器<br/>区分源域与目标域的转移"]
    D --> E
    E --> F["由 Eq.3 计算奖励修正 Δr<br/>两个分类器 logit 之差"]
    F --> G["修正奖励 r̃ = r + Δr"]
    G --> H["在 Dsource 上做最大熵 RL 更新 π<br/>MaxEnt RL"]
    H --> C
```

图依据：论文 §4–§5 / Algorithm 1 与 Fig. 2（DARC）。

## 核心机制

| 项 | 内容 |
|----|------|
| **出处** | ICLR 2021 |
| **文内章节** | 残差学习 |
| **要点** | domain classifier 作为辅助信号 shaping 策略学习。 |
| **开源** | **待核实** |


## 源码运行时序图

**不适用（待核实）** — 截至 2026-09-20 以项目页/论文 Code availability 为准；入库未核验可运行入口。


## 实验与评测

- **本页为索引级节点**（FreeDof 44 篇梳理 [35/44]）：正文固化文内角色与机制要点，**未转存原文实验表**。
- **回原文须核对的证据**：本页要点是「domain classifier 作为辅助信号 shaping 策略学习」，对应证据是加 / 不加该奖励修正项时目标域回报的对比与消融。
- **读法：** 先对齐平台、任务、指标定义与成功阈值，再读任何数字；勿从公众号摘录外推。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **文内路线** | 归类 **残差学习**；同路线其他节点见 [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md) 与 [四条路线对比](../comparisons/sim2real-four-routes-identifiability.md) |
| **横比口径** | 修正项的收益随 sim/real 动力学差距变化：差距过小时收益被噪声淹没，过大时分类器本身失效。 |
| **开源状态** | **待核实** — 部署 / 复现前以项目页或原文 Code availability 为准 |

## 结论

**当显式动力学模型难建时，判别式迁移信号是可行替代。**

1. 文内角色：残差学习 路线上的参考节点，非重复 arXiv 页面。
2. 机制要点：domain classifier 作为辅助信号 shaping 策略学习。…
3. 部署/复现前请对照原文与项目页，勿直接外推公众号数字。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，了解基于奖励的策略训练。
- [Sim2Real 四条路线（可辨识性）](../comparisons/sim2real-four-routes-identifiability.md)
- [44 篇技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)

## 工程实践

应同时跟踪两分类器在小规模目标数据上的校准，特别是源环境从未出现目标转移时；软 Q 奖励修正不等于改变真机物理。

## 局限与风险

理论要求适当的源转移动力学支持及假设；源过于确定时作者引入扰动，不能以密度修正生成源完全不支持的行为。

### 固定版本证据

DARC 用含下一状态与不含下一状态的域分类器之对数几率差抵消状态–动作边际；这估计条件转移比，不是在真机重新学习整套动力学。

## 参考来源

- [freedof_sim2real_35_eysenbach-off-dynamics-rl.md](../../sources/papers/freedof_sim2real_35_eysenbach-off-dynamics-rl.md)
- [wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md](../../sources/blogs/wechat_freedof_sim2real_four_routes_dr_to_residual_2026-08-23.md)
- [freedof_sim2real_44_catalog.md](../../sources/papers/freedof_sim2real_44_catalog.md)
- [arXiv PDF](https://arxiv.org/pdf/2006.13916)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 预备、§4 变分视角（含 Theorem 4.1）、§5 的 Algorithm 1 与 Fig. 2

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2006.13916)
- [44 篇 Sim2Real 技术地图](../overview/freedof-sim2real-44-papers-technology-map.md)

---
type: entity
tags: ['paper', 'mbrl', 'reinforcement-learning', 'locomotion']
status: complete
updated: 2027-01-02
arxiv: "2609.08853"
venue: "arXiv 2026"
related:
  - ../overview/visual-focus-data-efficiency-10-papers-technology-map.md
  - ../methods/imitation-learning.md
  - ../methods/model-based-rl.md
  - ../methods/mppi.md
  - ../methods/value-based-reinforcement-learning.md
  - ../concepts/latent-imagination.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/cast_mbrl_arxiv_2609_08853.md
  - ../../sources/blogs/wechat_embodied_station_visual_focus_10_papers_2026-09-09.md
summary: "CAST（arXiv:2609.08853）：交替 state-value 目标把规划器行为与策略想象轨迹接起来；DMControl+HumanoidBench 1M 步均值 764±63；Go2 真机倒立迁移。"
original: ../../sources/papers/cast_mbrl_arxiv_2609_08853.md
authors:
  - "Pietro Noah Crestaz"
  - "Mohamed Yassine Kabouri"
  - "Nicolas Mansard"
  - "Andrea Del Prete"
---

# CAST

**CAST**（*Alternating State-Value Targets and Expanded Policy Gradients for Model-Based Reinforcement Learning*，[arXiv:2609.08853](https://arxiv.org/abs/2609.08853)，[项目/代码](https://pietronoah.github.io/cast/)）— 详见 [具身智能小站 10 篇盘点（2026-09-09）](../../sources/blogs/wechat_embodied_station_visual_focus_10_papers_2026-09-09.md)。

> 署名核对（2027-01-02）：[arXiv:2609.08853v2 作者元数据](https://arxiv.org/abs/2609.08853v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

在线规划器通常比当前策略强，但价值函数若只学策略本身就浪费了规划器经验——CAST 用交替 Bellman 目标把两者绑成唯一不动点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAST | Critic with Alternating State-value Target | 本文 MBRL 价值学习 |
| MBRL | Model-Based Reinforcement Learning | 模型式强化学习 |
| MPPI | Model Predictive Path Integral | TD-MPC2 族规划器 |
| SR | Success Rate | 任务回报/成功率 |

## 为什么重要

- 14 任务 1M 步：均值回报 764±63，高于 BMPC 644±43、BOOM 721±41
- Q→V critic + 扩展 k 步策略梯度

## 流程总览

```mermaid
flowchart TD
    ENV["环境 env<br/>观测 s_t"] --> ENC["Encoder h_ξ<br/>z_t = h_ξ(s_t)"]
    ENC --> PLAN["MPPI 规划器<br/>策略 π_θ 提供部分初始候选序列"]
    WM["世界模型<br/>Dynamics d_ξ / Reward R_ξ"] --> PLAN
    VT["目标状态价值 V̄_ψ<br/>H 步末端终值"] --> PLAN
    PLAN --> ACT["执行首个动作 a_t<br/>行为策略 β = 规划器增强的 π_θ"]
    ACT --> ENV
    ACT --> BUF["Replay buffer D<br/>(s_t, a_t, r_t, s_t+1)"]
    BUF --> TGT["交替 state-value 目标<br/>y = r_t + γR_ξ(z_t+1, ã) + γV̄_ψ(d_ξ(z_t+1, ã))<br/>真实 β 转移 + 想象 π_θ 转移"]
    TGT --> LV["更新 encoder / dynamics / reward / V_ψ 集成<br/>π_θ 不在此优化器内"]
    LV --> POLY["Polyak 平均更新 V̄_ψ"]
    POLY --> VT
    LV --> PG["扩展策略梯度<br/>J = R_ξ + γV̄_ψ(d_ξ(z, π_θ(z)))<br/>经世界模型反传，主配置 Hπ=1"]
    PG --> POL["更新策略 π_θ"]
    POL --> PLAN
```

图依据：论文 §III-A–E / Fig.2 / Algorithm 1

## 核心信息

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.08853](https://arxiv.org/abs/2609.08853) |
| **开源** | **未开源** |
| **项目/代码** | [https://pietronoah.github.io/cast/](https://pietronoah.github.io/cast/) |

## 核心原理

- 14 任务 1M 步：均值回报 764±63，高于 BMPC 644±43、BOOM 721±41
- Q→V critic + 扩展 k 步策略梯度
- 仿真训练策略零样本迁移 Unitree Go2 动态倒立

## 源码运行时序图

**不适用（官方可运行代码尚未发布或待核实）。** 截至 2026-09-09 以项目页/公众号链为准。

## 实验与评测

- 指标与设置以原文 PDF / 项目页为准；上文 Highlights 来自公众号归纳 + 项目页摘要。
- 横向对照见 [视觉聚焦与数据效率 10 篇技术地图](../overview/visual-focus-data-efficiency-10-papers-technology-map.md)。

## 与其他工作对比

> 下表只做**定位对照**，不做跨设定横比：本页 Highlights 来自公众号归纳 + 项目页摘要（见参考来源），未逐条核对原文实验表，与下列各页不共享同一评测协议。

| 对照 | 差异读法 |
|------|----------|
| **BMPC / BOOM**（同文基线） | 唯一可比的一组：同为 TD-MPC2 族「规划器 + 学习价值」栈，同一 14 任务 1M 步预算下，报 CAST 764±63 vs BOOM 721±41 vs BMPC 644±43。差别在**价值函数向谁对齐**——只学策略自身，还是把在线规划器的更优行为也吸收进 Bellman 目标 |
| [Model-Based RL](../methods/model-based-rl.md) | 该页给 MBRL 的整体谱系；CAST 不改世界模型或规划器，只改 critic 的**目标构造**，属于「模型不动、价值学法动」一支 |
| [MPPI](../methods/mppi.md) | CAST 里被吸收经验的那个规划器就是 MPPI 族。读法提醒：CAST 的收益前提是**规划器确实比当前策略强**；规划器本身弱（模型不准、horizon 太短）时这条通路没有增益可搬 |
| [基于价值的强化学习](../methods/value-based-reinforcement-learning.md) | Q→V critic 的动机在这里：状态价值不绑定具体动作源，才能同时接策略轨迹与规划器轨迹并保持唯一不动点 |
| [潜在想象](../concepts/latent-imagination.md) | Dreamer 系「在潜空间里想象后学价值」的对照：想象轨迹由策略生成，CAST 的扩展 k 步策略梯度则显式把规划器行为放进同一目标 |
| [Sim2Real](../concepts/sim2real.md) | Go2 动态倒立的零样本迁移读法：这是**单机型单技能**的迁移证据，不是跨本体泛化结论 |

## 结论

**CAST 的可迁移主张已写入 Highlights；部署前以原文实验设定与开源边界为准。**

1. **真影响：** 见核心原理 bullets。
2. **次要代价：** 预印本/待开源项需独立复现验证。
3. **部署读法：** 未开源 — 先读 README 或项目页再接真机/智能体栈。

## 关联页面

- [视觉聚焦与数据效率 10 篇技术地图](../overview/visual-focus-data-efficiency-10-papers-technology-map.md)
- [模仿学习](../methods/imitation-learning.md)
- [Model-Based RL](../methods/model-based-rl.md) / [MPPI](../methods/mppi.md) — 所在方法族与被吸收经验的规划器
- [基于价值的强化学习](../methods/value-based-reinforcement-learning.md) — Q→V critic 的动机
- [潜在想象](../concepts/latent-imagination.md) — Dreamer 系对照
- [Sim2Real](../concepts/sim2real.md) — Go2 零样本迁移的读法边界

## 工程实践

对模型误差敏感的目标将真实规划行为一步与想象中的策略一步区分；记录部署是否仍用规划器，不把 actor-only 延迟归给在线搜索。

## 局限与风险

效果依赖规划行为的质量与学习动力学误差；Go2 演示不代表多任务硬件泛化。

### 固定版本证据

表 I 的 14 项平均回报 CAST 在 100 万步为 764±63（种子间 95% 区间），不同任务未全胜；Go2 倒立是真机演示，不是这 14 项的共同硬件基准。

## 参考来源

- [cast_mbrl_arxiv_2609_08853.md](../../sources/papers/cast_mbrl_arxiv_2609_08853.md)
- [具身智能小站 10 篇盘点（2026-09-09）](../../sources/blogs/wechat_embodied_station_visual_focus_10_papers_2026-09-09.md)
- [arXiv:2609.08853](https://arxiv.org/abs/2609.08853)
- [arXiv PDF](https://arxiv.org/pdf/2609.08853)：已通读方法部分（实验与附录以略读为准）：§I Introduction、§III Method（A–E）、Algorithm 1；§IV 实验设置略读

## 推荐继续阅读

- [原文 PDF](https://arxiv.org/pdf/2609.08853)
- [项目/代码](https://pietronoah.github.io/cast/)

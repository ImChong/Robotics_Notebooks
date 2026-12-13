---
type: entity
project_id: asrc-sim-real-cotraining
arxiv: "2612.16584"
status: complete
updated: 2026-12-13
tags: [paper, sim2real, reinforcement-learning]
original:
  - ../../sources/papers/asrc_sim_real_cotraining_arxiv_2612_16584.md
sources:
  - ../../sources/papers/asrc_sim_real_cotraining_arxiv_2612_16584.md
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/reinforcement-learning.md
summary: "将真机和仿真的数据采集与策略训练错开，用更多的新鲜轨迹推进在线更新。"
---

# ASRC：有限真机条件下的异步仿真—实机同策略训练 | Asynchronous Sim-Real Co-training for On-Policy Robot Learning with Limited Real Hardware

Liangzhi Shi、Yinghan Wang、Yitao Wang 等（清华大学、华为）。arXiv v1，2026 年 12 月 10 日提交、12 月 11 日列入 cs.RO。

## 一句话定义

将真机和仿真的数据采集与策略训练错开，用更多的新鲜轨迹推进在线更新。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| PPO | Proximal Policy Optimization | 利用分域数据做近策略梯度更新 |

## 为什么重要

真机需要复位且采集速度慢，同步等待拖慢 PPO；盲目复用过时轨迹又让数据偏离当前策略。

## 核心机制

异步采集进入分域缓存，随可用性在预设上下界内调整真机占比、优先保留新样本；PPO 把行为策略与最新策略区分，用于直接训练或冻结 π₀.₅ 上的残差适配。

```mermaid
flowchart LR
    A["并行真机与仿真采集"] --> B
    B["按可用性选取近期轨迹"] --> C
    C["修正策略滞后并更新 PPO"] --> D
    D["部署更新后继续采集"]
```

## 实验与评测

三项真机操作对照纯真机、静态混合与离策略方法。附录表 VIII–IX 的 Wilson 区间针对固定策略的试验波动，不是跨训练种子置信区间；插销主图另外做三种子。

## 与对照方法比较

固定仿真、真机比例后再比较异步与同步，可将采集吞吐收益与配比收益分开；不同学习器的吞吐和成功率也不能混为一谈。

## 工程实践与局限

仍需真机在线反馈与复位；不能理解成纯仿真零样本迁移或全程无人工。未核实公开代码。

## 结论

只有单台真机时，先用同样真机数据占比对照同步和异步，再判断收益来自等待缩短还是利用了更多真机转移。

## 关联页面

- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)

## 参考来源

- [原文核对归档](../../sources/papers/asrc_sim_real_cotraining_arxiv_2612_16584.md) · [arXiv v1](https://arxiv.org/abs/2612.16584v1) · [PDF](https://arxiv.org/pdf/2612.16584v1) · [HTML](https://arxiv.org/html/2612.16584v1)

## 推荐继续阅读

先对照§III 方法、图 4、附录表 VII–IX，再检验本地输入、控制接口及测量口径是否与原文一致。

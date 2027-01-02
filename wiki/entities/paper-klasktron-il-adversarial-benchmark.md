---
type: entity
project_id: klasktron-il-adversarial-benchmark
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2027-01-02
arxiv: "2611.03091"
code: https://github.com/IDSCETHZurich/klasktron-il
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
  - ../overview/hub-embodied-eval-benchmark.md
sources:
  - ../../sources/papers/klasktron_il_adversarial_benchmark_arxiv_2611_03091.md
  - ../../sources/repos/klasktron_il_adversarial_benchmark.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
summary: "KlaskTron-IL（arXiv:2611.03091）：以真人、增强与合成数据分层研究对抗模仿学习，分析行为克隆和判别奖励的局限；复现论文和部署真机采用不同动作限幅，结果不能直接混合。"
original:
  - ../../sources/papers/klasktron_il_adversarial_benchmark_arxiv_2611_03091.md
  - ../../sources/repos/klasktron_il_adversarial_benchmark.md
authors:
  - "Nicklas Sohm"
  - "Aswin Ramachandran"
  - "Raffaello D'Andrea"
institutions: [eth]
---

# KlaskTron-IL（arXiv:2611.03091）

**KlaskTron-IL**（*KlaskTron-IL: A Contact-Rich Adversarial Imitation Learning Benchmark with a Validated Sim-to-Real Bridge*，[arXiv:2611.03091](https://arxiv.org/abs/2611.03091)，[代码](https://github.com/IDSCETHZurich/klasktron-il)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「评测、数据与基准」组。

> 署名核对（2027-01-02）：[arXiv:2611.03091v1 作者元数据](https://arxiv.org/abs/2611.03091v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2611.03091v1 同版本原文署名区](https://arxiv.org/html/2611.03091v1)，核对论文标题；明确匹配的已注册机构：ETH Zürich。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

**以真人、增强与合成数据分层研究对抗模仿学习，分析行为克隆和判别奖励的局限；复现论文和部署真机采用不同动作限幅，结果不能直接混合。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| KlaskTron-IL | KlaskTron-IL: A Contact-Rich Adversarial Imitation Learning Benchmark with a Validated Sim-to-Real Bridge | 本文方法 / 基准的简称 |

## 为什么重要

- 在接触对抗中检查模仿学习失效。
- 公开仿真、训练及评测代码和分层数据。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.03091](https://arxiv.org/abs/2611.03091) |
| **开源** | **已开源** |
| **要点** | 以真人、增强与合成数据分层研究对抗模仿学习，分析行为克隆和判别奖励的局限；复现论文和部署真机采用不同动作限幅，结果不能直接混合。 |
| **文内指标** | 见下文的原文评测。 |

## 流程总览

```mermaid
flowchart LR
    Board["真机人类示范"] --> Human["示范与对称增强"]
    Twin["数字孪生与 PPO 专家"] --> Synthetic["合成轨迹"]
    Human --> Dataset["统一观测与联合速度记录"]
    Synthetic --> Dataset
    Dataset --> Training["BC、GAIL 与 BC 初始化的 RL"]
    Twin --> Training
    Training --> Evaluation["仿真闭环对局"]
    Training --> Hardware["限幅后的 BC-5M 真机验证"]
```

## 源码运行时序图

以下对齐仓库 README 的 BC 入口与对应源码。

```mermaid
sequenceDiagram
    participant C as configs/training/bc_baseline.json
    participant T as train_BC_only.py
    participant D as demo_dataset
    participant P as BC 策略
    participant E as evaluate_bc_results.py
    C-->>T: 训练配置与数据格式
    T->>D: 加载演示轨迹和分组
    D-->>T: 轨迹与统计
    T->>P: 训练并保存策略
    E->>P: 使用已保存策略评估 BC
```

## 实验与评测

- 合成轨迹从 8 万扩到 500 万步时，BC 在专家状态上的拟合提高，但闭环得分差距仍约为每局 0.015 球。
- 稀疏奖励下 BC 初始化延长回合。稠密奖励条件下，论文报告的置信区间覆盖零。
- BC-5M 在 ±0.2 m/s 限幅下完成一次零样本上机对照。

## 工程实践

先固定数据档和评测对手，再同时报告离线拟合、闭环得分和动作越界比例。人类数据的动作标签从位置差分恢复，论文建议遮蔽速度观测，以免标签泄漏。复用真机路径时按轴检查 ±0.2 m/s 的执行器辨识范围。

## 局限与风险

真机验证覆盖 PPO 专家和限幅后的一个 BC-5M 策略。GAIL 和 BC+RL 设置用到 ±1.0 m/s，缺少同等真机验证。官方 README 说明 Fig. 3 的原始运行工件、部分历史检查点和 BC-5M 的真机运行栈未随该仓发布。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**在接触对抗中检查模仿学习失效：以真人、增强与合成数据分层研究对抗模仿学习，分析行为克隆和判别奖励的局限；复现论文和部署真机采用不同动作限幅，结果不能直接混合。**

1. 公开仿真、训练及评测代码和分层数据。
2. 核心机制：以真人、增强与合成数据分层研究对抗模仿学习，分析行为克隆和判别奖励的局限；复现论文和部署真机采用不同动作限幅，结果不能直接混合。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)
- [具身评测基准选型闭环（知识链）](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [KlaskTron-IL 官方仓库](../../sources/repos/klasktron_il_adversarial_benchmark.md)

- [klasktron_il_adversarial_benchmark_arxiv_2611_03091.md](../../sources/papers/klasktron_il_adversarial_benchmark_arxiv_2611_03091.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.03091](https://arxiv.org/abs/2611.03091)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.03091)
- [https://github.com/IDSCETHZurich/klasktron-il](https://github.com/IDSCETHZurich/klasktron-il)

---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, openai]
status: complete
updated: 2027-01-02
arxiv: "1810.12894"
venue: "2019 · ICLR"
code: https://github.com/openai/random-network-distillation
summary: "内在奖励探索经典；身体预训练常需自发现新状态。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-03-intrinsic-reward-pretraining.md
  - ../methods/reinforcement-learning.md
sources:
  - ../../sources/papers/bfm_awesome_rnd_iclr_2019.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/papers/bfm_awesome_rnd_iclr_2019.md
authors:
  - "Yuri Burda"
  - "Harrison Edwards"
  - "Amos Storkey"
  - "Oleg Klimov"
---

# Exploration by Random Network Distillation

**Exploration by Random Network Distillation** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 29/41** 篇，归类为 **03 Intrinsic reward 预训练**（2019 · ICLR）。

> **方法背景：** [reinforcement-learning](../methods/reinforcement-learning.md) — 通用方法页（非本文专属深读）；本文机制与实验以原文为准，本页保留 survey 坐标与交叉引用。

> 署名核对（2027-01-02）：[arXiv:1810.12894v1 作者元数据](https://arxiv.org/abs/1810.12894v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

内在奖励探索经典；身体预训练常需自发现新状态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 内在奖励探索经典；身体预训练常需自发现新状态。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **03 Intrinsic reward 预训练**（#29/41）。

## 流程总览

```mermaid
flowchart TD
    ENV["环境观测 s_{t+1}"] --> NORM["观测归一化<br/>减滑动均值/除滑动标准差, 裁剪到 [-5,5]"]
    NORM --> TGT["固定随机初始化目标网络 f<br/>(不训练)"]
    NORM --> PRD["预测器网络 f̂ (梯度下降训练)"]
    TGT --> ERR["MSE: ||f̂(x) - f(x)||²"]
    PRD --> ERR
    ERR -->|"最小化"| PRD
    ERR --> INT["内在奖励 i_t<br/>(除以内在回报滑动标准差归一化)"]
    EXT["外部奖励 e_t (episodic)"] --> VE["外部价值头 V_E"]
    INT --> VI["内在价值头 V_I (non-episodic)"]
    VE --> V["V = V_E + V_I"]
    VI --> V
    V --> PPO["PPO 策略更新 (双价值头)"]
    PPO -->|"采样动作"| ENV
```

图依据：论文 §2.2 Random Network Distillation / §2.3 Combining intrinsic and extrinsic returns / §2.4 Reward and observation normalization / Fig.1-3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 29/41 |
| 分组 | 03 Intrinsic reward 预训练 |
| 出处 | 2019 · ICLR |
| 论文 | <https://arxiv.org/abs/1810.12894> |
- **代码/项目：** <https://github.com/openai/random-network-distillation>

## 核心机制（归纳）

### 1）策展导读要点

无明确外部任务时，用 **intrinsic reward**（探索、多样性、后继态等）预训练身体策略。

### 2）策展导读要点

为后续 goal-conditioned 或 imitation 提供 **可迁移的探索先验**，降低冷启动样本需求。

## 结论

**RND 在这份 BFM 书单里的角色是「无任务阶段的燃料」：它解决的是没有外部奖励时身体如何自发现新状态，而不是如何完成任务。**

- 机制定位清晰：用 **intrinsic reward**（探索、多样性、后继态等）预训练身体策略，为后续 goal-conditioned 或 imitation 提供**可迁移的探索先验**，降低冷启动样本需求。
- 边界同样清晰：内在预训练**不替代任务奖励**，下游仍需任务或示范对齐才能收敛到有用行为。
- 本页只保留 survey 坐标与交叉引用，方法背景挂在通用的 [reinforcement-learning](../methods/reinforcement-learning.md) 方法页，机制与实验以 ICLR 2019 原文为准。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. Intrinsic 预训练不替代任务奖励；它提供 **探索覆盖**，下游仍需任务或示范对齐。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as run_atari.py
    participant V as vec_env.py (Atari 环境并行)
    participant P as ppo_agent.py + cnn_policy_param_matched.py
    U->>V: 启动 MontezumaRevenge 等多环境采样进程
    V->>P: 传递灰度图像序列至固定随机目标网络与可训预测网络
    P->>P: 计算预测误差作为非 episodic 内在探索奖励并与外在奖励双头分离拟合
    P-->>U: 执行 PPO 更新提升稀疏奖励房间探索覆盖率
```
上述时序依据 `openai/random-network-distillation` 官方仓库 `run_atari.py`、`ppo_agent.py`、`policies/cnn_policy_param_matched.py` 与 `vec_env.py`。

## 与其他工作的对比

| 对比维度 | RND（本文，ICLR 2019） | [RE3 #28](./paper-bfm-28-re3.md) | [DIAYN #30](./paper-bfm-30-diayn.md) | [APS #26](./paper-bfm-26-aps.md) |
|---|---|---|---|---|
| **内在奖励构造** | 随机固定目标网与可训练预测网的输出误差 | 随机编码空间的 kNN 状态熵 | 技能条件判别器互信息最大化（技能发现） | 后继特征互信息 + 粒子熵 |
| **探索覆盖侧重** | 识别未见过的高维状态（新颖性奖励） | 最大化访问状态的分布熵覆盖 | 发现一组可区分的离散/连续技能 | 预训练可复用后继表征基底 |
| **定位边界** | 经典稀疏奖励探索基线（Atari）；本身不产出可直接检索的 BFM 技能接口 | 聚焦无任务状态熵探索样本效率 | 直接发现技能但未必绑定线性奖励推断 | 连接无监督探索与下游奖励适配 |

## 关联页面

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 原始 source：[bfm_awesome_rnd_iclr_2019.md](../../sources/papers/bfm_awesome_rnd_iclr_2019.md)

## 参考来源

- [bfm_awesome_rnd_iclr_2019.md](../../sources/papers/bfm_awesome_rnd_iclr_2019.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://arxiv.org/abs/1810.12894>
- [arXiv PDF](https://arxiv.org/pdf/1810.12894)：已通读方法部分（实验与附录以略读为准）：§1 引言（略）、§2 Method（2.1–2.4）、§3 实验设定（3.1–3.2）；其余实验与附录略读

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述

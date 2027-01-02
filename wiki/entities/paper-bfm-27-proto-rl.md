---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, meta]
status: complete
updated: 2027-01-02
arxiv: "2102.11271"
venue: "2021 · ICML"
code: https://github.com/denisyarats/proto
summary: "自监督原型表示与最大熵（kNN）探索联合预训练视觉表征，下游在冻结编码器之上做任务 RL（依据 arXiv:2102.11271v2 摘要与 §4）。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-03-intrinsic-reward-pretraining.md
sources:
  - ../../sources/papers/bfm_awesome_proto_rl_icml_2021.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
original: ../../sources/papers/bfm_awesome_proto_rl_icml_2021.md
authors:
  - "Denis Yarats"
  - "Rob Fergus"
  - "Alessandro Lazaric"
  - "Lerrel Pinto"
---

# Reinforcement Learning with Prototypical Representations

**Reinforcement Learning with Prototypical Representations** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 27/41** 篇，归类为 **03 Intrinsic reward 预训练**（2021 · ICML）。

> 署名核对（2027-01-02）：[arXiv:2102.11271v2 作者元数据](https://arxiv.org/abs/2102.11271v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

自监督原型表示与最大熵（kNN）探索联合预训练视觉表征，下游在冻结编码器之上做任务 RL（依据 arXiv:2102.11271v2 摘要与 §4）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 自监督原型表示与最大熵（kNN）探索联合预训练视觉表征，下游在冻结编码器之上做任务 RL（依据 arXiv:2102.11271v2 摘要与 §4）。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **03 Intrinsic reward 预训练**（#27/41）。

## 流程总览

```mermaid
flowchart TD
    subgraph P["任务无关预训练阶段（500k 环境交互）"]
        OBS["增强后的图像帧 x_t, x_t+1<br/>（随机平移增强，3 帧堆叠）"] --> ON["在线网络：卷积编码器 f_θ → y_t<br/>投影器 g_θ → z_t；预测器 v_θ → u_t"]
        ON --> PRO["与 M=512 个原型 c_i 做 softmax → p_t"]
        OBS --> TG["目标网络 f_ξ, g_ξ（在线网络的 EMA）<br/>编码 x_t+1 → z_t+1"]
        TG --> SK["Sinkhorn-Knopp 聚类 → 软分配目标 q_t+1"]
        PRO --> LOSS["交叉熵损失 L_SSL(p_t, q_t+1)<br/>只更新在线网络与原型"]
        SK --> LOSS
        TG --> Q["原型聚类重平衡：候选 z 按原型分簇后均匀采样，存入队列 Q"]
        Q --> RI["熵内在奖励 r̂_t = ‖z_t+1 − 第 k 近邻（Q 中）‖"]
        RI --> SAC["探索智能体 SAC：在 (y_t, a_t, r̂_t, y_t+1) 上训练<br/>RL 损失梯度不回传编码器"]
        SAC -- "新交互数据" --> OBS
    end
    subgraph D["下游任务阶段（500k 交互）"]
        FZ["冻结编码器 f_θ 与原型"] --> RL["基于状态的标准 RL（SAC）<br/>奖励 r_t + α·r̂_t"]
    end
    LOSS --> FZ
    RI -. "下游探索奖励" .-> RL
```

图依据：论文 §4.1 原型表示学习、§4.2 最大熵探索、§4.3 任务无关预训练、§4.4 下游任务应用与 Fig.2 / Fig.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 27/41 |
| 分组 | 03 Intrinsic reward 预训练 |
| 出处 | 2021 · ICML |
| 论文 | <https://arxiv.org/abs/2102.11271> |
- **代码/项目：** <https://github.com/denisyarats/proto>

## 核心机制（归纳）

### 1）策展导读要点

无明确外部任务时，用 **intrinsic reward**（探索、多样性、后继态等）预训练身体策略。

### 2）策展导读要点

论文本身（依据 §4.3–4.4）：任务无关预训练得到的编码器与原型被冻结，下游用标准 state-based RL（以编码表示为状态）学习具体任务，并可附加基于 kNN 熵估计的探索奖励以加速下游探索；论文并未涉及 goal-conditioned 或模仿阶段，也没有「上层组合与选择技能」。

## 结论

**Proto-RL 属于 BFM 栈的「冷启动」层：它不负责完成任务，而是用原型表示把无外部奖励阶段探索到的状态分布概括为表征基底，下游冻结编码器与原型后做任务 RL（论文 §4.4，非 goal-conditioned/模仿，亦非技能组合）。**

- 起作用的是 **最大熵内在奖励**（原型簇内 kNN 粒子熵估计）驱动的无任务预训练，产出可跨任务复用的视觉表征，并加速下游探索。
- 边界很硬：intrinsic 预训练不替代任务奖励，它提供的是 **探索覆盖**，下游仍需任务奖励（论文 §4.4 中为 r_t + α·r̂_t）。
- 本页为清单坐标（awesome-bfm #27/41，**03 Intrinsic reward 预训练**，2021 · ICML，代码 <https://github.com/denisyarats/proto>）；量化 benchmark、消融与实机指标以原文 PDF 为准。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. Intrinsic 预训练不替代任务奖励；它提供 **探索覆盖**，下游仍需任务奖励。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as train.py (Workspace)
    participant D as envs/dmc & ReplayBuffer
    participant P as proto.py (Encoder + Prototypes)
    U->>D: 初始化 DeepMind Control 环境并收集无监督探索轨迹
    D->>P: 送入像素观测经 Encoder.encode 映射至嵌入并在线更新原型中心
    P-->>U: 基于 k-NN 原型分布计算熵内在奖励驱动 RL 预训练与下游微调
```
上述时序依据 `denisyarats/proto` 官方仓库 `train.py` 与 `proto.py`（`Encoder.encode`、原型聚类内在奖励模块）。

## 与其他工作的对比

| 对比维度 | Proto-RL（本文，ICML 2021） | [APS #26](./paper-bfm-26-aps.md) | [RE3 #28](./paper-bfm-28-re3.md) | [RND #29](./paper-bfm-29-rnd.md) |
|---|---|---|---|---|
| **表征学习方式** | 在线学习像素编码器与原型中心（self-supervised prototypes），下游冻结复用 | 学习后继特征（CriticSF）与可预测技能互信息嵌入 | 使用**固定随机编码器**映射观测，不更新表征网络 | 随机目标网络 + 可训练预测网络 |
| **内在探索信号** | 原型簇内 kNN 粒子熵估计 | 状态互信息 + 粒子熵 | 随机特征空间上的 kNN 状态熵 | 预测网络与固定目标网络的输出误差 |
| **验证环境与定位** | DeepMind Control 像素观测单任务与多任务泛化（§5） | `url_benchmark` 无监督 RL 预训练基准 | DMControl / MiniGrid / Atari 高维状态探索 | Atari 等稀疏奖励探索基准 |

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 编码器/原型预训练后冻结，下游再学习任务策略，不能把两个阶段的数据预算混算。
- [Policy Optimization](../methods/policy-optimization.md) — kNN 状态熵改变探索奖励；表示学习不替代下游策略优化，需单独核对其更新目标。

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 原始 source：[bfm_awesome_proto_rl_icml_2021.md](../../sources/papers/bfm_awesome_proto_rl_icml_2021.md)

## 参考来源

- [bfm_awesome_proto_rl_icml_2021.md](../../sources/papers/bfm_awesome_proto_rl_icml_2021.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://arxiv.org/abs/2102.11271>
- 核对（2026-11-02）：对照 arXiv:2102.11271v2 摘要与 §4.3–4.4，原「上层组合与选择技能」「供 goal-conditioned/模仿阶段复用」与论文不符，已改为「冻结编码器+原型、下游任务 RL」；发表于 ICML 2021（PMLR 38th）与页面 venue 一致。
- [arXiv PDF](https://arxiv.org/pdf/2102.11271)：已通读方法部分（实验与附录以略读为准）：§4 Proto-RL Algorithm（§4.1 至 §4.4）、§5.1 实验设定

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述

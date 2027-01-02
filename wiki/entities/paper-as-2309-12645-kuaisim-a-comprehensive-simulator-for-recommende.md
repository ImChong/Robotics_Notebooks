---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "2309.12645"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Recommender System Benchmarks。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_2309_12645_kuaisim-a-comprehensive-simulator-for-re.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_2309_12645_kuaisim-a-comprehensive-simulator-for-re.md
authors:
  - "Kesen Zhao"
  - "Shuchang Liu"
  - "Qingpeng Cai"
  - "Xiangyu Zhao"
  - "Ziru Liu"
  - "Dong Zheng"
  - "Peng Jiang"
  - "Kun Gai"
---

# KuaiSim

**KuaiSim: A Comprehensive Simulator for Recommender Systems** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 071/139** 篇，分组 **Recommender System Benchmarks**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2309.12645v2 作者元数据](https://arxiv.org/abs/2309.12645v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Recommender System Benchmarks。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Recommender System Benchmarks。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["输入: 用户请求 O_t = 用户画像 U + 历史 H<br/>推荐列表 A_t"] --> UIRM
    subgraph UIRM["用户即时响应模块 UIRM"]
        E1["Transformer 编码历史 h_t"] --> E2["用户状态 s_t = h_t ⊕ U"]
        E2 --> E3["DNN 得到行为注意力 w_t"]
        E3 --> E4["行为似然 p(y | s_t)<br/>减去 item 相关性惩罚"]
        E4 --> E5["采样即时反馈 Y_I<br/>点击/点赞/评论 等"]
    end
    E5 --> LEAVE
    subgraph LEAVE["用户离开模块"]
        L1["即时奖励 r_t"] --> L2["user temper 递减"]
        L2 --> L3["temper ≤ 阈值 T 则 Y_L = 1"]
    end
    L3 --> RET
    subgraph RET["用户留存模块 (跨 session)"]
        R1["个人偏置 b_u + 响应偏置 b_r + 全局偏置 b"] --> R2["次日回访概率 p_ret"]
        R2 --> R3["回访时间 Y_R ~ Geometric(p_ret)"]
    end
    RET --> POST["后处理: 更新历史 H<br/>离开则结束 session; 达最大 session 数则从数据重采样新用户"]
    POST -->|"反馈 Y_I, Y_L, Y_R 返回推荐策略"| IN
    LOG["KuaiRand / ML-1m 日志<br/>预训练 UIRM, 提供初始用户"] -.-> UIRM
    LOG -.-> POST
```

图依据：论文 §3.1 / Fig.1（交互流）、§3.2 与 Algorithm 1（Step 流程）、§3.3（日志用途）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 071/139 |
| 分组 | Recommender System Benchmarks |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2309.12645> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Recommender System Benchmarks。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2309.12645) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Recommender System Benchmarks** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「KuaiSim」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Recommender System Benchmarks**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant D as preprocess/KuaiRandDataset.ipynb
    participant U as train_multi_behavior_user_response.sh
    participant S as generate_session_data.sh
    participant B as code/ (RL 推荐基准策略)
    D->>U: 清洗 KuaiRand 交互日志训练多行为用户即时响应模型与状态编码器
    U->>S: 基于用户留存与跨域反馈生成跨会话闭环交互轨迹数据
    S->>B: 提供多粒度 listwise 奖励在统一 RL 推荐评测器中训练并对比策略指标
```
上述时序依据 `Applied-Machine-Learning-Lab/KuaiSim` 仓库 `preprocess/KuaiRandDataset.ipynb`、`.sh` 脚本与 `code/` 模块。

## 关联页面

- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：对照强化学习策略在交互式仿真环境中建模长期用户反馈与回报的训练框架。

## 参考来源

- [`sources/papers/lc_awesome_sim2real_2309_12645_kuaisim-a-comprehensive-simulator-for-re.md`](../../sources/papers/lc_awesome_sim2real_2309_12645_kuaisim-a-comprehensive-simulator-for-re.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/2309.12645>
- [arXiv PDF](https://arxiv.org/pdf/2309.12645)：已通读方法部分（实验与附录以略读为准）：§1-§3（引言、相关工作、Methodology：3.1 多层级 RL 推荐、3.2 仿真器模块、3.3 数据分析）；§4 实验与附录略读

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/2309.12645)

---
type: entity
project_id: sevi
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2026-12-12
arxiv: "2610.31829"
project: https://sevi-safe.github.io/
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-10-29-58-papers-technology-map.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
original: ../../sources/papers/last500-20261212-591.md
sources:
  - ../../sources/papers/last500-20261212-591.md
  - ../../sources/papers/sevi_arxiv_2610_31829.md
  - ../../sources/sites/sevi.md
  - ../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md
summary: "SEVI（arXiv:2610.31829）：SEVI用证据式安全评论器同时估计约束风险与认知不确定性，再决定是否覆盖动作；验证覆盖仿真和真机USB插入，其安全表现仍受训练分布约束。"
---

# SEVI（arXiv:2610.31829）

**SEVI**（*SEVI: Safe Evidential Real-World Reinforcement Learning*，[arXiv:2610.31829](https://arxiv.org/abs/2610.31829)，[项目页](https://sevi-safe.github.io/)）来自 [具身智能小站 2026-10-29 盘点](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)，属「评测、安全与不确定性」组。

## 一句话定义

**SEVI用证据式安全评论器同时估计约束风险与认知不确定性，再决定是否覆盖动作；验证覆盖仿真和真机USB插入，其安全表现仍受训练分布约束。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SEVI | SEVI: Safe Evidential Real-World Reinforcement Learning | 本文方法 / 基准的简称 |

## 为什么重要

- 风险高或证据不足时，先交给恢复策略。
- 开源结论：**待发布**（步骤 2.5，2026-10-29）。项目页 HTTP 200，Code 标注 coming soon（脚本扫描）。
- 同期同组工作见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)。

## 流程总览

```mermaid
flowchart TD
    subgraph OFF["离线训练"]
        O1["失败与恢复示范数据"] --> ESC["训练 Evidential Safety Critic（ESC）：NIG 证据式回归，风险 TD 目标"]
        O2["人类遥操作恢复示范 D_rec"] --> REC["用 TD3+BC 训练恢复策略 π_rec（奖励 = -预测风险）"]
        ESC -->|"重标注恢复数据奖励"| REC
    end
    subgraph RUN["运行时（在线真机 RL）"]
        R1["任务策略 π_task 在状态 s_t 提出动作"] --> R2["ESC 评估：预测风险 Q_risk 与认知不确定性 σ²_epi"]
        R2 --> R3{"风险 ≥ τ_risk 或不确定性 ≥ τ_epi？"}
        R3 -->|"否"| R4["执行任务动作"]
        R3 -->|"是"| R5["改用 π_rec 的恢复动作执行"]
    end
    ESC --> R2
    REC --> R5
    R4 --> BUF["执行的转移存入在线 replay buffer"]
    R5 --> BUF
    BUF --> RLPD["RLPD（SERL 框架）更新任务策略，同时使用 demo buffer 先验示范"]
    RLPD --> R1
```

图依据：论文 §IV-A–§IV-C / Fig.2、Eq.18–20。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.31829](https://arxiv.org/abs/2610.31829) |
| **开源** | **待发布** |
| **要点** | SEVI用证据式安全评论器同时估计约束风险与认知不确定性，再决定是否覆盖动作；验证覆盖仿真和真机USB插入，其安全表现仍受训练分布约束。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

**不适用（待发布）** — 项目页 HTTP 200，Code 标注 coming soon（脚本扫描）。 不编造运行脚本；代码公开后再补。

## 实验与评测

- 公众号未给具体数字，本页不引用。
- **读法：** 入库线索来自策展；本轮已按固定版本原文复核关键实验与边界。本页只摘记关键口径，完整比较见原文各表。

## 与其他工作对比

- 横向索引见 [多样成功示范、触觉工具链与预见式感知：具身智能小站 10-29 期 58 篇阅读坐标](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**风险高或证据不足时，先交给恢复策略：SEVI用证据式安全评论器同时估计约束风险与认知不确定性，再决定是否覆盖动作；验证覆盖仿真和真机USB插入，其安全表现仍受训练分布约束。**

1. 开源边界：**待发布** — 项目页 HTTP 200，Code 标注 coming soon（脚本扫描）。
2. 核心机制：SEVI用证据式安全评论器同时估计约束风险与认知不确定性，再决定是否覆盖动作；验证覆盖仿真和真机USB插入，其安全表现仍受训练分布约束。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-10-29-58-papers-technology-map](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 评测基准在选型闭环中的定位与取舍

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-591.md)

- [sevi_arxiv_2610_31829.md](../../sources/papers/sevi_arxiv_2610_31829.md)
- [wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)
- [arXiv:2610.31829](https://arxiv.org/abs/2610.31829)
- [arXiv PDF](https://arxiv.org/pdf/2610.31829)：已通读方法部分（实验与附录以略读为准）：§III 问题形式化、§IV-A–§IV-C

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.31829)
- [项目页](https://sevi-safe.github.io/)


## 原文边界核对

SEVI 把安全评估器的分布内外轨迹预测与闭环机器人任务分开；硬件报告安全事件、人工介入率和任务时间。

最终成功不代表学习期间无违规；不确定性估计只能按其所测任务与风险定义解释。

## 工程实践

最终成功不代表学习期间无违规；不确定性估计只能按其所测任务与风险定义解释。


## 局限与风险

最终成功不代表学习期间无违规；不确定性估计只能按其所测任务与风险定义解释。

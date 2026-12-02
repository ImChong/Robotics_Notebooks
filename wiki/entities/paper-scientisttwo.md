---
type: entity
tags: [paper, ai-auto-research, multi-agent, google, autonomous-discovery]
status: complete
updated: 2026-12-02
arxiv: "2609.19644"
project_id: scientisttwo
project: https://scientist-two.github.io/
original:
  - ../../sources/papers/scientisttwo_arxiv_2609_19644.md
related:
  - ../concepts/ai-auto-research.md
  - ./karpathy-autoresearch.md
  - ./paper-rsi-survey-2607-07663.md
  - ../concepts/recursive-self-improvement.md
sources:
  - ../../sources/papers/scientisttwo_arxiv_2609_19644.md
  - ../../sources/sites/scientist-two-github-io.md
summary: "ScientistTwo（Google Cloud AI, arXiv:2609.19644）：问题驱动全自主 multi-agent 研究；107 个人类 SOTA 任务中 80.4% 被超越，生成稿通过四维 integrity audit 与双自动审稿。"
---

# ScientistTwo：用自主 AI 拓展科研边界（Pioneering the Human Knowledge Frontier with Autonomous AI）

**ScientistTwo**（*Pioneering the Human Knowledge Frontier with Autonomous AI*，Google Cloud AI Research 等，[arXiv:2609.19644](https://arxiv.org/abs/2609.19644)）是 **问题驱动** 的 expert-level **自主研究 multi-agent**：以顶会已接受论文所定义的挑战为输入，自动 **复现 SOTA → 提出并验证想法 → ablation → 写稿 → 模拟 peer-review + rebuttal 实验 → meta-review**，在 **107** 任务上报告 **80.4%** beat human SOTA（平均 **+25.2%** 相对增益）。

## 一句话定义

给定人类科学问题，多 agent 闭环完成「超越现有 SOTA 的实证研究 + 可审计论文与代码」，而非单指标 benchmark 刷分。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SOTA | State of the Art | 人类已发表最优基线 |
| LLM | Large Language Model | 各 stage 生成与 critic |
| E2E | End-to-End | idea→code→exp→paper 全链 |
| CoE | Chain of Evidence | integrity audit 框架（沿袭 ScientistOne） |
| RL | Reinforcement Learning | 评测域之一（非唯一） |

## 为什么重要

- **AI Auto-Research 里程碑：** 相对 AI Scientist / ScientistOne，强调 **多数据集 holistic benchmark**、**ablation 驱动 refine**、**rebuttal 补实验**（非只改稿）。
- **机器人读者：** 机器人是官网 Applications 下的一个子领域；本页服务 **研究自动化治理** 与 [ai-auto-research](../concepts/ai-auto-research.md) 交叉，**不** 替代 embodied 控制论文选型。
- **审计标准：** CoE Integrity Audit（分数复现、spec 合规、引用真实性、方法–代码一致）— 49/49 论文四维通过、0/1814 幻觉引用（论文报告）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 作者与机构 | Jaehyun Nam、Jinsung Yoon、Yanzhou Pan、Yubo Wang、Rui Meng、Parthasarathy Ranganathan、Tomas Pfister；其中 Yubo Wang 署名 University of Waterloo，其余署名 Google Cloud AI Research |
| 预印本 | 2026-09-17，[arXiv:2609.19644v1](https://arxiv.org/abs/2609.19644v1) · [HTML](https://arxiv.org/html/2609.19644v1) · [PDF](https://arxiv.org/pdf/2609.19644v1) |
| 项目页 | <https://scientist-two.github.io/> |
| 生成论文数 | 86 篇（beat SOTA 子集） |
| 公开材料 | 官网列出 86 篇生成稿 PDF 及演示；未核实到官方编排源码或可直接下载的完整实验代码 |

## 流程总览

```mermaid
flowchart TB
  G["人工定义问题与对照"] --> I["提取局限和生成候选"]
  G --> B["复现子集基线"]
  I --> S["同一子集筛选"]
  B --> S
  S -->|通过| F["全量核验：对照原论文"]
  S -->|失败或待改进| E["保存实验记录并演化思路"]
  F --> E
  E -->|有剩余预算| S
  F --> A["选优、消融并定位收益"]
  A --> W["用实验记录写稿"]
  W --> R["模拟审稿"]
  R -->|按反馈补实验| W
  R --> M{"元审查达标？"}
  M -->|需改进| A
  M -->|达标| O["稿件和代码产物"]
```

图依据论文 Figure 3、Table 1 与附录 A.2。子集与全量的对照对象不同：前者使用同设定复现的基线，后者参照原论文报告结果。批评代理可接受、要求修订或拒绝；迭代有上限，例如想法实验最多四轮，模拟审稿最多两轮。失败实验的记录可供后续候选复用，不把编译成功等同于科学假设成立。

## 工程实践

| 检查项 | 建议 |
|--------|------|
| 任务定义 | 输入是 **「超越某篇已接受论文」** — 非开放式 chat 研究 |
| 评测 | ScholarPeer 7.5/10、Stanford Agentic Reviewer 5.7/10 vs ICLR/NeurIPS 接受稿均值 |
| 复现 | 先确认个案是否有公开可执行产物；分开检查分数、协议、引用和文稿与实现的一致性 |
| 与 autoresearch 对照 | [karpathy-autoresearch](./karpathy-autoresearch.md) 限 `train.py`+5min — ScientistTwo 是全稿+多域 |

## 源码运行时序图

未找到官方框架入口或生成稿的可下载代码，故不把论文流程图冒充源码运行时序。论文报告系统会生成可执行代码并做重跑审计；官网公开的是生成稿 PDF 和演示，第三方复刻不是官方实现。

## 实验与评测读法

| 口径 | 作者报告 | 解读 |
|---|---|---|
| 任务提升（表 3、4） | 107 项中 86 项超过各自基线（80.4%）；成功项平均相对增益 25.2%，中位数 7.7% | 增益并非在 107 项上求均值；异质指标不等于单一统一分数 |
| 自动审稿（表 2、3） | 86 篇生成稿上，ScholarPeer 为 7.5/10、91.9% 达阈值；Stanford Agentic Reviewer 为 5.7/10、72.1% 达阈值 | 自动评分不是会议录用，也不是 107 项任务的通过率；ScholarPeer 参与修改反馈 |
| 追加审稿（表 5） | 49 篇 ICML 衍生稿上，两轮后 ScholarPeer 达阈值比例为 93.9%；Stanford 从第一轮 73.5% 降为第二轮 69.4% | 多跑一轮并不保证对另一审稿器更有效 |
| 事后证据审计（表 7） | 样本 49 篇；作者报告 49/49 分数复现、0/49 违反规范、0/1,814 虚构引用、49/49 方法与代码一致 | 这是作者对该子样本的审计，不是 86 篇的独立复现；引用存在也不等于支持论点 |
| 人类评审与成本（§4.3） | 33 篇 NeurIPS 衍生稿、9 位评审，整体成对评价 3.0/5（持平），方法严谨性 2.9/5；该组流程平均约 2.5 天、3,765 美元 | 不是全任务的统一成本或会议裁决 |

机器人方向的官方示例 [KinemaAnchor-Manifold](https://scientist-two.github.io/generated-papers/applications/Robotics_KinemaAnchor-Manifold.pdf) 研究仿真场景生成后处理：检查抽屉、柜门等关节在运动中是否仍能正常使用。它是生成稿示例，不是实体机器人控制或真机验证。

## 与其他工作对比

| 维度 | ScientistTwo（本页） | [karpathy-autoresearch](./karpathy-autoresearch.md) | 单点 benchmark 刷分 agent |
|------|----------------------|------------------------------------------------------|----------------------------|
| 输入 | **一篇已接受论文定义的挑战**（问题驱动） | 固定 `train.py` + 5 min 预算 | 一个指标 |
| 闭环范围 | 复现 SOTA → 提想法 → ablation → 写稿 → 模拟审稿/rebuttal → meta-review | 训练脚本改进 | 调参/搜索 |
| 产物 | 作者报告的生成稿与实验代码；官网提供生成稿 PDF | 更快的训练脚本 | 更高的分 |
| 可审计性 | 四维 integrity audit + 双自动审稿 | 直接看指标 | 直接看指标 |
| 开源形态 | 未核实公开编排源码或随稿代码下载 | 单脚本 | 视项目而定 |

- **「107 任务中 80.4% beat human SOTA」要配着任务定义读：** 输入是 **「超越某篇已接受论文」**，也就是目标明确、评测协议现成、对照组固定；这与开放式科研（问题都还没定义好）不是同一个难度，**不能外推成「AI 已能自主做研究」**。
- **自动审稿分数不是同行评审：** ScholarPeer 7.5/10、Stanford Agentic Reviewer 5.7/10 是 **自动评审器** 的打分，与 ICLR/NeurIPS 接受稿均值的对比只能说明「风格与完整度接近」，不替代人类判断新颖性。
- **复现门槛：** 先确认具体个案是否提供可执行材料，再按四维审计逐项核对，否则很难分辨「真增益」与「评测协议漂移」。

## 结论

**ScientistTwo 代表「审计过的 autonomous discovery」上限样本：强在闭环 empirical rigor + integrity，弱在仍依赖人类问题 formulation 与顶会 spec。**

1. **Problem-driven：** 人类给挑战，AI 找超越 SOTA 的路径 — 不是无目标探索。
2. **Rebuttal 执行实验** 是区别于「只会改 LaTeX」agent 的关键。
3. **Integrity audit** 应成为 AI 生成论文的 **最低信任门槛**。
4. Robotics 仅为评测域之一；读 control 论文请走本库 loco-manip / RL 实体页。
5. 站点可核对生成稿；没有公开可执行产物时不能独立复跑。

## 局限与风险

- **Spotlight 级质量：** 论文自述尚未稳定达到 ICML Spotlight 线。
- **自动审稿偏置：** ScholarPeer / Agentic Reviewer ≠ 真人 AC 决策。
- **算力与成本：** 107 全规模实验的 compute 未对普通 lab 友好。

## 关联页面

- [ai-auto-research](../concepts/ai-auto-research.md)
- [karpathy-autoresearch](./karpathy-autoresearch.md)
- [paper-rsi-survey-2607-07663](./paper-rsi-survey-2607-07663.md)
- [recursive-self-improvement](../concepts/recursive-self-improvement.md)
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：ScientistTwo 通过多智能体协作执行复现基线、假设验证、消融改进与审稿反驳的闭环研究流程。
- [Coding Agent 验证闭环 / Evidence-Based Verification Loops for Coding Agents](../methods/coding-agent-verification-loops.md)：该系统引入链式证据（CoE）完整性审计，核验代码实现与方法描述一致性及实验分数可复现性。

## 参考来源

- [scientisttwo_arxiv_2609_19644.md](../../sources/papers/scientisttwo_arxiv_2609_19644.md)
- [scientist-two-github-io.md](../../sources/sites/scientist-two-github-io.md)
- [arXiv:2609.19644](https://arxiv.org/abs/2609.19644)

## 推荐继续阅读

- [ScientistTwo 项目页](https://scientist-two.github.io/)
- [AI Auto-Research 概念页](../concepts/ai-auto-research.md)
- [Hugging Face Papers 2609.19644](https://huggingface.co/papers/2609.19644)

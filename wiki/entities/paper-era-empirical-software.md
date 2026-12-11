---
type: entity
project_id: era-empirical-software
tags: [ai-for-science, code-search, scientific-discovery, google]
status: complete
updated: 2026-12-10
arxiv: "2509.06503"
venue: "Nature 2026"
project: "https://google-research.github.io/era/"
code: "https://github.com/google-research/era"
summary: "把可评分的经验科研软件开发变成候选程序搜索，以外部测评筛选实现，而非改写模型权重。"
original: ../../sources/papers/era_empirical_software_nature_2026.md
sources:
  - ../../sources/papers/era_empirical_software_nature_2026.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-planning-feedback.md
doi: 10.1038/s41586-026-10658-6
---

# ERA：用 AI 开发专家级经验科研软件 | An AI System to Help Scientists Write Expert-Level Empirical Software

## 一句话定义

Empirical Research Assistance（ERA）把可度量的科研软件开发写成程序搜索：模型提出改动，独立评估程序提供分数，搜索器再决定沿哪条分支探索。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| ERA | Empirical Research Assistance | Nature 正式论文采用的名称 |
| FUTS | Flat UCB Tree Search | 在整棵树的历史候选中挑选要扩展的节点 |
| PUCT | Predictor and Upper Confidence Bound Applied to Trees | 用候选相对表现和访问次数平衡探索与利用 |
| RMSE | Root Mean Square Error | 公开回归例子使用负 RMSE 作为越大越好的目标 |

## 为什么重要

简单采样通常反复从相似的提示出发，局部改写又容易卡在一条路径上。ERA 用可保存、可回溯的候选树把实现探索和外部测评分开，适合把过去依赖手工调试的任务整理成可比较的候选族谱。

## 核心机制

将任务目标、约束、评分接口及领域建议交给语言模型。每个合法候选有独立的运行结果，搜索把任务原始分数转为树内相对排名，结合访问记录挑选历史节点，再交给模型改写。不同研究想法可启动不同搜索，表现较好的实现还可以作为新候选的研究线索重新组合。没有修改基础模型，也不把想法本身当作已验证结论。

```mermaid
flowchart LR
    A["任务、评分标准和研究线索"] --> B["产生候选程序"]
    B --> C["受控执行并独立打分"]
    C --> D["保留结果与父子关系"]
    D --> E["在历史节点中平衡探索与利用"]
    E --> B
    D --> F["选择领先方案并做独立复验"]
```

## 工程实践

公开的 California Housing 演示在应用侧用负 RMSE，但 README 和当前入口的 API 环境变量命名并不一致，且 `Sandbox.run` 会报未实现，不能把它视为端到端可运行的安全系统。应分别留存评分逻辑、候选版本和成本，留出独立保留集检查是否只适配公开榜单；外部模型生成的程序不应直接在带凭据的宿主执行。本次未运行该入口或论文实验。

### 源码运行时序图

官方仓库 `google-research/era` 提供基准运行与评测脚本 `implementation/llm.py`、`implementation/futs.py` 与 `implementation/sandbox.py`（检出入口符号 `LLM, GeminiLLM, Problem`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as implementation/llm.py
    participant HARN as implementation/futs.py
    participant AGT as implementation/sandbox.py
    participant MET as google
    RUN->>HARN: Load benchmark manifest and task suite via compute_rank_scores
    HARN->>AGT: Dispatch task observation and query LLM
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 实验与评测

论文图 1b 用 16 个 Kaggle Playground 任务的平均公开榜单百分位评估，树搜索优于单次生成、独立多采样和所比较的 AIDE 配置；加入专家建议还能改变成绩，因此比较时要控制输入信息和搜索预算。文章还在数值积分、遥感分割与时序预测等任务上检验了候选质量。GIFT-Eval 的统一时序方案在当时榜单具有竞争力，并非在所有数据集同时最优。运行评分、因果解释和跨场景有效性是三种证据，不能以单一榜单分数代替。

## 与其他工作对比

[The AI Scientist](paper-ai-scientist-nature.md) 将提案、实验、写作和评审纳入自动化范围。ERA 则缩小问题：人先规定可评分任务，让代码搜索聚焦改善经验表现，便于定义并复验外部指标。

## 源码运行时序

以下仅表示官方参考实现的真实调用界面；评分回调在论文实验中对应独立执行，仓库的 `Sandbox.run` 是未实现的接口，不是隔离后端。

```mermaid
sequenceDiagram
    participant P as playground_s3e1.py
    participant T as futs.search
    participant G as generate_fn
    participant E as execute_fn
    P->>T: 提交初始方案、分数和回调
    loop 候选搜索
        T->>G: 传入所选父候选及父节点评分
        G-->>T: 返回候选实现
        T->>E: 请求受控执行与评分
        E-->>T: 返回评分（要求真实隔离后端）
        T->>T: 记入子节点和访问统计
    end
    T-->>P: 返回最高分方案
```

## 结论

ERA 的实用价值来自可复验的任务指标、可回溯的候选历史和独立执行验证。用于机器人仿真时也应先锁定评分逻辑和部署条件，再评估跨布局的实际收益。

## 局限与风险

目标必须可被外部指标评估；若指标遗漏关键约束，搜索可能提高榜单成绩而不提高实际质量。论文样例依赖领域建议、数据条件与预算，不能用来证明一般科学发现能力。

## 关联页面

- [编码智能体的验证循环](../methods/coding-agent-verification-loops.md)
- [智能体规划与反馈](../methods/agent-planning-feedback.md)

## 参考来源

- [Nature 原文与参考实现归档](../../sources/papers/era_empirical_software_nature_2026.md)
- [Google Research 正式出版入口](https://research.google/pubs/an-ai-system-to-help-scientists-write-expert-level-empirical-software/)

## 推荐继续阅读

- [ERA 项目与搜索案例](https://google-research.github.io/era/)

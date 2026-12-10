---
type: entity
project_id: memrsi
tags: [agent-memory, recursive-self-improvement, reinforcement-learning, meta, gatech, uiuc, stanford, nus]
status: complete
updated: 2026-12-10
arxiv: "2611.36706"
project: "https://litong-liu.github.io/MemRSI/"
summary: "MemRSI 让多模态记忆管理器根据失败日志提出反馈与优化规则的修改，在固定读出评估下共同筛选继续训练后的策略和训练框架。"
original: ../../sources/papers/memrsi_arxiv_2611_36706.md
sources:
  - ../../sources/papers/memrsi_arxiv_2611_36706.md
---

# MemRSI：记忆策略与训练框架的递归共演化 / Learning Self-Improving Memory Agents via Recursive Policy–Harness Evolution

## 一句话定义

MemRSI 让负责写入长期记忆的模型诊断自己的错误、提议调整训练框架，并在继续训练后，用固定的检索和回答协议判断是否保留新版本。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RSI | Recursive Self-Improvement | 本轮保留的管理器参与提出下一轮修改 |
| SFT | Supervised Fine-Tuning | 先教会管理器输出可执行的记忆事务 |
| SC-GRPO | State-Conditioned Group Relative Policy Optimization | 从相同历史记忆状态比较一个会话的候选事务 |
| QA | Question Answering | 以对话后的回答质量衡量记忆用途 |

## 为什么重要

同一个错误答案可能来自初次漏记、后来覆盖、检索不到证据，或回答器推理失误。若把答错的惩罚均摊给整次会话，就很难判断下一轮该训练哪一种写入决策。保留来源、事务日志和旧版本，才能把问题沿证据链定位到具体环节。

## 核心原理

1. **多模态记忆环境。** 当前状态、按时间记录的变化和带原始证据的原子记录分开保存。模型提出新增、更新、删除或不操作，确定性执行器完成验证与写入；检索可以把原始图像和文字交给冻结的回答器。
2. **初始记忆策略。** SFT 学会合法事务；SC-GRPO 在同一个历史状态上为当前会话采样多套写法，分别执行并评分，避免把不同历史带来的差异当成当次写法的收益。
3. **训练框架共演化。** 当前管理器回看带来源的失败诊断，提议修改记忆环境、学习信号或优化设置。先检查候选是否能执行，再从保留的检查点定预算续训。算法 1 的接纳门槛是新策略超过旧检查点的开发评分；等量续训是独立的因果对照，不是每轮门槛本身。读出协议不作为候选的调参对象。
4. **实际保留的四步。** 9B 路径依次将会话奖励细化到单次操作、改在最终记忆库评估操作贡献、围绕实际改变状态的动作分组，再只对有测量支持的动作做方差控制。搜索过的记忆结构和奖励时检索改动并未带来同样改善。

```mermaid
flowchart TD
  Session["会话文字和图像"] --> Manager["记忆管理器提出事务"]
  Manager --> Bank["校验执行并写入带来源的记忆"]
  Bank --> QA["固定检索、回答和评分"]
  QA --> Trace["沿证据和操作日志诊断失败"]
  Trace --> Proposal["当前管理器提议修改训练框架"]
  Proposal --> Verify{"候选可执行且信号有效？"}
  Verify -->|否| Keep["保留原策略和框架"]
  Verify -->|是| Train["从当前检查点定预算续训"]
  Train --> Gate{"固定开发评估得分上升？"}
  Gate -->|否| Keep
  Gate -->|是| Promote["共同保留新策略和框架"]
  Keep --> Manager
  Promote --> Manager
```

## 工程实践

- 若要复核训练增益，应锁住检索、回答器和评分协议，同时保留旧框架等量续训与最终框架从 SFT 起步这两组对照。
- 附录 A 的 9B 候选完成一次试训用 10 次更新和 640 条采样轨迹；候选筛选反复使用 4 段对话的 426 道题。它是开发集，不是可以反复使用还宣称独立的测试集。
- 项目仓 [固定提交](https://github.com/Litong-Liu/MemRSI/tree/f81ca9728a47093dcaee93de60e722ecdaebedaf) 为静态文档，未核实训练实现或权重。流程图依据论文，没有运行作者训练代码。

### 源码运行时序图

官方仓库 `Litong-Liu/MemRSI` 提供基准运行与评测脚本 `evaluation/run_eval.sh`、`benchmark/run/rounding_retrieval.py` 与 `benchmark/train_memr1/episode_memory_env.py`（检出入口符号 `Client, dialogue_ids_of, primary_round_of`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as evaluation/run_eval.sh
    participant HARN as benchmark/run/rounding_retrieval.py
    participant AGT as benchmark/train_memr1/episode_memory_env.py
    participant MET as requests
    RUN->>HARN: Load benchmark manifest and task suite via dialogue_ids_of
    HARN->>AGT: Dispatch task observation and query Client
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | MemRSI: Learning Self-Improving Memory Agents via Recursive Policy–Harness Evolution |
| 作者 | Litong Liu、Tianxin Wei 等 |
| 机构 | Meta AI；佐治亚理工学院；伊利诺伊大学厄巴纳-香槟分校；斯坦福大学；新加坡国立大学 |
| 版本 | arXiv:2611.36706v1，2026-11-26 |

## 实验与评测

以下汇总论文在 Mem-Gallery、MemEye、LoCoMo 及七个未见迁移设置上的报告结果（未核实训练源码，未复跑）。

## 基线对比与消融

| 比较 | 作者报告 | 解读 |
|---|---|---|
| 表 1，Mem-Gallery / MemEye / LoCoMo | 完整 MemRSI 的均分 77.5；最强受控基线 UniversalRAG 68.9 | +8.6 分包含记忆结构、初始训练与递归改动，而非递归阶段单独收益 |
| 表 2，Mem-Gallery 9B | E0 85.62，E4 88.03；旧框架等量续训 84.36，最终框架固定后从 SFT 训练 86.33 | 在本设定中，不能用“多训练几步”解释全部收益 |
| 表 6，仅用 Mem-Gallery 训练及选型 | 相比未训练版本，七个未见设置均改善；相比 SC-GRPO，递归阶段只改善 5/7 | LoCoMo −0.1，LongMemEval −2.6；不同基准不宜共用无条件的提升承诺 |

## 结论

本研究最有价值的是把“哪个记忆操作导致效果变化”变成训练信号，并让改动随当前策略的错误而变化。

- 先保存证据和版本链，再引入按操作回放；否则很难区分覆盖错误与检索错误。
- 迟到的收益应在最终记忆状态测量，而不是只看写入当时的即时分数。
- 分开报告完整系统、等量训练对照和跨基准退化，不把开发集的增益当作通用规律。

## 局限与风险

开发集重复参与候选筛选，存在对该评估的适配风险。表 7 记录了未保留和停止执行的尝试；更丰富的记忆也可能让系统在证据不足时更容易作答，而非正确拒答。论文没有验证实体机器人或生产环境在线自我改写，不应直接套用到控制器或设备权限更新。

## 关联页面

- [智能体 Harness](../methods/robot-agent-harness.md)：对比训练规则与部署执行接口。
- [GRPO](../methods/grpo.md)：理解同一历史状态内的组内反馈。
- [递归自我改进](../concepts/recursive-self-improvement.md)：理解续训、接纳门槛与下一轮提议的关系。
- [智能体记忆与 Dreaming](../concepts/agent-memory-and-dreaming.md)：对照静态整理与训练期策略优化。

## 参考来源

- [MemRSI 原文及官方材料归档](../../sources/papers/memrsi_arxiv_2611_36706.md)

## 推荐继续阅读

- [论文 §4.4 与附录 A.4、B.3](https://arxiv.org/pdf/2611.36706v1#page=12)：分别看共演化对照、开发集协议和未采纳提议。

---
type: entity
project_id: egoprobe-streaming-egocentric-memory
arxiv: "2610.17128"
project: https://egoprobe.github.io/
code: https://github.com/hkkkpang/EgoProbe
dataset: https://huggingface.co/datasets/hkkkpang/EgoProbe
tags: [paper, benchmark, egocentric-video, streaming, memory, evaluation, perception]
status: complete
updated: 2026-12-26
original:
  - ../../sources/papers/egoprobe_arxiv_2610_17128.md
sources:
  - ../../sources/papers/egoprobe_arxiv_2610_17128.md
  - ../../sources/repos/egoprobe.md
  - ../../sources/sites/egoprobe.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-visual-perception.md
  - ./paper-s-ember.md
  - ./paper-sa-2605-09874-egomemreason-a-memory-driven-reasoning-benchmark.md
summary: "EgoProbe 分离第一视角流式视频中记得多远与指定事件细节记得多准确；2366独立QA、3595任务、671 streams。严格流式和离线prefix不可混作同一协议；两轮成功率分母含未触发第二轮。MIT评测代码和公开标注，原始视频另取。"
---

# EgoProbe：第一视角流式视频长期与精确记忆评测

[论文 v2](https://arxiv.org/abs/2610.17128v2) · [项目主页](https://egoprobe.github.io/) · [代码](https://github.com/hkkkpang/EgoProbe) · [数据集](https://huggingface.co/datasets/hkkkpang/EgoProbe)

| 项目 | 信息 |
|---|---|
| 团队 | HKUST、KAUST、ECNU、NTU |
| 作者 | Haokai Pang、Yuqian Fu、Yifei Wang、Yujiao Shen、Tianwen Qian、Mohamed Elhoseiny、Hongbo Fu |
| 开放范围 | MIT 评测代码；HF 标注公开，未声明标准数据许可；Ego4D/EgoLife 原始视频独立获取 |
| 评测对象 | 视频问答的事件记忆，非机器人操作策略成功率 |

## 一句话定义

EgoProbe 将流式第一视角视频的记忆拆成两种可诊断能力：能否在很久之后找回过去的信息，以及能否从多次相似事件中回忆指定那一次的正确细节。

## 英文缩写速查

| 缩写 | 英文含义 | 中文 |
|---|---|---|
| QA | Question Answering | 问答 |
| R1/R2 | Round 1/2 | 粗粒度识别 / 目标事件细节 |
| MLLM | Multimodal Large Language Model | 多模态大模型 |
| KV | Key-Value | 注意力缓存 |

## 为什么重要

机器人在持续工作中可能多次拿起同一工具、将其放到不同位置。一句“之前把工具放到哪”只有结合事件时间与上下文才能正确回答；记住做过某事不代表知道哪一次。此基准适合测记忆架构，不能替代位姿估计、真实操作或安全验证。

## 核心原理

- Base：1137个单轮问题，人工核验目标证据结束到提问之间无相关干扰事件；Echo：1229个单轮及对应1229双轮任务。回忆间隔从31.63秒到138.54小时，24.4%至少30分钟。
- 四段构造：从 QaEgo4D、EgoLife 的时间戳描述中词汇检索，LLM确认不同事件及不同答案；延迟提问时间；检测、编辑、验证最少消歧提示，最多两次重写；根据真实相关事件生成干扰项及粗到细对话。
- 2555候选两人独立审查后第三人裁决，原一致2421/2555，Cohen κ=.831；最终2366独立QA，保留率92.6%。Base还需核验完整间隔。
- 时间截断：只读到 query time；严格流式持续写入记忆，不知道未来问题；离线 prefix 在提问时检索或抽取历史帧，即使同样截断也不是同一约束。
- R1 正例按构造全Yes，只有正确解析Yes才执行R2，共用同一观测，R2接真实R1回答。双轮完成率=(R1与R2均正确数)/全部双轮数，不能用条件R2准确率替代；Always-Yes+随机R2为25%，两个随机猜测为12.5%。500负R1独立诊断。

```mermaid
flowchart LR
    A["源视频与时间标注"] --> B["检索和确认相关事件"]
    B --> C["按事件及边界延迟查询"]
    C --> D["消歧：检测、编辑、验证"]
    D --> E["四选一及可选两轮对话"]
    E --> F["两人审核与第三人裁决"]
    F --> G["冻结题目与标注"]
    G --> H["Base 无相关干扰"]
    G --> I["Echo 相关事件干扰"]
```

## 评测结果与对比条件

| 条件 | 作者报告 |
|---|---|
| 17模型整体 | GPT-5.6-Sol Base55.32%、两轮43.69%；离线历史输入 |
| 严格流式 StreamForest | Base50.66%、Echo单轮38.89%、两轮35.39% |
| VST | R1 95.28%、两轮33.93%，约61.4%全体对话粗粒度正确但细节错误 |
| Base ≥12h | 七流式模型28–39%，各模型最低区间 |
| 同题不同间隔 | QaEgo4D最短至最长降低9.09–23.38pp，EgoLife降低17.39–24.35pp |
| 固定干扰选项数 | 300题，1至≥3相关事件，准确率下降3–21pp、事件错误率升17–23pp |
| 938同题删除相关事件 | 准确率升5.86–12.37pp；991同题前后对照下降4.74–13.02pp |
| 905 QaEgo4D Base target-only | 七模型均值50.73→69.39%，只给正确证据仍非满分 |
| 500配对正负R1 | VST均衡87.70% vs Always-Yes50%，StreamingVLM49.70% |

删除事件以之前画面重复填充，保留时长与目标证据但改变视觉内容；前后比较同时改变间隔，两个对照互补，不能指称严格随机因果。表2专有模型输入128历史帧，与持续记忆模型不同。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant C as run_eval
    participant T as prepare_tasks
    participant S as execute_stream
    participant A as Adapter
    participant J as Scorer
    C->>T: load package and select tasks
    T-->>S: question, options, query timestamp
    loop chronological frames
        S->>A: observe full causal chunks
    end
    S->>A: isolated answer context, partial chunk
    A-->>S: parsed R1
    opt parsed Yes for dialogue
        S->>A: R2 same visual history
        A-->>S: parsed R2
    end
    S->>A: restore persistent memory
    S-->>J: prediction journal
    J->>J: join labels, fixed denominator
```

## 工程实践与局限

公开 package 的官方 load_package 在 CPU 实际装载成功：3595任务、671 streams、1137/1229/1229；另对1229 parent links 验证时间、stream、R2选项及答案一致。670 QaEgo4D 视频流 + 1 EgoLife 长录制 participant stream，非671短视频文件。数据只含标注，原始视频需获取权限；未运行模型、API或完整视频解码。公开三JSON未包含论文补充500负R1任务；数据 card 未填标准许可。源码 adapter 指南列5个 streaming、4个offline、2个API接入，不能假定论文17模型全部一键运行。仅视觉输入、无音频，最远近六天；未测数周数月；不是机器人实际控制或记忆保持的闭环保证。

## 结论

机器人事件日志宜保留 timestamp、对象ID、事件关系及原始证据引用。测试时至少独立报告直接证据理解、历史保留/检索、相似事件混淆；冻结题目与时间截断并避免未来帧、答案影响持久记忆。此为工程启发而非论文验证的机器人记忆设计。

## 参考来源

- [论文全文与附录](../../sources/papers/egoprobe_arxiv_2610_17128.md)
- [代码与实际标注核验](../../sources/repos/egoprobe.md)
- [项目页](../../sources/sites/egoprobe.md)

## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- 第一视角视频问答属于认知评测，可与后续策略执行指标分开选型。 [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)
- 在线感知与历史记忆都依赖清楚的输入时序。 [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)
- [S-EMBER](./paper-s-ember.md)
- [EgoMemReason](./paper-sa-2605-09874-egomemreason-a-memory-driven-reasoning-benchmark.md)
- [具身测评纵深](../../roadmap/depth-embodied-eval.md)

## 局限

有相似事件的语义边界来自注释和人工判断，不能穷尽所有隐含干扰；真实机器人还须测多模态状态、动态环境、任务完成与记忆读写延迟。离线 query-time retrieval 参考不代表持续流式能力；尚无独立模型复现。

## 推荐继续阅读

- [官方数据结构](https://huggingface.co/datasets/hkkkpang/EgoProbe/blob/main/SCHEMA.md)
- [官方评测数据准备](https://github.com/hkkkpang/EgoProbe/blob/main/data/README.md)

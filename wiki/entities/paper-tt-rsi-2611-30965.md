---
type: entity
project_id: tt-rsi-2611-30965
arxiv: "2611.30965"
project: https://uanu2002.github.io/TT-RSI/
tags: [paper, rsi, test-time-training, distillation, sjtu, shanghai-ai-lab, cuhk, ustc, fudan, usyd]
status: complete
updated: 2026-12-11
summary: "TT-RSI 先在上下文中用最新可见解答迭代重解，再让固定教师按相邻解答提供策略内蒸馏信号，形成有界的推理与权重改进闭环。"
original:
  - ../../sources/papers/tt-rsi-2611-30965.md
sources:
  - ../../sources/papers/tt-rsi-2611-30965.md
related:
  - ../methods/rlcr-collective-inference-time-scaling.md
  - ../methods/multi-expert-distillation.md
  - ./paper-spin-self-play-fine-tuning.md
---
# Beyond Self-Consistency: Recursive Self-Improvement at Test Time · 超越自洽投票的测试时递归自我改进

## 一句话定义

**TT-RSI** 用上一轮的完整可见解答来重解同一题，再将相邻解答提供的指导蒸馏进权重；它比较的是有界的推理和训练迭代，不是无约束地持续自我升级。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| TT-RSI | Test-Time Recursive Self-Improvement | 上下文迭代与权重蒸馏组合 |
| SC | Self-Consistency | 独立采样答案后按频次选取 |
| OPSD | On-Policy Self-Distillation | 在学生当前采样的前缀上对齐教师的 token 分布 |
| KL | Kullback–Leibler Divergence | 教师与学生分布间的训练差异度量 |
| TV | Total Variation | 比较两种教师参考的逐 token 分布变化 |
| LoRA | Low-Rank Adaptation | 论文用来更新模型的低秩适配参数 |

## 核心信息

| 条目 | 内容 |
|---|---|
| 机构 | 上海交通大学、上海人工智能实验室、香港中文大学、中国科学技术大学、复旦大学、悉尼大学 |
| 版本 | arXiv:2611.30965v1，2026-11-23 UTC |
| 一手入口 | [论文 PDF](https://arxiv.org/pdf/2611.30965v1) · [项目页](https://uanu2002.github.io/TT-RSI/) · [作者仓](https://github.com/uanu2002/TT-RSI) |
| 源码边界 | 作者仓目前是项目页源文件，方法 Code 标记 Coming soon；未见可下载模型权重 |

## 为什么重要

独立答案投票容易忽略前一轮正确的中间步骤，也可能让错误多数成为训练目标。TT-RSI 把“前一轮有什么可复用”和“能否让下一轮从更好的起点开始”分开，对照 [推理时预算扩展](../methods/rlcr-collective-inference-time-scaling.md) 与 [蒸馏信号设计](../methods/multi-expert-distillation.md)。

## 核心原理

- **In-Context RSI**：首轮只看题目，此后每次只携带最近一轮的完整可见推导和答案，不携带隐藏推理轨迹、不堆叠整段历史。以中性参考让模型重新解题，不强制判定上一轮错误；返回最后一次答案，无需投票。
- **In-Weight RSI**：当前策略生成相邻解答 `a1, a2`，另外生成不带参考与带 `a1` 的学生 rollout。教师权重始终冻结为初始模型，分别以 `a1, a2` 作额外条件，在相同学生 token 前缀提供回答与改进的蒸馏目标。加速项还用 `a2` 指导首答，对教师随参考改变较大的位置加权。下一轮参考来自更新后的学生，不是不断替换教师权重。
- **理论口径**：固定纠错率 `f` 和破坏率 `b` 的二状态近似下，只有从错到对的概率质量超过从对到错，迭代才改善准确率；极限为 `f/(f+b)`。附录的精确分布备份是假设下的分析，和带裁剪、有限采样的 token 级训练不等价。

```mermaid
flowchart LR
    Q["无标签题目"] --> A["初始解答"]
    A --> B["把最新可见解答作为中性参考"]
    B --> C["重新解题"]
    C -->|继续改进| B
    C -->|推理预算结束| F["输出末轮答案"]
    A --> T["相邻解答作为冻结教师的参考"]
    C -->|取相邻的前两份| T
    T --> S["在学生 rollout 上蒸馏"]
    S --> N["更新后的学生策略"]
    N --> A
```

## 实验与结果

表 1 为五个竞赛数学集的平均准确率，不是机器人数据。主实验各方法用目标评测集的无标签题目适配，标签只用来打分，所以不能当成完全未接触题目的零样本结果。

| Qwen3 | Base | 只做权重 RSI | TTPO + SC | TT-RSI |
|---|---:|---:|---:|---:|
| 1.7B | 34.84% | 41.99% | 44.67% | 50.48% |
| 4B | 55.76% | 61.90% | 65.76% | 69.64% |
| 8B | 60.10% | 64.17% | 67.58% | 72.24% |

- 完整方法相对 Base 平均 **+13.89 个百分点**、相对 TTPO + SC **+4.79 个百分点**。所谓同预算指生成 token 数，不含上下文输入和训练总成本；TT-RSI 用一次首答加十次改进。
- Qwen3-4B 从 AIME26 或 HMMT26 适配后，各自转测三个未更新的目标数学集，平均增益为 2.37 和 3.05 个百分点；范围仍是数学。AIME26 初始多数错误的六道题中，权重更新后 2/6 的多数转对，不足以推断普遍纠错能力。
- 作者的纯上下文效率对照只在 4B 与 AIME26、HMMT26 的设定下：第五次尝试超过十样本投票的准确率，同时少生成 68.6% token。这个口径不是完整训练加推理的省算力比例。

## 与其他工作对比

- **TTPO + SC** 先依多数生成训练目标，推理再并行采样投票；TT-RSI 以相邻修订为监督，推理串行重解。相同生成 token 不意味着相同并行延迟。
- **SPIN** 用人类示范作外部正例锚；TT-RSI 在目标题上不使用标签训练，但依赖初始教师、模型自己可修正的推导及人工定义的评估函数。

## 结论

这篇论文最有用的证据是：在有限的数学设定里，改进解答可以作为比答案频次更有信息量的监督。

- 推理时记录每轮的纠错与破坏，不能只看最终准确率。
- 训练前锁定哪些参数冻结、生成哪些参考和如何计预算；对照“只做上下文”和“只改权重”。
- 单列可接触测试题的适配成绩与未见题迁移，不把两种协议混用。
- 迁移到机器人必须另设可验证的物理结果、权限与停止边界；本文没有工具 Agent 或真机实验。

## 工程实践

算法图来自论文与附录，不是运行时源码图。官方 GitHub 仓目前仅含项目页与素材；没有可核对的 TT-RSI 训练或推理入口。研究记录应分开保存生成／输入 token、训练代价，以及固定预算的无标签评测口径。

### 源码运行时序图

对应官方仓库 [`uanu2002/TT-RSI@dc4ff51`](https://github.com/uanu2002/TT-RSI/tree/dc4ff51)（公开单入口脚本 `train.py` 与 `docs/static/js/` 展示资源）。以下按核对源码展示测试时递归自我改进（Test-Time RSI）训练入口调用链：

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 用户
    participant Entry as "train.py"
    participant Model as 策略模型与多路径生成器
    participant Filter as 自洽验证 / 测试时更新器

    Dev->>Entry: 启动 train.py 并传入测试时自改进参数
    loop 递归自改进轮次
        Entry->>Model: 从当前提示/状态采样多条候选推理轨迹
        Model-->>Filter: 提交候选样本用于对比与评分筛选
        Filter-->>Entry: 生成高质量伪标签回流更新模型参数
    end
```

## 局限与风险

仅验证 Qwen3 到 8B 参数和竞赛数学。真实任务可能没有简单、独立的正确性检查；参考也可能不断保持错误。分布备份结果不能推出开放式任务上的持续改进或更高的极限。

## 关联页面

- [推理时预算扩展](../methods/rlcr-collective-inference-time-scaling.md)
- [多专家蒸馏](../methods/multi-expert-distillation.md)
- [SPIN：语言模型有界权重迭代](paper-spin-self-play-fine-tuning.md)
- [递归自我改进纵深 Stage 2](../../roadmap/depth-rsi.md#stage-2-权重级有界闭环自生成数据与真机自进化)

## 参考来源

- [arXiv v1 全文及作者项目页核对](../../sources/papers/tt-rsi-2611-30965.md)

## 推荐继续阅读

- [作者项目页：主要结果与改进案例](https://uanu2002.github.io/TT-RSI/)

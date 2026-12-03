---
type: entity
project_id: huxley-godel-machine
title: "Huxley-Gödel Machine: Human-Level Coding Agent Development by an Approximation of the Optimal Self-Improving Machine / 赫胥黎–哥德尔机：用谱系潜力优化编码智能体"
arxiv: "2510.21614"
venue: "ICLR 2026 Oral"
code: https://github.com/metauto-ai/HGM
status: complete
updated: 2026-12-03
tags: [paper, kaust, recursive-self-improvement, coding-agent, evolutionary-search]
summary: "HGM 区分当前智能体的任务表现与它能否产生更强后代，按谱系聚合结果指导扩展，按单节点证据分配评测。"
original:
  - ../../sources/papers/hgm_arxiv_2510_21614v3.md
sources:
  - ../../sources/papers/hgm_arxiv_2510_21614v3.md
  - ../../sources/repos/huxley-godel-machine.md
related:
  - ./paper-darwin-godel-machine.md
  - ./paper-hyperagents.md
  - ./paper-mendel-godel-machine.md
  - ../methods/agent-planning-feedback.md
  - ../methods/ai-benchmark-evaluation.md
---

# Huxley-Gödel Machine（HGM）：用谱系潜力优化编码智能体 | Human-Level Coding Agent Development by an Approximation of the Optimal Self-Improving Machine

## 一句话定义

HGM 不把当前编码分数当作父代唯一价值，而用一整个谱系的评测结果估计它能否产生更好的后代，并把生成新版本和复评已有版本分开调度。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HGM | Huxley–Gödel Machine | 按谱系潜力引导的编码智能体搜索 |
| CMP | Clade-Level Metaproductivity | 一个节点及其谱系沿后续搜索产生强候选的潜力 |
| MPM | Metaproductivity–Performance Mismatch | 当前任务表现与未来改进潜力的错配 |
| TS | Thompson Sampling | 从估计的后验抽样，在不确定性下选候选 |

## 为什么重要

今天的高分不能保证明天的高质量后代。若只扩展高分节点，现阶段普通但有潜力的谱系可能过早消失；若给每个新节点一整批固定测例，又会在未必值得探索的版本上消耗预算。HGM 把两项决策拆开：选谱系来生成新代理，选节点来获取更多评测证据。

## 核心机制与流程

1. 从固定的初始编码智能体出发，归档候选版本的亲子关系以及任务成功和失败记录；优化对象是代理程序，不是底座模型权重。
2. 扩展时按谱系证据估算 CMP，再用 Thompson 采样选择亲本；评测时改用单节点的任务成败数据，为它分配一道未测任务。
3. 异步调度扩展和评测，计入在途工作，动态决定扩树还是补证据；预算结束后按候选后验效用选择输出，而不是简单取单次最高分。
4. 理论部分假设任务可重置、效用由最终代理决定、自改成本等量，且可获得真实 CMP；实验里使用估计值，不具备原理论机器的一般最优保证。

```mermaid
flowchart LR
    A["初始编码智能体"] --> B["归档谱系与任务结果"]
    B --> C{"预算用于扩展还是评测"}
    C -->|"扩展"| D["聚合谱系证据，选择新版本亲本"]
    C -->|"评测"| E["依据单节点证据分配新测例"]
    D -->|"加入有效的新版本"| B
    E -->|"记录测例结果"| B
    B -->|"到达预算"| F["选出后验效用较高的代理"]
```

## 源码运行时序图

以下为 [作者公开仓库](../../sources/repos/huxley-godel-machine.md) 中学术编程测评的数据流静态核对；未执行代理、调用付费 API 或运行作者成绩表。

```mermaid
sequenceDiagram
    participant H as hgm.py 研究调度
    participant T as tree.py 节点结果
    participant U as hgm_utils.py 研究工作器
    participant B as 外部编程测例评测
    H->>T: 获取谱系或单节点的评测摘要
    alt 谱系扩展
        H->>U: 提交候选生成
        U-->>H: 返回可归档的候选版本
    else 学术基准复评
        H->>U: 提交单个未评测任务
        U->>B: 对候选进行封闭数据集测评
        B-->>U: 返回任务通过或失败
        U-->>H: 返回外部评分结果
    end
    H->>T: 更新谱系记录和评测证据
```

## 实验与评测

以下为作者报告的口径，均非本次复现。机构为阿卜杜拉国王科技大学（KAUST）。

| 实验 | HGM | 对照及口径 |
|---|---|---|
| 谱系潜力相关性（表 1） | SWE-Verified-60 加权 Pearson 0.778；Polyglot 0.626 | DGM 为 0.285、0.383。事后经验目标基于已展开树，并排除与目标直接相关的祖先／子树证据，不是线上无偏预测精度。 |
| 800 次测例比较（表 2） | SWE-Verified-60 为 56.7%、517 分配 CPU 小时；Polyglot 为 30.5%、347 小时 | 同起点重做的 DGM 为 53.3%／1231 小时、27.1%／2385 小时。2.38 倍是 Verified-60 的分配 CPU 小时之比，不是墙钟加速；56.7% 也不是 Polyglot 分数。 |
| 完整 SWE-Verified（§4.3） | 53.2% → 61.4%，8000 次测例 | 有 500 道任务，使用更强起点及不同预算，不应混入上面的 60 题对照。 |
| 跨数据集（§4.3） | GPT-5 mini 下，去重后的 SWE-Lite 为 40.1%，完整 SWE-Lite 为 49.0% | 初始祖先为 34.8%／44.0%；Lite 与 Verified 有 93 道重叠，去重成绩更适合衡量新实例。 |

## 与其他工作对比

[DGM](paper-darwin-godel-machine.md) 重在保留可分叉的档案，按当前得分和探索程度采样；HGM 进一步聚合后代证据并拆开扩展和评测的预算。[Hyperagents](paper-hyperagents.md) 可改的是产出改动的元程序，HGM 更换的是研究者设计的谱系调度；两个工作不是同一论文或版本。

## 工程实践

固定测试任务、评测器版本、预算和资源统计方式，再分别记录谱系深度、每节点样本量、搜索成本和未见任务成功率。生成代码应在最小权限隔离环境内审阅，不接入生产仓库、实际控制环或可访问现实资产的执行环境。官方包装脚本包括会清理共享 Docker 资源的操作，本次只读审查，未直接运行该脚本。

## 局限与风险

相关性来自有限候选树，受测试分配与可完成任务的影响；异步运行还可能优先收集较快返回的容易任务。论文的“人类级”指特定 SWE-Lite 对照，而非普适软件工程能力或机器人能力，也不构成独立安全验证。

## 结论

- 评估“选哪个父代继续改”，应同时考虑谱系发展和当前表现。
- 比较搜索效率时，先对齐任务子集、主干模型、测例预算与 CPU 小时定义。
- 真正的迁移证据来自排除重叠任务后的独立评测，不来自搜索时的同集最高分。

## 关联页面

- [智能体规划与反馈](../methods/agent-planning-feedback.md)
- [模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [达尔文哥德尔机](paper-darwin-godel-machine.md) · [Hyperagents](paper-hyperagents.md) · [Mendel Gödel Machine](paper-mendel-godel-machine.md)

## 参考来源

- [HGM 论文原文与实验核对](../../sources/papers/hgm_arxiv_2510_21614v3.md)
- [HGM 官方源码与版本](../../sources/repos/huxley-godel-machine.md)

## 推荐继续阅读

- [ICLR 2026 论文](https://openreview.net/pdf?id=T0EiEuhOOL)
- [arXiv v3 全文 PDF](https://arxiv.org/pdf/2510.21614v3)

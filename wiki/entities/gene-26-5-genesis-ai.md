---
type: entity
status: complete
tags: [foundation-model, manipulation, dexterous-hand, teleoperation, industry, genesis-ai]
updated: 2026-12-10
related:
  - ./genesis-sim.md
  - ./genesis-world-10.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/imitation-learning.md
  - ../concepts/foundation-policy.md
sources:
  - ../../sources/papers/genesis_gene_ecosystem.md
summary: "GENE-26.5 是 Genesis AI（公司）公开的机器人操作基础模型品牌，与开源仿真项目 Genesis-Embodied-AI 名称相近但主体不同；当前公开信息以演示与媒体报道为主，尚无同名 arXiv 论文入库。"
original: ../../sources/papers/genesis_gene_ecosystem.md
---

# GENE-26.5（Genesis AI 操作基础模型）

**GENE-26.5** 指 **Genesis AI**（全栈机器人公司，官网域名 genesis-ai.company）在 2026 年前后对外发布的 **机器人操作基础模型** 品牌，与开源物理仿真项目 **[Genesis (仿真器)](genesis-sim.md)**（Genesis-Embodied-AI）仅英文名称相近，**并非同一产品**。

## 一句话定义

**GENE-26.5**：GENE-26.5 是 Genesis AI（公司）公开的机器人操作基础模型品牌，与开源仿真项目 Genesis-Embodied-AI 名称相近但主体不同；当前公开信息以演示与媒体报道为主，尚无同名 arXiv 论文入库。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AI | Artificial Intelligence | 人工智能 |

## 为什么重要？

- 产业侧将「基础模型 + 专有硬件（灵巧手）+ 数据采集管线」打包宣传，代表 **数据瓶颈** 仍是灵巧操作落地的核心叙事。
- 对研究者而言，需在文献检索与选型时 **核对机构与仓库**，避免把公司新闻稿与 [Genesis: A Generative and Universal Physics Engine](https://arxiv.org/abs/2412.12919) 混为同一主体。

## 核心公开信息（提炼）

根据公司与行业媒体报道的综合归纳（非同行评审）：

- **能力叙事**：长时域、双手协调、实验室级精细操作、线束/电子装配、在空操作（如魔方）等演示向任务。
- **系统组成**：与模型并列强调 **人形尺度灵巧手**、以及更低成本、更高效率的 **数据手套 / 数据引擎**，用于规模化人类演示或遥操作数据。
- **仿真基础设施（2026-05 博客）：** 同公司 [Genesis World 1.0](genesis-world-10.md) 将仿真定位为 **机器人基础模型的闭环评测与迭代引擎**（预训练仍主要来自真机；仿真侧强调 real-to-sim 相关性而非当前阶段的仿真预训练数据）。详见 [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md)。
- **证据等级**：适合作为 **产业动向与竞品扫描**；算法细节、数据规模、评估协议需以未来技术报告或论文为准。

## 机制与架构图

```mermaid
flowchart LR
    Data["数据手套 / 人类演示与遥操作真机数据"] --> Model["GENE-26.5 操作基础模型"]
    Hand["专有人形尺度灵巧手硬件"] --> Model
    Model --> Tasks["长时域与双手精细操作 (装配 / 魔方等)"]
    Model <--> World["Genesis World 1.0 (real-to-sim 闭环评测与迭代引擎)"]
```

## 公开演示视频

以下为公司/相关频道在 YouTube 上发布的演示片段，便于对照上文「能力叙事」逐项观看；**并非**标准化基准评测，不能替代论文级协议与可复现实验。

- [GENE at work](https://youtu.be/6K_bGH54ltI)
- [Playing Piano](https://youtu.be/OWVLDTvH1Hk)
- [Picking up multiple objects](https://youtu.be/Z-6YEOv6Gvs)
- [Cooking eggs](https://youtu.be/qcpfa7uAEeE)
- [Lab Pipetting](https://youtu.be/RbdsWN5QUwY)
- [Making a smoothie](https://youtu.be/nrKoVy8nXvU)
- [Solving a Rubik's cube](https://youtu.be/y5wB2w99xSc)
- [Wire Harnessing](https://youtu.be/oSmzFHclhMs)

## 核心机制

GENE-26.5 是 Genesis AI（公司）公开的机器人操作基础模型品牌，与开源仿真项目 Genesis-Embodied-AI 名称相近但主体不同；当前公开信息以演示与媒体报道为主，尚无同名 arXiv 论文入库。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

- 将 **GENE-26.5** 与 **Genesis 仿真器** 当作同一团队或同一代码基线。
- 在未核对作者单位的情况下，用「Genesis」一词在论文 Related Work 中一笔带过。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，理解操作任务与工具接口。
- [Genesis World 1.0](genesis-world-10.md) — 公司全栈仿真与大规模闭环评测
- [Genesis (仿真器)](genesis-sim.md) — 开源多物理场仿真与数据生成平台
- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md) — 评测优先于仿真训练数据的开发范式
- [模仿学习 (Imitation Learning)](../methods/imitation-learning.md) — 遥操作与演示数据驱动的典型范式
- [Foundation Policy](../concepts/foundation-policy.md) — 机器人基础策略/基础模型概念定位

## 推荐继续阅读

- Genesis AI 官网：<https://genesis-ai.company/>
- The Robot Report 报道：<https://www.therobotreport.com/genesis-ai-introduces-gene-foundation-model-more-dexterous-manipulation/>

## 参考来源

- [genesis_ai_simulation_world_10_blog（Genesis AI：仿真与 World 1.0）](../../sources/blogs/genesis_ai_simulation_world_10_blog.md)
- [genesis_gene_ecosystem（原始资料汇编）](../../sources/papers/genesis_gene_ecosystem.md)
- **演示视频（YouTube）**：与上文「[公开演示视频](#公开演示视频)」节所列 8 条链接一致（GENE at work、钢琴、多物体抓取、煎蛋、移液、思慕雪、魔方、线束等），作为能力演示的一级来源。

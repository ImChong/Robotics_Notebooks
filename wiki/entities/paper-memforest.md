---
type: entity
tags: ['paper', 'agent-memory', 'llm-agents']
status: complete
updated: 2027-01-02
arxiv: "2609.08273"
venue: "arXiv 2026"
code: https://github.com/Celina-love-sweet/MemForest
related:
  - ../overview/visual-focus-data-efficiency-10-papers-technology-map.md
  - ../methods/imitation-learning.md
  - ../concepts/robot-in-context-learning.md
  - ../concepts/embodied-semantic-cognitive-map.md
  - ../concepts/model-context-protocol.md
sources:
  - ../../sources/papers/memforest_arxiv_2609_08273.md
  - ../../sources/blogs/wechat_embodied_station_visual_focus_10_papers_2026-09-09.md
summary: "MemForest（arXiv:2609.08273）：EventTree 分区 + 渐进合并压缩智能体记忆；50% 压缩下 Mem0 保留 97.1% 性能、检索 1.89× 加速。"
original:
  - ../../sources/papers/next500-20261212-rank-279.md
authors:
  - "Junxi Wang"
  - "Te Sun"
  - "Jiayi Zhu"
  - "Chen Zhang"
  - "Siyuan Li"
  - "Xuyang Liu"
  - "Zichen Wen"
  - "Xiaobing Tu"
  - "Jinkui Ren"
  - "Xiantao Zhang"
  - "Ziqi Yuan"
  - "Linfeng Zhang"
institutions: [sjtu, fudan, nju, hit, polyu, shanghai-ai-lab, alibaba, tsinghua]
---

# MemForest

**MemForest**（*Efficient Agent Memory Management via EventTree Partitioning and Progressive Merging*，[arXiv:2609.08273](https://arxiv.org/abs/2609.08273)，[项目/代码](https://github.com/Celina-love-sweet/MemForest)）— 详见 [具身智能小站 10 篇盘点（2026-09-09）](../../sources/blogs/wechat_embodied_station_visual_focus_10_papers_2026-09-09.md)。

> 署名核对（2027-01-02）：[arXiv:2609.08273v2 作者元数据](https://arxiv.org/abs/2609.08273v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2609.08273v2 同版本原文署名区](https://arxiv.org/html/2609.08273v2)，核对论文标题；明确匹配的已注册机构：Shanghai Jiao Tong University、Fudan University、Nanjing University、HIT、The Hong Kong Polytechnic University、Shanghai AI Lab、Alibaba Group、Tsinghua University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

长程智能体记忆不能只按语义相似度合并——MemForest 用事件树同时保留时间邻域与全局语义，在压缩率和问答准确率之间做可量化折中。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MemForest | Memory Forest | 本文记忆管理框架 |
| LLM | Large Language Model | 智能体骨干 |
| MST | Maximum Spanning Tree | EventTree 渐进合并 |
| RAG | Retrieval-Augmented Generation | 记忆检索上下文 |

## 工程实践

同成功率比较需控制外部记忆大小；检索问答指标不等于机器人闭环决策可靠。

## 局限与风险

同成功率比较需控制外部记忆大小；检索问答指标不等于机器人闭环决策可靠。

## 为什么重要

- 50% 历史压缩：Mem0 保留 97.1% 性能、检索 1.89×；M3-Agent 保留 99.7%、2.24×
- 70% 压缩时 Mem0 降至 93.3%；低冗余文本记忆仍是短板

## 核心信息

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.08273](https://arxiv.org/abs/2609.08273) |
| **开源** | **已开源** |
| **项目/代码** | [https://github.com/Celina-love-sweet/MemForest](https://github.com/Celina-love-sweet/MemForest) |

## 核心原理

- 50% 历史压缩：Mem0 保留 97.1% 性能、检索 1.89×；M3-Agent 保留 99.7%、2.24×
- 70% 压缩时 Mem0 降至 93.3%；低冗余文本记忆仍是短板
- 锚点引导传播检索保留时间邻域

## 源码运行时序图

官方仓 [https://github.com/Celina-love-sweet/MemForest](https://github.com/Celina-love-sweet/MemForest)（归档见 [memforest.md](../../sources/repos/memforest.md) 若已建）：

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant Repo as 官方仓库
    Dev->>Repo: clone + 依赖安装
    Dev->>Repo: 按 README 训练/推理入口
    Repo-->>Dev: 指标/可视化输出
```

- **最短复现：** 以 README 训练/评测脚本为准。

## 实验与评测

- 指标与设置以原文 PDF / 项目页为准；上文 Highlights 来自公众号归纳 + 项目页摘要。
- 横向对照见 [视觉聚焦与数据效率 10 篇技术地图](../overview/visual-focus-data-efficiency-10-papers-technology-map.md)。

## 与其他工作对比

> 下表只做**定位对照**，不做跨设定横比：本页 Highlights 来自公众号归纳 + 项目页摘要（见参考来源），未逐条核对原文实验表，与下列各页不共享同一评测协议。

| 对照 | 差异读法 |
|------|----------|
| **Mem0 / M3-Agent**（同文被压缩的宿主系统） | 唯一可比的一组：MemForest 不是替换它们，而是**套在它们上面压历史**。50% 压缩下报 Mem0 保留 97.1% 性能 / 检索 1.89× 加速，M3-Agent 保留 99.7% / 2.24×；70% 压缩时 Mem0 掉到 93.3%。读法是「压缩率–准确率曲线」，不是单点胜负 |
| **纯语义相似度合并**（本文要替代的默认做法） | 差别在**合并依据**：只按语义相似度合并会把时间上相邻但语义分散的事件拆散；EventTree 用最大生成树式渐进合并同时保时间邻域与全局语义，检索时靠锚点引导传播把邻域一起带回 |
| [机器人的上下文学习](../concepts/robot-in-context-learning.md) | 该页讲上下文窗口内的少样本适应；MemForest 处理的是**窗口装不下之后**的那一段——两者是同一条「上下文预算」链上的前后段 |
| [具身语义认知地图](../concepts/embodied-semantic-cognitive-map.md) | 具身侧的对照记忆形态：认知地图按**空间**组织并可被导航策略消费，EventTree 按**事件/时间**组织、消费方是 LLM 问答。选型判据是下游要查的是「在哪」还是「发生过什么」 |
| [Model Context Protocol](../concepts/model-context-protocol.md) | 工程侧对照：MCP 解决上下文**怎么接进来**，MemForest 解决接进来的历史**怎么装得下**；不冲突 |

## 结论

**MemForest 的可迁移主张已写入 Highlights；部署前以原文实验设定与开源边界为准。**

1. **真影响：** 见核心原理 bullets。
2. **次要代价：** 预印本/待开源项需独立复现验证。
3. **部署读法：** 已开源 — 先读 README 或项目页再接真机/智能体栈。

## 关联页面

- [视觉聚焦与数据效率 10 篇技术地图](../overview/visual-focus-data-efficiency-10-papers-technology-map.md)
- [模仿学习](../methods/imitation-learning.md)
- [机器人的上下文学习](../concepts/robot-in-context-learning.md) — 同一条上下文预算链的前段
- [具身语义认知地图](../concepts/embodied-semantic-cognitive-map.md) — 按空间组织的对照记忆形态
- [Model Context Protocol](../concepts/model-context-protocol.md) — 上下文接入侧的工程对照
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：对照长程智能体在规划与交互循环中对历史记忆进行压缩、树状分区与检索的上下文管理机制。

## 参考来源

- [memforest_arxiv_2609_08273.md](../../sources/papers/memforest_arxiv_2609_08273.md)
- [具身智能小站 10 篇盘点（2026-09-09）](../../sources/blogs/wechat_embodied_station_visual_focus_10_papers_2026-09-09.md)
- [arXiv:2609.08273](https://arxiv.org/abs/2609.08273)

## 推荐继续阅读

- [原文 PDF](https://arxiv.org/pdf/2609.08273)
- [项目/代码](https://github.com/Celina-love-sweet/MemForest)


## 一手证据核对：表 1–6 与压缩实验

EventTree 分区和渐进合并通过不同压缩比例在 Mem0 和 M3-Agent 评估；中间消融把分区和节点处理拆开。

同成功率比较需控制外部记忆大小；检索问答指标不等于机器人闭环决策可靠。

- [原文核对归档](../../sources/papers/next500-20261212-rank-279.md)。

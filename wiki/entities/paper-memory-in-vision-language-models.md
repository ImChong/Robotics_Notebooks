---
type: entity
status: complete
updated: 2026-12-02
project_id: memory-in-vision-language-models-survey
doi: "10.20944/preprints202607.1539.v3"
venue: Preprints.org
project: https://github.com/Xzcv-hub/Awesome-Memory-in-VLM
tags: [paper, survey, vlm, memory, google, cmu, upenn, duke, usc, unc-chapel-hill, northeastern-us, szu]
original:
  - ../../sources/papers/memory-in-vlm-preprints-202607-1539.md
sources:
  - ../../sources/papers/memory-in-vlm-preprints-202607-1539.md
  - ../../sources/repos/awesome-memory-in-vlm.md
related:
  - ../methods/vla.md
  - ../methods/embodied-agent-benchmarking.md
  - ../concepts/vision-language-feature-fusion.md
  - ../concepts/agent-memory-and-dreaming.md
  - ../concepts/retrieval-augmented-generation.md
summary: "VLM 记忆综述用时间范围、存储位置、记忆内容和记忆操作四轴描述长视频、具身交互及其他应用，并整理评测指标与记忆治理问题。"
---

# 视觉语言模型中的记忆：分类、机制与应用（Memory in Vision-Language Models: Taxonomy, Mechanisms, and Applications）

## 一句话定义

这篇综述沿「记多久、存在哪、存什么、怎么用」四轴拆解视觉语言模型的记忆，并以写入、整理、检索和修订的生命周期比较系统设计；它不是一款新模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 联合处理视觉与语言的模型 |
| VLA | Vision-Language-Action | 用视觉与语言条件来产生动作的策略 |
| VQA | Visual Question Answering | 基于视觉证据回答问题 |
| RAG | Retrieval-Augmented Generation | 获取外部证据并将其用于生成 |
| KV | Key–Value | 注意力键值；可作为推理期间的缓存状态 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Shao-Jun Xia、Yizhuo He、Yuner Zhang、Yifan Jiang、Xiaoyang Chen、Liangxi Liu、Chenwen Luo、Jinbao Wang（v3 署名） |
| 机构 | 杜克大学、谷歌、卡内基梅隆大学、宾夕法尼亚大学、南加州大学、北卡罗来纳大学教堂山分校、美国东北大学、深圳大学 |
| 版本 | Preprints.org v3（2026-09-21），未经同行评审；[DOI](https://doi.org/10.20944/preprints202607.1539.v3) |
| 材料 | 原文公开，配套 GitHub 是文献与基准目录，不是模型实现或统一评测包 |

## 为什么重要

一次前向可容纳更多帧，不表示重启后还能知道在哪见过目标，也不表示动作会服从正确的旧证据。将时间边界与存储介质拆开，可以区分延长输入、在执行中传递状态，以及跨任务保留可复查证据三类问题。

## 核心原理

| 轴 | 论文分类 | 设计时先问 |
|---|---|---|
| 时间范围 | 单次推理（transient）、有界交互内（episodic）、跨会话（persistent） | 到下一次调用、回合或重启时，哪部分信息仍须可用？ |
| 存储位置 | 模型内状态与独立可寻址的外部存储 | 要不要直接定位、编辑和删除一条记录？ |
| 内容 | 原始观测、结构化事件记录、抽象语义知识、潜在表示 | 为动作选取保留原始图像与几何，还是只保留摘要／嵌入？ |
| 操作 | 写入、巩固、检索、更新与遗忘 | 在何时写入、合并或淘汰，如何确认取到的是当前有效证据？ |

四轴用于描述不同设计选择，不表示任意组合都同样有效。潜在表示可以是模型激活，也可以以嵌入形式外存；会话内记忆可以是内部递归状态，也可以是外部事件记录。正文 §3 的八种原型是代表组合，不是唯一许可的组合。

```mermaid
flowchart LR
  O["多模态观测与交互反馈"] --> W["选择证据并写入"]
  W --> S["模型内状态或外部可寻址记录"]
  S --> C["组织、压缩或巩固"]
  C --> S
  S --> R["按问题或当前状态检索"]
  Q["当前任务及输入"] --> R
  R --> U["结合当前输入推理或选动作"]
  U --> F["后续观测与反馈"]
  F --> M["更新、替换或遗忘"]
  M --> S
```

流程仅表示论文图 1、5–6 的概念生命周期；并非统一代码流水线，也不要求每种记忆都含显式检索。

## 评测与证据

表 2 将现有基准分为长视频、图像推理与描述、持续学习、具身智能、多模态 RAG、第一视角视觉、个性化助手及虚拟环境交互八组。表 3 按目标区分任务表现、检索与接地、召回与保持、时间范围、持续学习、生成一致性、具身执行和效率鲁棒性。综述没有在同一输入、预算及协议下重跑比较，因此不提供统一成功率排名。

在机器人实验中，可以固定任务、当前画面和控制接口，比较无历史、正确历史与过时或错误历史三种设置。分别记录证据命中、动作或任务成功以及延时／存储量，避免把「检索到对象」等同于「动作执行成功」。这是从综述整理出的实验建议，不是该文新增的验证结果。

## 结论

先把记忆的生命周期和可查证性定义清楚，再决定用缓存、检索还是混合方案。

- 在规格中写明重启、会话切换及地图换代后哪些状态仍可用。
- 可能影响动作的事件要保留时间戳、来源或原始观测入口，便于回看和覆写。
- 将证据召回正确性、机器人执行可靠性和读写开销分开报告。
- 用对象移动、错误历史及任务切换检验更新与遗忘，避免只用静态回忆题。

## 与其他方法对比

- **长上下文与 KV 缓存：** 适合在一次推理或当前流内复用已有状态，是否跨会话取决于显式持久化与重载，不能只看 token 上限。
- **外部检索与具身状态：** 文档检索能补证据，但机器人还需要动作执行反馈、空间坐标和时间版本；外部数据库本身不保证几何或当前状态正确。
- **与 Agent 的 dreaming：** 后台整理是生命周期中的一种维护操作；这篇综述还覆盖单次推理缓存、视觉潜表示及参数级记忆，定义范围更宽。

## 工程实践

例如，同一机械臂观察到抽屉关闭时，可能需要「下一步打开」或「已经完成收尾」两个动作。保留最近动作及其回执属于回合内事件记录；将可跨班次复用的工作区几何另存为可寻址、可更新的外部地图。对旧记录留存来源与时间，并以新观测验证，不把视觉表示与底层控制接口混成同一层。

## 源码运行时序图

**不适用。** 作者仓库只整理文献、基准链接及图示，没有可运行实现。上图用于解释论文分类和生命周期。

## 局限

综述没有统一消融或训练基准；表中的方法会受到任务目标、观测长度、模型及硬件差异影响。压缩可能丢掉细粒度顺序，检索可能返回过时或不相关证据；跨会话存储还需要明确撤回、删除及隐私策略。

## 关联页面

- [VLA 策略](../methods/vla.md)：看记忆如何在动作决策中参与状态消歧。
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：区分证据检索、决策和执行。
- [视觉语言特征融合](../concepts/vision-language-feature-fusion.md)：区分当前多模态融合与历史表示维护。
- [Agent 记忆与 dreaming](../concepts/agent-memory-and-dreaming.md)：跨会话的写笔记与后台整理。
- [RAG](../concepts/retrieval-augmented-generation.md)：检索机制与证据组织，不等同于全部记忆操作。

## 参考来源

- [预印本 v3 归档](../../sources/papers/memory-in-vlm-preprints-202607-1539.md)
- [作者资料仓库归档](../../sources/repos/awesome-memory-in-vlm.md)

## 推荐继续阅读

- [Preprints.org v3 全文](https://www.preprints.org/manuscript/202607.1539/v3)：图 6 对照组合，表 2–3 对照评测，§5.4 阅读具身实例。
- [Awesome Memory in VLM](https://github.com/Xzcv-hub/Awesome-Memory-in-VLM)：从对应应用目录追到单项工作的一手论文。

---
type: entity
project_id: neuroscience-frontier-ten-questions
title: "神经科学前沿十问（2026）"
tags: [neuroscience, research-agenda, brain-inspired, brain-computer-interface, embodied-ai]
status: draft
updated: 2026-12-29
summary: "2026-09-16 段树民领衔《神经科学通报》发布十项前沿研究议题，分认识脑、保护与修复脑、模拟与扩展脑三个层面。已核验会议日程及现场报道所列十项方向，正式十问原文与专家完整解读待获取。"
original:
  - ../../sources/sites/neuroscience-frontier-ten-questions-2026.md
sources:
  - ../../sources/sites/neuroscience-frontier-ten-questions-2026.md
related:
  - ./paper-bsc-nav.md
  - ./paper-tianjicx-neuromorphic-chip-robots.md
  - ./paper-artificial-body-part-sensory-representation.md
  - ./ebkernel-cog-wm.md
  - ../tasks/teleoperation.md
  - ../methods/robot-navigation-workflow.md
  - ./neural-engineering-ten-open-problems.md
---

# 神经科学前沿十问（2026）｜Ten Frontier Questions in Neuroscience

[大会官方日程](https://www.chdsp.cn/2026/scheduleDetail.html) · [现场报道（文汇报/上观新闻）](https://www.shobserver.com/wx/detail.do?id=1178614) · [现场问题摘述](https://finance.sina.com.cn/tjhz/2026-09-16/doc-inirzmyw2828622.shtml)

> **证据状态：待补原文。** 会议主办方信息验证发布日期与发布人，现场报道交叉核对完整的十项**主题**；未取得团队原始报告、完整十问逐字文本、筛选评分或专家全文，因此本页是议程导航草稿，而非论文全文或验证过的技术成果。

## 一句话定义

2026 年 9 月 16 日在上海科技与期刊前沿学术年会上发布的神经科学研究议程，旨在聚焦脑的基本机制、人类脑健康与智能技术交叉方向，由 Neuroscience Bulletin（《神经科学通报（英文）》）主编段树民领衔。报道介绍候选议题从 15 个方向经多维度筛选及专家论证凝练为十项。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| BCI | Brain–Computer Interface | 脑机接口 |
| SNN | Spiking Neural Network | 脉冲神经网络 |
| AI | Artificial Intelligence | 人工智能 |

## 为什么重要

十问将基础脑科学、医学与智能技术的长期问题放在同一框架下。对于机器人研究，比较有价值的是明确认知机制、神经编码、闭环人机接口、脑启发计算和 AI 研究工具之间的区别；议题发布本身不意味着对应算法已实现、医学问题已解决或某种具身模型获得生物学证明。

## 核心机制：议程形成与十个研究主题

以下是依据上述两篇现场新闻及后续会议综述交叉整理的**概括性主题**，并非发布人的十个完整提问原句。

| 维度 | 序号 | 主题（概述） | 与机器人研究的可能联系（编辑者理解） |
|---|---:|---|---|
| 认识脑 | 1 | 主观意识与神经活动 | 需定义可观测认知指标，不能从任务成功率推断意识 |
| 认识脑 | 2 | 记忆、情感如何编码、巩固、检索与调控 | 自适应记忆、持续学习的启发 |
| 认识脑 | 3 | 睡眠功能与脑健康 | 探索离线学习和信息巩固；算法类比不是机制等同 |
| 认识脑 | 4 | 神经编码及跨脑区的信息整合 | 多模态状态表征、时空信息组织 |
| 认识脑 | 5 | 大脑进化与人类特有的智能能力 | 具身认知和跨本体学习的科学背景 |
| 保护与修复脑 | 6 | 衰老、神经退行性疾病的发病与干预 | 神经康复设备的研究需求；非诊疗建议 |
| 保护与修复脑 | 7 | 精神疾病的生物基础与精准诊疗 | 医学研究议题，不直接映射机器人控制性能 |
| 模拟与扩展脑 | 8 | 脑机接口与人机融合 | 神经信号解码、辅助机器人及反馈闭环 |
| 模拟与扩展脑 | 9 | 脑启发计算与智能 | 神经形态硬件、可解释记忆及低功耗控制 |
| 模拟与扩展脑 | 10 | AI 促进神经科学研究方法创新 | 数据分析、模型假设生成与可复现实验；不能用预测替代因果证据 |

## 工程实践：如何连接已有知识

- [BSC-Nav](./paper-bsc-nav.md) 的空间记忆和查询是第 2、4、9 项的功能性启发实例；并不等价于生物脑结构。
- [TianjicX](./paper-tianjicx-neuromorphic-chip-robots.md) 是不同范式神经网络在异构计算硬件上的机器人任务实例；可观察功耗、延迟与准确率，而不是声称重建真实大脑。
- [人工身体部件的感觉表征](./paper-artificial-body-part-sensory-representation.md) 展示非侵入式装置使用与感知表征研究，对第 8 项人机融合有背景价值；该研究不等同于植入式 BCI 或疗效验证。
- [Cog-WM](./ebkernel-cog-wm.md) 将类脑功能分工引入具身预测、记忆及规划；以模型可测试的行为、效率与泛化指标独立衡量。

这是一份议程导读，不推荐具体临床干预；没有软件仓库、模型权重、训练频率、基准成功率。原始报告未取得，保留草稿。

## 局限与风险

报告全文及逐项专家解读未公开确认，无法核对具体发问措辞、评分权重及后续研究路线。新闻报道的共同来源可能相同，不能将转发次数当成独立证明。2025 年中国科学院学部的脑科学与类脑技术交叉研判是另一项研究，不能替代 2026 年十问。

## 关联页面

- [BSC-Nav](./paper-bsc-nav.md)
- [TianjicX](./paper-tianjicx-neuromorphic-chip-robots.md)
- [人工身体部件的感觉表征](./paper-artificial-body-part-sensory-representation.md)
- [Cog-WM](./ebkernel-cog-wm.md)
- [机器人遥操作](../tasks/teleoperation.md)：第 8 项的工程对照，区分信号解码、意图输入与安全执行闭环。
- [机器人导航工作流](../methods/robot-navigation-workflow.md)：第 4、9 项的工程对照，观察状态表征、记忆和规划之间的接口。
- [神经工程领域十大开放问题（2026）](./neural-engineering-ten-open-problems.md)：2026-12-29 郭亮教授原创战略建议稿（非学界共识），偏神经工程接口与闭环系统，与本议程的基础脑科学视角互补。

## 推荐继续阅读

- [中国科学院学部 2025 年脑科学与类脑技术交叉研判公开摘要](https://academics.casad.cas.cn/zlyj/qyjcyp/202507/t20250726_5077860.html)：独立研究，梳理科学和技术问题；不替代十问原文。
- [BSC-Nav](./paper-bsc-nav.md)：结合可验证的空间记忆、定位和导航评测，区分工程类比与生物机制。

## 参考来源

- [官方日程、现场报道及原文待补记录](../../sources/sites/neuroscience-frontier-ten-questions-2026.md)

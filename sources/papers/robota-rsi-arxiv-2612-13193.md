# Robota-RSI: Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use Agents

- **原文：** [arXiv:2612.13193v1](https://arxiv.org/abs/2612.13193v1) · [HTML 全文](https://arxiv.org/html/2612.13193v1) · [PDF](https://arxiv.org/pdf/2612.13193v1)，2026-12-08 提交。
- **作者与机构：** Yunze Liu、Jing Wang、Jin Cao、Haonan Ge、Wenkun He、Zhuoyang Zhang、Dantong Niu、Yunong Liu、Boyi Li、Zhen Dong、Yuke Zhu、Linxi “Jim” Fan、Song Han、Han Cai；署名机构 NVIDIA。
- **项目：** [作者主页](https://robota-ai.github.io/robota-rsi/) · [技术博客](https://robota-ai.github.io/robota-rsi/blog.html) · [工具文档](https://robota-ai.github.io/robota-rsi/tools.html)。
- **发布状态：** [官方仓库固定提交 7abbcd1](https://github.com/robota-ai/robota/tree/7abbcd1a169019d2d8bac21ebfa2d770c05ec94b) 的 README、CITATION 与媒体资产已公开；Release 清单标注工具可运行实现约两周后发布，当前无可执行源码。
- **核对范围：** PDF v1 正文 §§1–6、附录 A/B、图 1–13、表 1–9；项目官网及代码入口。三区别：框架预训练/技能整合/目标副本后训练，共同成功集成本/整体成功率，仿真/实机演示。
- **通读：** 已完成

| 原文位置 | 核对要点 |
|---|---|
| §2，图 2–6 | 不更新模型权重；共享策略与工具逐步修订，整合复用动作与阶段核验；后训练保留继承库。 |
| §§3–4.2，表 1/2 | Opus 5.5 的 340 次是开发布局；101 对共同成功布局才用于整合前后资源比较。 |
| §§4.3–4.5、附录 A/B | 区分 RoboWild 进度和原生成功、LIBERO 的未见初态和工具调参、跨骨干直接复用和仿真后的两项实机演示。 |

- **对 wiki 的映射：** [Robota-RSI](../../wiki/entities/paper-robota-rsi.md)

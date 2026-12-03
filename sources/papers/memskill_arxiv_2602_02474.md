# MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents

- **原文：** [arXiv v3 正文](https://arxiv.org/html/2602.02474v3) · [PDF](https://arxiv.org/pdf/2602.02474v3)，2026-11-06 修订；arXiv 标注 NeurIPS 2026 接收。
- **作者：** Haozhen Zhang、Quanyu Long、Jianzhu Bao、Tao Feng、Weizhi Zhang、Haodong Yue、Wenya Wang。
- **项目：** [作者项目页](https://viktoraxelsen.github.io/MemSkill/)。
- **核对范围：** 2026-12-03 核对论文正文、方法、各基准与迁移、开销/消融和附录实现及局限。检查官方仓库入口和主要组件，未复跑。
- **通读：** 已完成
- **代码：** [官方仓库](https://github.com/ViktorAxelsen/MemSkill)，固定提交 `f65b797338033f4f9c34822f1810f9c2747e6022`，Apache-2.0。公开 LoCoMo 与 ALFWorld 训练及 LoCoMo、LongMemEval、HotpotQA、ALFWorld 评测入口；模型服务和数据按 README 配置。

## 核心摘录

- §3.2–3.5：每轨迹记忆库保存实例事实，共享技能库保存跨任务过程；控制器按片段和检索记忆选技能，执行器写入，设计器从近期难例修订技能库。失败归因和回滚有别于无条件接受技能改动。
- 表 1：LongMemEval-S 是 LoCoMo 技能的迁移评测；ALFWorld 两组是模拟任务。附录另补长上下文文档迁移对照。
- 表 3：215 与 685 是特定推理设置下的调用数，不能用于估算包括训练、技能演化或评分器在内的总成本。

**对 Wiki 的映射：** [MemSkill](../../wiki/entities/paper-memskill.md)。

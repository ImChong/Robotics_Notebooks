# Vision in the Era of Agents: Toward Recursive Self-Improvement

- **作者：** Dong Chen、Shuai Ge、Yu Fu、Xiangyu Ren、Zhihao Zhang、Hao Wang、Changshuo Wang、Jiayi Ji、Henghui Ding、Shuting He。
- **机构：** 上海财经大学、穆罕默德·本·扎耶德人工智能大学、伦敦大学学院、厦门大学、复旦大学。
- **论文：** https://arxiv.org/abs/2611.41879v1
- **HTML：** https://arxiv.org/html/2611.41879v1
- **PDF：** https://arxiv.org/pdf/2611.41879v1
- **版本：** 2026-11-30，arXiv v1，20 页，CC BY 4.0。
- **项目页：** https://visual-agent-survey.github.io/
- **作者文献仓：** https://github.com/heshuting555/Awesome-Visual-Agent
- **核对范围：** PDF 第 I–VIII 节，含图 1–3、式 (1)–(9)、表 I–VI、开放问题与文末参考文献；HTML 仅展示至第 V 节，不用于代替 PDF 后半部分。
- **通读：** 已完成

## 章节与证据索引

- 第 I–II 节：视觉智能体由一个或多个模型与运行框架组成。图 2–3 以固定流程为 L0，区分任务内工作流改写、固定更新器修改资源、改进更新器并在后轮使用三种变化。
- 第 III 节与表 I：列举主动获取视觉信息、根据反馈修改计划、即时调度工具/技能、修订输出/动作以及监控恢复。关键是反馈让本任务改变做法，不是持久能力更新。
- 第 IV 节与表 II：固定更新器可持续改模型、记忆、技能/工具、调度或数据/任务资源。系统在后续任务、试验或训练轮继续使用这些资源。
- 第 V 节与表 III：以经验选择和训练信号、记忆管理、更新任务与改动生成、评价与验证机制为四种更新器改进对象。固定元改写过程也可产生 L3，只要被修改的更新器组件指导后续更新；并非要求元改写过程也一起变化。
- 第 VI 节与表 IV–VI：依次区分任务能力、资源留存后的获得/保持/迁移、后轮确实由修订更新器带来的改进。多轮平台和单次机制设计题不能用同一指标解释。
- 第 VII–VIII 节：主要难点包括保持与泛化并存、独立评估避免目标投机、长程视觉轨迹中的状态一致性、验证更新器的因果效应，以及分辨系统组件对最终任务的贡献。只报告新更新器出现与分数上涨，不足以排除额外经验和算力的作用。

## 对应材料

- [作者项目页核对](../sites/visual-agent-survey.md)
- [作者文献索引仓核对](../repos/awesome-visual-agent.md)
- [论文详情](../../wiki/entities/paper-vision-era-agents-rsi.md)

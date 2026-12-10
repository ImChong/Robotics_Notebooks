# CoEvoDAgger: A Self-Improving Agentic DAgger Framework for Robot Manipulation

- **类型：** paper
- **机构：** 北京大学、QYRO、加州大学伯克利分校
- **原文：** [arXiv 2612.13474v1](https://arxiv.org/abs/2612.13474v1) · [HTML](https://arxiv.org/html/2612.13474v1) · [PDF](https://arxiv.org/pdf/2612.13474v1)
- **核对范围：** 2612.13474v1，8 页；方法、实验、局限与随文附录，重点见下列对应页。
- **通读：** 已完成

## 核心摘录

1. §III 以可还原探索树试验多个局部修复。学生回接后若停滞或撤销修复则回滚；成功与失败程序形成对照，沉淀可复用技能，学生用兼顾原任务表现的训练方案更新。仿真回滚不等于硬件能撤销接触。 对 wiki 的映射：[详情](../../wiki/entities/paper-coevodagger.md#核心原理)。
2. 表 V 在实体 G2 上只控制右臂，每策略每任务 10 次：抽屉全流程 20% 对共同训练基线 0%，叠碗虽然抓取 50% 对 30%，两者完整稳定叠放都为 0%。分别报阶段与端到端成功，保留留出布局与原任务评测。 对 wiki 的映射：[详情](../../wiki/entities/paper-coevodagger.md#评测)。
3. 未核实作者公开实现，可参考论文方法及实验协议。 对 wiki 的映射：[详情](../../wiki/entities/paper-coevodagger.md#工程实践)。

# ContactForge：共享接触世界模型摊薄灵巧技能学习成本 | ContactForge: Amortizing Dexterous Skill Learning via a Shared Contact-Centric World Model

- **原文：** [arXiv:2612.11705v1](https://arxiv.org/abs/2612.11705v1) · [PDF](https://arxiv.org/pdf/2612.11705v1) · [HTML](https://arxiv.org/html/2612.11705v1)。2026-12-07 提交。
- **作者与机构：** Lifang Liang、Leiyao Cui、Lecheng Ruan、Zihang Zhao；HEC Future Lab。
- **项目：** [主页](https://contactforge.github.io/)；**代码：** [固定提交 cbb8a7a](https://github.com/contactforge/ContactForge/tree/cbb8a7a8920549d9f8eb81d64aa2a0698e521cfd)，Apache-2.0。
- **核对范围：** v1 正文 §§I–V、公式 (1)–(10)、图 1–5 和表 I–II；检查官方 README、训练入口、序列调度及共享 runner。未运行 GPU 训练或真机。
- **通读：** 已完成
- **开放范围：** 官方发布 SHARPA 抓放预处理和训练、联合与增量清单、抓放世界模型检查点；DexHOI 下载需取得访问许可。公开文档未列手内旋转训练配置，不能把抓放发布等同于完整实验复现。

## 证据摘录（转述）

1. §II：手表面顶点到物体表面的最近距离组成连续场；世界模型先处理接触演化，再预测受接触影响的物体运动。对 wiki 的映射：核心原理。
2. §§III–IV-A、表 I：联合训练用 80 条抓放、52 条手内旋转示范；平均 GPU 时长把联合训练总成本除以任务数。对 wiki 的映射：联合评测表。
3. §IV-B、表 II：剩下 20 条抓放和 8 条旋转留作增量学习；先冻结世界模型、只训练 100 次策略迭代，然后两者联合更新。对 wiki 的映射：工程实践和读数限制。

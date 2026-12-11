# Two-Steps Diffusion Policy（arXiv:2510.21991）
- **核对范围：** 已提取并通读 arXiv:2510.21991 PDF 全文（`pdftotext`，62497 字符），核对核心方法、实验设定及开源/代码状态。
- **通读：** 已完成

> 来源归档（paper）

- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2510.21991>
- **PDF：** <https://arxiv.org/pdf/2510.21991>
- **作者：** Clemente, Brunswic, Yang, Zhao, Khalil 等（arXiv 摘要页前 5 位）
- **提交：** 2025-10-24；NeurIPS 2025

- **入库日期：** 2026-11-04
- **线索来源：** [wechat_xinjiqishijue_embodied_algorithm_stack_2026-11-04.md](../blogs/wechat_xinjiqishijue_embodied_algorithm_stack_2026-11-04.md)

## arXiv 摘要要点（人工转述）

摘要称：扩散策略在模仿专家示范上达到 SOTA，但许多推理策略直接从视觉任务迁移而来；针对动作分布低维、结构化的特点定制去噪，可让扩散策略在少至 5 次 NFE 下有效运行；在此基础上提出 genetic denoising，选择分布外风险低的去噪轨迹；方法仅用 2 次 NFE 就解决困难任务且性能提升或持平；在 D4RT / Robomimic 的 14 项操作任务（摘要写 D4RL and Robomimic）上、超过 200 万次评测中持续优于标准扩散策略，最高约 20% 性能提升。

## 全文核对（v1 HTML）

- §1、§2.2–2.4、§3（算法 1、式 4）、§4.1–4.3、§5–7，表 1–3，图 3、图 5，附录 B 与补充材料图 9–11：用于实体页「方法 / 评测 / 与其他工作对比 / 结论」（2026-11-05 补）。表 2 表注称 Robomimic 上 GDP 未超过只调时间表的变体；摘要「14 项任务」与表中 4 + 9 的计数方式未说明。

## 对 wiki 的映射

- [paper-two-steps-diffusion-policy](../../wiki/entities/paper-two-steps-diffusion-policy.md)

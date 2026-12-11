# S²-VLA（状态空间引导的长程操作）（arXiv:2606.27872）
- **核对范围：** 已提取并核对 arXiv:2606.27872 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（paper）

- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2606.27872>
- **PDF：** <https://arxiv.org/pdf/2606.27872>
- **作者：** Xie, Han, Wei, Sun, Li, Zhao 等（arXiv 摘要页）
- **提交：** 2026-06-26；IJCAI 2026（主会）

- **入库日期：** 2026-11-04
- **线索来源：** [wechat_xinjiqishijue_embodied_algorithm_stack_2026-11-04.md](../blogs/wechat_xinjiqishijue_embodied_algorithm_stack_2026-11-04.md)

## arXiv 摘要要点（人工转述）

摘要称：VLA 在长程任务中因累积误差传播而性能显著下降，部分原因是静态特征融合用固定权重组合视觉、语言与动作表示，无法适应任务不同阶段；SSGAA 维护信念状态跟踪任务进展，生成动态门控权重，融合视觉特征（空间感知）、任务意图（高层规划）与时序动作序列（执行一致性）；约 2B 参数，持续优于更大的 7B 级模型，在 LIBERO 与 SimplerEnv 等长程操作基准上达到 SOTA。（IJCAI 2026 收录与页码来自 WebSearch，未在 IJCAI 站点核对。）

## 全文核对（v1 HTML）

- §2.1–2.2、§3.1–3.3、§4.1–4.6、§5，表 1–5，图 3–4：用于实体页「方法 / 评测 / 与其他工作对比 / 结论」（2026-11-05 补）。真机结果（图 3）正文无具体数字；补充材料未核对。

## 对 wiki 的映射

- [paper-s2-vla-state-space-guided](../../wiki/entities/paper-s2-vla-state-space-guided.md)

# MemRSI: Learning Self-Improving Memory Agents via Recursive Policy–Harness Evolution

- **类型：** paper（arXiv 预印本）
- **作者：** Litong Liu、Tianxin Wei 等；前两位同等贡献，Tianxin Wei 是项目负责人。
- **机构：** Meta AI、佐治亚理工学院、伊利诺伊大学厄巴纳-香槟分校、斯坦福大学、新加坡国立大学
- **版本：** arXiv:2611.36706v1，2026-11-26
- **原文：** [版本记录](https://arxiv.org/abs/2611.36706v1) · [全文 PDF](https://arxiv.org/pdf/2611.36706v1)
- **项目页：** [作者主页](https://litong-liu.github.io/MemRSI/) · [已核对的项目页仓库快照](https://github.com/Litong-Liu/MemRSI/tree/f81ca9728a47093dcaee93de60e722ecdaebedaf)
- **核对范围：** PDF 全 28 页，含正文 §1–5、算法 1、图表、参考文献及附录 A–E（实验协议、额外结果、案例、错误分析、提示词摘录）；交叉查看 GitHub 项目页源文件、资源目录及发布入口。
- **通读：** 已完成
- **开放状态（2026-12-04）：** GitHub 固定提交只有静态项目页及图像资源，代码按钮没有配置目标；Hugging Face 链往论文条目而非权重或数据仓。未验证作者公开训练源码、权重或训练轨迹；项目网页源码不能用于复现训练。

## 核心证据

1. **分开写入和回答（§3.1–3.2，图 2）。** 管理器按会话提交事务，确定性执行器维护当前状态、历史和证据记录。初始策略在同一历史状态的副本上比较候选写入；回答链用于反馈，不给管理器看监督问题。→ 对 wiki 的映射：[MemRSI](../../wiki/entities/paper-memrsi.md)、[GRPO](../../wiki/methods/grpo.md)。
2. **改的是学习反馈，而不是自由改写评估器（§3.3–4.4，算法 1，图 7）。** 管理器用带来源的失败日志提议改动；从保留检查点继续训练，只有在固定读出协议下得分改善才同时接纳策略与框架。→ 对 wiki 的映射：[智能体 Harness](../../wiki/methods/robot-agent-harness.md)。
3. **区分系统收益与递归环收益（表 1、2、6、7）。** 77.5 对 68.9 是三项基准的整套系统比较；85.62 到 88.03 是 Mem-Gallery 9B 的阶段收益。迁移中递归阶段只比 SC-GRPO 改善 5/7 个设置，不能把相对未训练环境的优势归因于递归环。→ 对 wiki 的映射：[MemRSI 评测](../../wiki/entities/paper-memrsi.md#实验与评测)。

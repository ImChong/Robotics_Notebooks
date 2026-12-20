# Muse Glimmer 1.5：原始材料 / Official Model Sources

- **原文：** [Meta Research 发布博客](https://research.meta.ai/blog/muse-glimmer-1-5)（2026-12-18） · [8 页评测方法](https://research.meta.ai/static/muse-glimmer-1-5-evaluation-methodology) · [官方模型合集](https://huggingface.co/collections/meta-models/muse-glimmer-15)
- **核对范围：** 发布博客正文、对比和吞吐表；评测方法全部 8 页；合集八张模型卡的共用全文与各版本差异；官方入门指南、使用政策。
- **通读：** 已完成
- [主模型卡](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)含架构、量化、评测、预期用途和限制；[入门指南](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md)列实际制品大小、平台和上游集成状态；[使用政策](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)另列部署适用范围。
- **评分口径：** 公开榜单、内部评估和对照提供商数字并存；Video-MME v2 使用 2 FPS 抽帧与时间戳字幕、无音轨，报告逐题正确率而非官方题组聚合。ALE v1.1 是专业工作交付评测，排除一项必须使用 Isaac Lab GPU 的 Windows 任务，不是真机操作结果。
- **复现边界：** 读的是公开文本和发布表，不是完整训练集、权重推理或原始评测轨迹。合集的不同量化、草稿和导出不拆成假独立项目。

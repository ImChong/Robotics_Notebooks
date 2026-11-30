# Innata-0 Technical Report · 原文与发布归档

- **作者/机构：** Innata Team，北京智源人工智能研究院（BAAI）
- **报告：** arXiv:2611.30254v1；[摘要](https://arxiv.org/abs/2611.30254v1) · [HTML](https://arxiv.org/html/2611.30254v1) · [PDF](https://arxiv.org/pdf/2611.30254v1)
- **官方链接：** [项目](https://baai-eai.github.io/innata-0/) · [推理源码固定快照](https://github.com/baai-eai/innata-framework-inference/tree/55f4364ef2292a3604d507b8b063d7438a2d2c3c) · [权重集合](https://huggingface.co/collections/BAAI/innata-0)
- **核对范围：** 报告正文的数据、三塔模型、智能体、分项评估和局限，以及附录的接口和工程说明；推理 README 与 smoke test 静态核对。
- **通读：** 已完成

报告表 6、8、10 的指标依次是视频预测复合分、仿真 RoboCasa365 成功率、UniVTAC 等权任务成功率，不横向混用。后续 OriginalCmd 检查点另有评测协议，不能当作表 8 的 Agent+WAM 复现。推理仓提供实代码和四类 smoke case，不包含训练循环，也不能替代报告所描述的完整真机智能体系统。

- **Wiki：** [Innata-0](../../wiki/entities/paper-innata-0.md)

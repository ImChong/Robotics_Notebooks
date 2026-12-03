# NavBrain-VLN 官方技术报告归档

- **原文：** [星源智发布的 Navbrain_V3.pdf](https://xyz-eai.com/static/file/Navbrain_V3.pdf)；[公司技术发布](https://xyz-eai.com/news/news-72.html)；[Jiawei He 的论文目录](https://jiaweihe.com/index.html)。
- **正式标题：** NavBrain-VLN: A Self-Evolving Learning and Collaborative System for Vision-Language Navigation。
- **署名：** Navbrain Team，XYZ Embodied AI（星源智）；作者目录称团队由 Jiawei He 领衔。2026 年技术报告，官网发布稿日期为 2026-12-02；不是已核实的期刊或会议论文。V3 是文件名标记。
- **核对范围：** PDF 31 页，正文 §1–8、表 1–11 及附录 A–B。复核训练、控制接口、数据切分、请求成本、失败样例与真机协议。
- **通读：** 已完成
- **PDF SHA-256：** `266b3be67f10a7d98c3ff6ccd4a98277d9d2d6bd4247bc2de2749afaadd8977a`。
- **开源状态：** 官网称代码与数据拟发布；截至 2026-12-03 未核实官方下载、模型权重或可执行的控制器源码。附录列出的提示词不等于实现发布。

## 关键复核

- **表 1、4：** 970,209 是重采样前的指令条件决策样本数，不是轨迹数。报告称训练场景与 R2R-CE、RxR-CE 留出验证场景不重合。
- **表 6–8：** 协同只在 Habitat 仿真验证；Astra high 的 2.01 次 API 请求是另一个 100 回合画像的均值，不等于 22% 的导航决策求助率。
- **表 9、11：** 表 9 比完整训练轨迹，均匀训练是 75.8%；表 11 固定第二阶段检查点和 20 个周期，均匀 RL 是 76.3%。两种均匀基线不能混用。
- **表 10、附录 A：** D1 Edu 各模型各跑 30 次；NavBrain-VLN 为 26/30，使用单前视和本机固定模型，全程不调用外部通用模型。四个简单/中等任务 20/20，两个更难任务为 2/5、4/5。

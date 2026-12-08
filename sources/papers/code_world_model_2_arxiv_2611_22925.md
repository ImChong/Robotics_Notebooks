# Code World Model 2.0: Towards Infinite Controllable Video Generation

- **类型：** paper / arXiv 预印本
- **版本：** arXiv:2611.22925v2（2026-11-18）
- **作者：** Ruoyu Wang、Hao Zhong、Yanming Yang、Jiahao Tian、Lin Liu、Biao Gong、Guoshan Lu、Yiding Tian、Chunhua Shen、Zhenzhong Lan、Chi Zhang
- **机构：** 蚂蚁集团 Inclusion AI、西湖大学、浙江大学
- **原文：** https://arxiv.org/abs/2611.22925v2
- **HTML：** https://arxiv.org/html/2611.22925v2
- **PDF：** https://arxiv.org/pdf/2611.22925v2
- **论文许可：** CC BY-NC-SA 4.0（与代码及权重许可分别核对）
- **范围：** 以 v2 全文为来源，包括 §§1–7。数据与代理见 §3，双向创作及因果训练见 §4，流水线见 §5，评测与定性对照见 §6。代码、权重和部署细节分别见 [仓库](../repos/inclusionai-codeworldmodel.md)、[模型卡](../models/invoker-render-1-0.md)。
- **通读：** 已完成
- **Wiki 映射：** [Code World Model 2.0 / Invoker-Render](../../wiki/entities/code-world-model-2-invoker-render.md)

## 核对记录

- §3：约 200 小时不同来源的配对素材，所报时数不重复计入重叠窗口或多种代理版本。
- §§4–5：双向创作与四步因果生成是不同模式；有界历史缓存限制推理开销，不保证长期记忆。8 GPU、1344×768 下，930 ms/chunk 与 18.0 FPS 是稳态吞吐口径。
- §6：表 2 的 Overall Elo 为 1232.0；140 条留出序列为 6.58–20 秒。约 5 分钟对照图与 30 分钟赛车视频属于不同的长时定性证据。
- §7：跨场景重访、流中粒度切换和闭环接入交互状态引擎仍是开放方向。未执行推理、训练或机器人实验。

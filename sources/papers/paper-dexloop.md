# DexLoop: A Scalable, Generalizable, Asynchronous Learning System for Real-World Robot Post-Training

- **原文：** [作者发布](https://arxiv.org/abs/2612.29272v1) · [PDF](https://arxiv.org/pdf/2612.29272v1) · [项目主页](https://dexmal.github.io/dexloop/)。
- **核对范围：** arXiv v1。23 页，正文 §1–6、附录 A–D、图 1–6 和表 1–14，并查看主要图表的页面渲染。
- **通读：** 已完成
- **复现边界：** 自主成功率指后训练评测，不等于采数无需操作员；1–16 台并发和故障注入连续训练也不等于安全失效率认证。 未运行外部代码或模型。

- **正文核对补记：** 表 3 的 16 项是 Table30 V2 的 10 项加团队自设的 6 项，并非两个互斥集合。通常每任务以单次训练所得冻结策略做 20 次无人工干预的真机回合，人工辅助、停机、超时计失败。表 7 的 16 客户端条件中，推理 GPU 由 5 减为 1 后训练吞吐 97.06→131.95 样本/秒，但客户端端到端中位延迟 0.229→1.807 秒：可训练得更快、控制响应却更慢。

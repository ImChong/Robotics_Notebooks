# ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments

- **原文：** [作者发布](https://arxiv.org/abs/2612.28817v1) · [PDF](https://arxiv.org/pdf/2612.28817v1)。
- **核对范围：** arXiv v1。35 页，正文 §1–5、附录 A–G、图 1–12 的说明和标注、表 1–12；未逐像素复查原图，也未打开引用论文。
- **通读：** 已完成
- **复现边界：** 附录 G 的 48/48 是固定起点、读取特权状态的原生回放验证，不是自主低层策略成绩，更不是真机值。 未运行外部代码或模型。
- [固定版本的源码入口](https://github.com/Tulirous/ARC-AGI-3D/blob/861461ad92267757aee440f98acb6379665ed3b7/scripts/evaluate.py)（静态核对，未执行）

- **正文核对补记：** 附录 G 的 48/48 为固定种子、用特权状态规划、按 50 Hz 开环重放的仿真实例可行性结果。31/44 条刚体路线至少一次被物理稳定性检查拦下过早成功；原来四个洗衣任务虽通过任务检查，仍有 14/16 件织物网格翻转，修正后 0/16。附录 A.5 中，19 次成功处理突发事件的试验仍有 16 次没完成原任务。

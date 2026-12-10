# Fully On-Board: Real-Time Multimodal VLA Navigation on Embedded Hardware

- **类型：** paper
- **作者或维护者：** Peter Böhm、Saimunur Rahman、Abdelwahed Khamis、Sagun Man Singh Shrestha、Chris McCool、Peyman Moghadam
- **机构：** 澳大利亚联邦科学与工业研究组织机器人团队
- **核对范围：** arXiv v1，9 页，正文 §§I–VIII，表 III–VI、图 4、6–9
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2612.12066v1) · [PDF](https://arxiv.org/pdf/2612.12066v1) · [HTML](https://arxiv.org/html/2612.12066v1)

## 核心摘录

1. GemNav 将路点与停止判断读为离散动作符号；单次前向方案并行读取对应位置的分布，再软解码为连续路点。导出时分组件配置精度，给敏感视觉算子保留 FP32 计算；缓存历史和目标视觉特征，每个 tick 只编码当前一帧，但历史仍增加 prefill 长度。 对 wiki 的映射：[详情](../../wiki/entities/paper-fully-on-board.md#核心原理)。
2. §VI 中暖机基准 Thor 261 ms、Orin 398 ms；日志真机图像回放为 295/448 ms，冷启动首 tick 含加载为 1,011/2,161 ms。Spot 在约 41 米离线场地两种设备各 3/3，ANYmal 合计 5/6；样本很小，不能外推为安全保证。 对 wiki 的映射：[详情](../../wiki/entities/paper-fully-on-board.md#评测)。
3. 图 9 的 962 ms 是 Thor 上自回归工作点；图注说明 AR 行使用 AR 训练检查点（单次读出检查点没有 AR 路径）。不要把图 9 称为只切换同一权重的解码器。表 III 中 15 个留出样本对 PyTorch 参考的 ADE 约 0.007–0.008 m。INT4 将进程峰值内存降约 30%，但实验延迟增 42–138%，仅图像目标模式失败；不能用 pose 目标的低终点误差替代视觉导航验证。 对 wiki 的映射：[详情](../../wiki/entities/paper-fully-on-board.md#对比与消融)。

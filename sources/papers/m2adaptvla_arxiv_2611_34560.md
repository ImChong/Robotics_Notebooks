# M²AdaptVLA: Multimodal Memory-Augmented Vision-Language-Action Model with Predictive Test-Time Adaptation

- **作者：** Liufan Tan、Tong Wang、Yuehao Yin、Jian Chen、Yihang Yin、Ying Qu、Wenyu Li、Ruyi Gan、Hao Wang
- **机构：** 自变量机器人、重庆大学、中国科学技术大学、爱丁堡大学
- **版本：** arXiv:2611.34560v1，2026-11-25，预印本
- **原文：** [摘要](https://arxiv.org/abs/2611.34560) · [HTML](https://arxiv.org/html/2611.34560v1) · [PDF](https://arxiv.org/pdf/2611.34560v1)
- **项目：** [作者项目、补充演示及开放状态](../sites/m2adaptvla-project.md)
- **核对范围：** 主文 §1–5、全部图表及附录 A–D，分别核对记忆读写时序、训练截断和重放、力矩样本屏蔽、适配耗时与试验协议。未运行训练或真机。
- **通读：** 已完成

- §3 与附录 A–B：当前决策读前一状态的视觉 FIFO，当前帧更新快权重并融合后仅写一次，供下次读取。快权重历史与显式历史条目是不同状态；滚动淘汰不保证可恢复旧画面。
- 表 1：八任务全流程算术均分 82.71%，最高对照 π-Mem 为 51.25%。主对照每任务通常 20 次，只有 Open Safe 30 次；表 2 的 60 次分阶段消融不是全流程分数。
- §3.3 与附录 C：动作及未来腕部六轴受力共同去噪，在线仅重放末步，以对齐且有效的传感测量做自监督损失。LoRA 更新与视觉快权重更新相互独立。
- 表 4、7、8：改变接触几何后，仅更新前四层比更新全 24 层更快且在这两类实验更优；159.5 ms 是单 RTX 5090 的服务器端平均更新耗时，不含控制链总延迟。

- **Wiki：** [M²AdaptVLA](../../wiki/entities/paper-m2adaptvla.md)

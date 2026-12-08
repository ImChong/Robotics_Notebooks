# A Simple World Action Model｜作者原文

- **作者与机构：** Haodong Li、Shaoteng Liu、Wei Huang、Tianyu Wang、Chongjian Ge、Shuai Yang、Chenzhi Liu、Zanyi Wang、Xi Chen、Xiaojuan Qi、Yukang Chen、Zhe Lin、Manmohan Chandraker；UC San Diego、Adobe。
- **版本：** arXiv:2612.07966v1，2026-12-04 提交。
- **链接：** <https://arxiv.org/abs/2612.07966v1> · [PDF](https://arxiv.org/pdf/2612.07966v1) · [项目页](https://haodong2000.github.io/FAR/)。
- **核对范围：** v1 全文的方法、目标函数、仿真设置、传送带实机实验、加速与消融、结论和参考来源；对照项目页与发布源码。
- **通读：** 已完成
- **代码：** [ASimpleWAM 中的 FAR/](https://github.com/adobe-research/ASimpleWAM/tree/b8e56f59ed49cf2e793535f7cb925e872d516eae/FAR)；[模型](https://huggingface.co/haodongli/FAR)，不是同仓另一篇 L1FT。
- **Wiki：** [FAR](../../wiki/entities/paper-a-simple-world-action-model.md)。

LIBERO 最佳平均 98.50% 为 I-JEPA-H；RoboTwin 2.0 93.00% 为 DINOv3-H+。LIBERO Long 96.00% 低于表中 LaWAM 与 Cosmos Policy 的 98.00%。真机传送带评测使用各方法自己的 RoboTwin 检查点并以 50 条示范微调，在每速每方法 20 次评估中，6 cm/s 的 FAR 检查点取得 12/20，FastWAM 和 π₀.₅ 为 0/20。最小 P50 约 5.7 ms 来自 H100 加速运行且排除 I/O，不是实机传感到马达闭环时延。

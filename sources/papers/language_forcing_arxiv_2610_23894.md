# Language-Forcing: Advancing Humanoid Loco-Manipulation via Semantic Alignment of Whole-Body World Action Models

- **作者：** Yanjun Li、Jiarui Ye、Weiyu Guo、Zixiao He、Kangjie Ye、Dihan Wang、Yishuo Cheng、Zishang Xiang、Mingju Gao、Hao Tang。
- **机构：** 北京大学（Peking University）。
- **版本与提交日期：** arXiv:2610.23894v1，2026-09-28（UTC；以 arXiv 提交记录为准）。
- **原文：** [arXiv](https://arxiv.org/abs/2610.23894v1) · [PDF](https://arxiv.org/pdf/2610.23894v1) · [HTML](https://arxiv.org/html/2610.23894v1)。
- **核对范围：** v1 正文 §§1–5、图 1–5、表 1–4；附录 A 的训练、接口与部署、表 5–10，附录 B 的提示构造及部件/状态描述，附录 C 的七项任务成功与失败样例（图 6–12）。
- **通读：** 已完成
- **项目链接核查：** [作者项目页记录](../sites/language_forcing.md)。
- **对 wiki 的映射：** [Language-Forcing](../../wiki/entities/paper-language-forcing.md)。

## 原文核对索引

- §§3.1–3.3 与附录 A.4–A.6：用真实时间窗两端的图像让冻结教师描述进度并推测可能的后续；预测段不是实测未来标签。文本目标缓存和任务指令条件是两条不同路径。
- §§4.1–4.3 与附录 A.1–A.3：同一 35D 适配器和 SONIC 评测后端；区分回放种子、单次训练种子，以及同模型与跨架构对照。
- §4.4 与附录 A.7–A.8：真机为仿真初始化后继续训练，不是零样本迁移。91 ms 是单次策略输入到动作块的延迟，不是 50 Hz 参考命令或伺服周期。
- 附录 B–C：教师措辞中的后续转移带有不确定性；选出的闭环失败片段说明失效样例，不估计各失败类型频率。

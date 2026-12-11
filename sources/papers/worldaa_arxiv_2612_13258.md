# WorldAA: A Unified Framework for World Model Evaluation and Capability Analysis

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.13258v1) · [HTML](https://arxiv.org/html/2612.13258v1) · [PDF](https://arxiv.org/pdf/2612.13258v1)。
- **作者与机构：** Junshu Pan、Zhixiang Zhou、Xingyu Hu、Wenhan Wang 等；MassLab@SII、上海创智学院、香港大学。
- **官方入口：** [主页](https://worldaa.sii.sh.cn/) · [WorldAAKit 仓库](https://github.com/MassLab-SII/WorldAAKit)。
- **核对范围：** 通读 arXiv v1 正文 §§1–6、附录 A–G、图注和结果/覆盖/权重表。核对原文口径，不代表复现评测。
- **通读：** 已完成

§3 和附录 F 区分离线预测、交互 rollout 与后续评分；附录 F.4 的机器人评测标注 official_comparable: false。§4.1 和附录 E 说明任务覆盖如何进入指数。§4.3 表 8 将 CALVIN 首步和五步成绩分开，图 13 进一步显示逐阶段条件保持率。不同子集、版本和评审器仍需分开。

## 附录核对记录

- **A–C：** 四张主表保留各基准的原始量纲。缺测、不适用与测得零分分开；三种 Cosmos 3 配置是本轮覆盖 24 项的唯一模型家族。WBench 中 LingBot-World 2.0 和 Matrix-Game 3.5 的交互分只覆盖导航，不等价于全部编辑任务。
- **D–E：** 分离物理理解与物理生成；能力组仅在指定指标齐备时合成。C8 不含 CALVIN；按原表复算 OpenWAM-α 的 C8：`(2×95.90+8×47.04+7×9.80)/17=37.45`（四舍五入）。这只是核对公式示例，不是重跑模型。全榜单的四类任务各占 25%，类内权重依据文中引文及时间口径。
- **F–G：** 协议固定动作坐标和控制语义，阶段缓存按选例、预测和评分参数分别失效。例如 LIBERO 末端增量协议为 20 Hz，CALVIN 相对 TCP 协议为 30 Hz。比较 T4 时要记录微调与零样本区别、观测权限、子集和外部引用；例如 LIBERO 部分模型有仿真深度查询，且 Astra 与 Fable 只评 400 回合。STEVO 评审更换、Physics-IQ 提示词差异和被拒绝视频样本的处理也须保留。

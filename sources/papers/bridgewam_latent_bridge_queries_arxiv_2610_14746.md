# BridgeWAM（arXiv:2610.14746）

> 来源归档（paper）

- **标题：** BridgeWAM: Bridging Video and Action Experts via Latent Bridge Queries
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.14746>
- **PDF：** <https://arxiv.org/pdf/2610.14746>
- **代码：** <https://github.com/jxfang04/BridgeWAM-code>
- **入库日期：** 2026-10-14
- **线索来源：** [机器人动作为什么总在换块时卡顿？｜附代码与项目入口](../blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md)（具身智能小站，2026-10-14）
- **一句话说明：** 用潜在桥接查询汇聚视觉、语言与本体信息，动作专家按需读取，避免视频与动作专家逐层密集耦合。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-14）：仓库可达。

## 核心摘录（公众号转述，未核验原文表格）

- 视频专家与动作专家密集耦合代价高；只传递动作所需信息更省。
- latent bridge queries；含泛化与延迟分析。轻量动作头不代表整体轻量。
- 指标：以原文为准。

## 对 wiki 的映射

- [paper-bridgewam-latent-bridge-queries](../../wiki/entities/paper-bridgewam-latent-bridge-queries.md)
- [流式动作块与世界模型记忆：具身智能小站 10-14 期 41 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-14-41-papers-technology-map.md)

## 版本化原文复核

- **固定原文：** <https://arxiv.org/pdf/2610.14746v1>
- **核对范围：** BoE 与 LBQ 机制、表 1–5、真实数据局限和附录聚合脚注。
- **通读：** 已完成

表 4 中 BridgeWAM 的 LIBERO／零样本 LIBERO-Plus 为 98.25%／72.24%，冻结视频 DiT 变体为 85.50%／25.48%；表 5 中 24 个 LBQ 对照为 97.50%／72.63%，64 个为 97.80%／62.98%，说明桥接 token 并非越多越好。

**边界：** 作者报告复杂长时真机任务拟合困难，且保留 Fast-WAM 底层的一些不稳定性；零样本 LIBERO-Plus 指在扰动模拟基准上评测，不是跨真机任务证明。

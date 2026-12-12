# WorldBridge（arXiv:2610.40748）

- **原文版本：** [arXiv:2610.40748v2 PDF](https://arxiv.org/pdf/2610.40748v2)
- **核对范围：** 26 页原文；重点 数据与模型、RoboTwin 消融表 2、真机任务配置及表 8 延迟分解。
- **通读：** 已完成

**复核要点：** 表 2 固定域内数据，增加 550 个域外视频而不增加域外动作标签使 OOD 成功率 25.07%→55.90%；再加每任务 1 条动作示范达到 70.70%。

> 来源归档（paper）

- **标题：** WorldBridge: Bridging Video and Action for Task Generalization in World Action Models
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.40748>
- **PDF：** <https://arxiv.org/pdf/2610.40748>
- **项目页：** <https://worldbridge-jd.github.io/>
- **入库日期：** 2026-11-03
- **线索来源：** [机器人不仅要完成任务，还要知道哪里出了错](../blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)（具身智能小站，2026-11-03）
- **一句话说明：** WorldBridge 分开建模视频和动作专家，用结构化注意力连接二者。

## 开源状态

- **项目页未列 GitHub**（步骤 2.5 核查，2026-11-03）：项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。

## 核心摘录（公众号转述，未核验原文表格）

- 新任务视频如何转成可执行动作。其迁移实验区分仅增加任务视频与再增加少量动作标签，避免混淆监督条件。
- WorldBridge 分开建模视频和动作专家，用结构化注意力连接二者。
- 指标：公众号转述：其迁移实验区分仅增加任务视频与再增加少量动作标签，避免混淆监督条件。

## 对 wiki 的映射

- [paper-worldbridge](../../wiki/entities/paper-worldbridge.md)
- [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-03-49-papers-technology-map.md)

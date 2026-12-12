# MobiAgent（arXiv:2610.03476）

> 来源归档（paper）

- **标题：** MobiAgent: Dual-Loop Recursive Policy Self-Improvement for Long-Horizon Mobile Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.03476>
- **PDF：** <https://arxiv.org/pdf/2610.03476>
- **项目页：** <https://kaiknower.github.io/mobiagent>
- **代码：** <https://github.com/kaiknower/MobiAgent>
- **入库日期：** 2026-10-14
- **线索来源：** [机器人越熟练，采集数据越要盯住失败｜附代码与项目入口](../blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)（具身智能小站，2026-10-13）
- **一句话说明：** 内循环动态组合技能并视觉反思，外循环整理部署轨迹与更新技能库。

## 开源状态

- **部分开源**（步骤 2.5 核查，2026-10-14）：仓库可达；公众号称模型下载有访问条件。

## 核心摘录（公众号转述，未核验原文表格）

- 长程移动操作需要执行反思与离线学习双循环。
- 仿真与实体平台。
- 指标：以原文为准。

## 对 wiki 的映射

- [paper-mobiagent-dual-loop-self-improvement](../../wiki/entities/paper-mobiagent-dual-loop-self-improvement.md)
- [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-13-34-papers-technology-map.md)

## 官方原文核对

- **固定原文：** <https://arxiv.org/pdf/2610.03476v1>
- **核对范围：** §3–5 的内外循环和局限、表 1–2、附录执行错误分析。
- **通读：** 已完成

表 1 RoboCasa 从 7.50% 到峰值 27.50%，末轮 26.25% 并非单调；四个 BEHAVIOR-1K 任务平均 65.0% 对 42.5%，另在 Astribot S1 报告两轮更新 32.5%→57.5%。

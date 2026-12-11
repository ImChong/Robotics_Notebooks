# HWM-0｜地平线官方项目页

- **机构：** 地平线（Horizon Robotics）World Model Team
- **标题：** HWM-0: Scaling Robot Learning through Unified World Modeling
- **原文：** <https://horizonrobotics.github.io/HWM/>
- **核对范围：** 2026-12-09 读取项目页正文、三阶段架构与图表数据（页面的 `assets/js/content.js?v=6c8660e970`）、示例说明和公开资源入口。Technical Report 标为 Coming soon，图表数据的 `reportUrl` 为空；未获取技术报告全文或独立复现实验。
- **通读：** 未完成
- **入库日期：** 2026-12-09

## 后续出版记录

2026-12-12：已核对 34 页官方报告预览。本文保留 12-09 首次发布时的项目页记录；最新原文与评测口径见 [技术报告归档](../papers/hwm-0-technical-report.md)，公开评测源码见 [仓库快照](../repos/horizonrobotics-hwm.md)。

## 已公开的技术材料（12-09 快照）

- 具身理解、纯视频预训练与视频–动作联合训练分三段；项目页中期语料统计为 10 万小时以上、560 万以上回合，覆盖人类视频、机器人及模拟交互。数据统计不等于已发布数据集。
- 架构图显示语言视觉条件同时流向视频与动作专家。动作在选定层读取视频 K/V，视频不反读动作 token；动作不需等待 RGB 解码。未核实训练实现。
- 项目页 RoboDojo Sim 五类平均 SR 40.89%，不是 HF Preview 权重的可复现分数。真机 60 回合灵巧任务的进度得分与完整成功率分别为 84.5% 和 65.0%；另一个八任务实验为 75.75% 和 35.0%。均为团队项目页报告，不是合并统计。
- 人视频扩展实验固定机器人数据。部分开环与闭环端点改善，但不同任务的闭环曲线并非都单调；不要把开环 MSE 当真机成功率。

## 关联
- [HWM-0 项目节点](../../wiki/entities/hwm-0.md)
- [官方仓库快照](../repos/horizonrobotics-hwm.md)
- [RoboDojo Preview 模型资产](../models/hwm-0-preview-robodojo.md)

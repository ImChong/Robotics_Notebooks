# Geometric Abstraction for Agentic Policies（arXiv:2611.05058）

> 来源归档（paper）

- **标题：** Do Agentic Policies Need to Look at Every Step? Geometric Abstraction for Reasoning and Action
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2611.05058>
- **PDF：** <https://arxiv.org/pdf/2611.05058>
- **项目页：** <https://geometric-abstraction.github.io/>
- **代码：** <https://github.com/Spectraorder/geometric-abstraction>
- **入库日期：** 2026-11-05
- **线索来源：** [人能稳稳提起的罐子，换一双机器手怎么提？](../blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md)（具身智能小站，2026-11-05）
- **一句话说明：** 机械臂套环时，每一步都能把环孔与杆的偏差写成文字。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-11-05）：仓库可达（git ls-remote）。项目页 HTTP 200。

## 核心摘录（公众号转述，未核验原文表格）

- 把抓取进度写成模型能读的几何量。作者用标定过的深度相机更新这些几何量，让语言模型按需要再看图，并在仿真里对比逐步看图的操作策略。
- 机械臂套环时，每一步都能把环孔与杆的偏差写成文字。
- 指标：公众号转述：作者用标定过的深度相机更新这些几何量，让语言模型按需要再看图，并在仿真里对比逐步看图的操作策略。

## 对 wiki 的映射

- [paper-geometric-abstraction-for-agentic-policies](../../wiki/entities/paper-geometric-abstraction-for-agentic-policies.md)
- [接触丰富的手物重定向、分项泛化评测与手持夹爪示范：具身智能小站 11-05 期 43 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-05-43-papers-technology-map.md)

## 官方原文核对

- **固定原文：** <https://arxiv.org/pdf/2611.05058v1>
- **核对范围：** §3–6 的几何接口及局限、图 7 与附录 A 的留出评估。
- **通读：** 已完成

表 2 将策略获取与在线执行分开报告；几何输入在 Bridge-tower 在线结果为 28/50 对 12/50，但记录 token 为 129.5k 对 112.5k，不能说所有任务均节省 token。

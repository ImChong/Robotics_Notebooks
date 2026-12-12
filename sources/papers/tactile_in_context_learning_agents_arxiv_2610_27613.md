# Tactile In-Context Learning Agents（arXiv:2610.27613）

> 来源归档（paper）

- **标题：** Embodied Task Agents Can Perform Fine Manipulation through Tactile In-Context Learning
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.27613>
- **PDF：** <https://arxiv.org/pdf/2610.27613>
- **项目页：** <https://no-518.github.io/tactile-eta/>
- **代码：** <https://github.com/No-518/Tactile-ETA>
- **入库日期：** 2026-10-31
- **线索来源：** [一张照片变成仿真场景，机器人真能用吗？｜附代码与项目入口](../blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)（具身智能小站，2026-10-31）
- **一句话说明：** Tactile-ETA把动作与视觉、触觉片段对齐，作为冻结智能体的上下文经验；仿真和真机比较支持触觉信息增益，尚不是运动段内的高速触觉闭环。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-31）：仓库可达（git ls-remote）。项目页 HTTP 200。

## 历史摘录（二手线索；原文核对见下）

- 不调参数，也能读懂触觉示范。
- Tactile-ETA把动作与视觉、触觉片段对齐，作为冻结智能体的上下文经验；仿真和真机比较支持触觉信息增益，尚不是运动段内的高速触觉闭环。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-tactile-in-context-learning-agents](../../wiki/entities/paper-tactile-in-context-learning-agents.md)
- [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-31-50-papers-technology-map.md)

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2610.27613v1>
- **核对范围：** 24 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

表 1 每种条件每个任务 100 次仿真试验；固定当前观测和两个示范，仅将示范加上触觉，平均 15.75%→24.00%，Lift Can 单项由 3% 降至 2%。

研究只覆盖可用 API 和推理预算下的模型；策略在运动片段之间利用触觉，并未验证片段内的高速接触闭环。

静态源码复核：[`e7e5efbd`](https://github.com/No-518/Tactile-ETA/tree/e7e5efbd42d3be7532ff5eb940a3cb015c2f7818)。核对 README 的 `run.py` 入口与 `univtac_operation_mcp_server.py` 定义的 Pull Out Key 操作接口，不等同于运行或验证论文结果。

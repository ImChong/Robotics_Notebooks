# WayTrace 官方项目主页 / WayTrace Official Project Page

- **项目：** WayTrace: A Map-to-Language-to-Trace Hierarchy for Embodied Urban Navigation。
- **主页：** <https://way-trace.github.io/>。
- **一手论文：** <https://arxiv.org/html/2611.05129v1>。
- **核查日期：** 2026-12-20；替代 2026-11-07 网页不可读的记录。
- **核对范围：** 读完官方项目页正文、任务章节、方法图、评测表和演示说明；核对 [资源按钮配置](https://way-trace.github.io/assets/site.js)、[单次决策数据](https://way-trace.github.io/assets/decision/decision.json) 和网页对该数据的展示。未逐帧复看四段录像；网页既不是完整轨迹数据集，也不是模型实现。
- **通读：** 已完成
- **资源状态：** Code、Dataset、Demo 均为 coming soon；页面的 Hugging Face Space 按钮是不可用占位，无模型权重或可运行训练/部署仓库链接。[官方总览视频](https://www.youtube.com/watch?v=FrujvU8m5mU) 是录制演示，不是在线推理。

## 官方发布的可检查样例

Snipes 线路的一次决策数据含粗略路线位置、路线与已走历史、高层原子指令、二维图像终点 `goal_uv` 和十个归一化图像点 `trace_uv`。该次轨迹预测用时为 **1.371 s**；不是整条感知到控制的延迟，也不是平均或控制频率。JSON 内规划路长约 243.47 m，不是论文 Table II 的实际行驶距离 248 m。方法和评测口径仍以[论文归档](../papers/waytrace_arxiv_2611_05129.md)为准。

## 对 Wiki 的映射

- [WayTrace 唯一实体](../../wiki/entities/paper-waytrace.md)

# Video2World（arXiv:2610.04432）

> 来源归档（paper）

- **标题：** Video2World: Benchmarking Coding Agents for Interactive World Modeling from Embodied Videos
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.04432>
- **PDF：** <https://arxiv.org/pdf/2610.04432>
- **项目页：** <https://aetherlabsai.github.io/Video2World>
- **代码：** <https://github.com/AetherLabsAI/Video2World>
- **入库日期：** 2026-10-14
- **线索来源：** [机器人越熟练，采集数据越要盯住失败｜附代码与项目入口](../blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)（具身智能小站，2026-10-13）
- **一句话说明：** 把视频到仿真视为可执行软件任务，同时检查几何、动力学与任务完成；视觉还原更好不保证交互更可靠。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-14）：仓库可达。

## 核心摘录（公众号转述，未核验原文表格）

- 评编码智能体建世界，必须跑交互。
- 基准 + 执行检查。
- 指标：以原文为准。

## 对 wiki 的映射

- [paper-video2world-coding-agents-benchmark](../../wiki/entities/paper-video2world-coding-agents-benchmark.md)
- [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-13-34-papers-technology-map.md)

## 固定原文复核 · 2026-12-12

- **原文：** <https://arxiv.org/html/2610.04432v1>
- **核对范围：** HTML v1 全文、指标与回复协议、案例和 §13 限制。
- **通读：** 已完成

- **结果边界：** 代码智能体根据单条演示生成可运行的仿真场景；完成示范交互不必然意味着重建的物体位置、关节与接触响应正确。案例中，碗位置偏移仍可能通过容纳判据。
- **复核注意：** 比较结果依赖完整的模型、脚手架、工具预算及执行策略；不是纯模型排名。单条视频不能验证未见物体或反事实交互。

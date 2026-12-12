# EBench Frontier Agent Profiling（arXiv:2610.35832）

> 来源归档（paper）

- **标题：** Profiling a Frontier Agent with EBench: From Direct Control to Harness with Policy
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.35832>
- **PDF：** <https://arxiv.org/pdf/2610.35832>
- **项目页：** <https://internrobotics.github.io/EBench-Astra-Tech-Report/>
- **入库日期：** 2026-10-28
- **线索来源：** [人类视频怎样变成机器人能用的动作经验？](../blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)（具身智能小站，2026-10-28）
- **一句话说明：** 在统一视觉和本体观测协议下，比较直接控制与调用专用策略两种配置。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-28）：公众号未给代码链接；项目页链接的 InternRobotics/EBench 经 git ls-remote 可达。

## 核心摘录（公众号转述，未核验原文表格）

- 看清通用智能体与专用策略的分工。混合执行能互补，但调用时机、子目标缺失和重新接管造成的抓握破坏仍限制整体表现。
- 在统一视觉和本体观测协议下，比较直接控制与调用专用策略两种配置。
- 指标：公众号转述：混合执行能互补，但调用时机、子目标缺失和重新接管造成的抓握破坏仍限制整体表现。

## 对 wiki 的映射

- [paper-ebench-frontier-agent-profiling](../../wiki/entities/paper-ebench-frontier-agent-profiling.md)
- [潜在动作、免渲染事件仿真与机器人评测：具身智能小站 10-28 期 59 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-28-59-papers-technology-map.md)

## 官方原文核对

- **固定原文：** <https://arxiv.org/pdf/2610.35832v1>
- **核对范围：** §3–6 的直接控制、工具策略对照和局限，以及评测附录。
- **通读：** 已完成

表 2 在 510 个回合上由直接控制 SR 46.7% 提升到 InternW0-Δ harness 的 56.0%，但四个高精度任务的组均值 12.5% 低于单用该策略的 16.3%。

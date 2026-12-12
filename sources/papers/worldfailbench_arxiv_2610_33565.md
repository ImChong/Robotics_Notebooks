# WorldFailBench（arXiv:2610.33565）

> 来源归档（paper）

- **标题：** WorldFailBench: Do World Models Understand Policy Failures?
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.33565>
- **PDF：** <https://arxiv.org/pdf/2610.33565>
- **项目页：** <https://huggingface.co/datasets/ACERobotics/WorldFailBench>
- **代码：** <https://github.com/DAXIAORobotics/WorldFailBench>
- **入库日期：** 2026-10-28
- **线索来源：** [人类视频怎样变成机器人能用的动作经验？](../blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)（具身智能小站，2026-10-28）
- **一句话说明：** 从失败原因、发生阶段和成功失败边界三个维度评测，而非只看最终输赢。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-28）：仓库可达（git ls-remote）。项目页 HTTP 200。

## 核心摘录（公众号转述，未核验原文表格）

- 世界模型能否复现策略怎样失败。覆盖仿真操作与人形真机任务，揭示生成环境用于策略诊断时必须额外检查的可靠性缺口。
- 从失败原因、发生阶段和成功失败边界三个维度评测，而非只看最终输赢。
- 指标：公众号转述：覆盖仿真操作与人形真机任务，揭示生成环境用于策略诊断时必须额外检查的可靠性缺口。

## 对 wiki 的映射

- [paper-worldfailbench](../../wiki/entities/paper-worldfailbench.md)
- [潜在动作、免渲染事件仿真与机器人评测：具身智能小站 10-28 期 59 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-28-59-papers-technology-map.md)

## 固定原文复核 · 2026-12-12

- **原文：** <https://arxiv.org/html/2610.33565v1>
- **核对范围：** HTML v1 全文，故障原因/阶段/边界协议、表 2–多任务表格、判定附录。
- **通读：** 已完成

- **结果边界：** 表 3 中五策略等权的 Ref–Ref 类型频率误差为 0.061，A2World 为 0.211；Ref–Ref 由参考重复评估产生，不是另一生成模型。
- **复核注意：** 总体失败率接近并不代表具体失败原因或临界位姿正确；评价不是实机风险保证。

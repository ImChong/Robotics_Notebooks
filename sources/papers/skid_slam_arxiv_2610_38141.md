# SKiD-SLAM（arXiv:2610.38141）

> 来源归档（paper）

- **标题：** SKiD-SLAM: Resource-Aware Distributed Multi-Robot LiDAR SLAM for Planetary Missions with Field Deployments at Analog Sites
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.38141>
- **PDF：** <https://arxiv.org/pdf/2610.38141>
- **项目页：** <https://sparolab.github.io/research/skid_slam/>
- **代码：** <https://github.com/sparolab/SKiD-SLAM>
- **入库日期：** 2026-10-30
- **线索来源：** [机器人做错了，奖励为什么还在增加？｜附代码与项目入口](../blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md)（具身智能小站，2026-10-30）
- **一句话说明：** SKiD-SLAM 按行星任务的通信与计算预算组合地点识别、配准和分布式融合模块，并在熔岩洞与模拟行星地表部署；现场证据来自各自同构的机器人团队。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-30）：仓库可达（git ls-remote）。项目页 HTTP 200。

## 历史摘录（原二手线索，原文核对见下）

- 通信受限时，让多机器人持续合图。
- SKiD-SLAM 按行星任务的通信与计算预算组合地点识别、配准和分布式融合模块，并在熔岩洞与模拟行星地表部署；现场证据来自各自同构的机器人团队。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-skid-slam](../../wiki/entities/paper-skid-slam.md)
- [进度奖励、接触监督与规划验证：具身智能小站 10-30 期 28 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-30-28-papers-technology-map.md)

## 官方全文核对

- **固定原文：** <https://arxiv.org/pdf/2610.38141v1>
- **核对范围：** §IV–IX 框架、各模块对照与现场测量、§X 局限及结论。
- **通读：** 已完成

现场分别是 Majang 熔岩洞的轮式车和 KICT 地形的四足；各地点都为同构小队。跨本体回环、空间辐射适配和任意网络异常下的鲁棒性未由这些部署证明。

工程读法：将描述子传输大小、触发跨机器人回环的阶段耗时和图优化分别计量；跨机器人回环时偶见超过 500 ms 峰值，不用常态帧率代替。

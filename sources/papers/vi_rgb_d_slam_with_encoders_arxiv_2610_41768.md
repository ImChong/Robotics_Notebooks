# VI RGB-D SLAM with Encoders（arXiv:2610.41768）

> 来源归档（paper）

- **标题：** Visual-Inertial RGB-D SLAM with Encoders for a Differential Wheeled Robot
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.41768>
- **PDF：** <https://arxiv.org/pdf/2610.41768>
- **代码：** <https://github.com/leavesnight/ORB_SLAM2>
- **入库日期：** 2026-11-03
- **线索来源：** [机器人不仅要完成任务，还要知道哪里出了错](../blogs/wechat_embodied_station_49_papers_sacq_action_aware_quantization_2026-11-03.md)（具身智能小站，2026-11-03）
- **一句话说明：** 紧耦合视觉、惯性、编码器与深度观测，改善差速轮式机器人的定位鲁棒性。

## 开源状态

- **部分开源**（步骤 2.5 核查，2026-11-03）：公众号代码入口为 leavesnight/ORB_SLAM2（git ls-remote 可达），是否为论文官方实现未核对。

## 历史摘录（原二手线索，原文核对见下）

- 用编码器补足视觉短时失效。正文注明其已发表于 2022 年，本期作为新增索引中的历史工作补充阅读。
- 紧耦合视觉、惯性、编码器与深度观测，改善差速轮式机器人的定位鲁棒性。
- 指标：公众号转述：正文注明其已发表于 2022 年，本期作为新增索引中的历史工作补充阅读。

## 对 wiki 的映射

- [paper-vi-rgb-d-slam-with-encoders](../../wiki/entities/paper-vi-rgb-d-slam-with-encoders.md)
- [动作感知量化、失败定位与可验证自主：具身智能小站 11-03 期 49 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-03-49-papers-technology-map.md)

## 官方全文核对

- **固定原文：** <https://arxiv.org/pdf/2610.41768v1>
- **核对范围：** §II–IV 的测量与雅可比、§V 表 I–III、讨论及结论。
- **通读：** 已完成

表 III 高速编码器缓存的室内实验，VIEOS2 位置 RMSE 0.024 m、估计比例 100%；视觉 ORB-SLAM2 是 0.024 m、71%，因此改进主要是轨迹覆盖，不能把同 RMSE 宣传成更高精度。

工程读法：把编码器预积分约束连到低纹理缺帧前后的状态；真机比较先校验时间戳缓存、时间偏移和编码器量程，优先对比估计覆盖率及同步协议。

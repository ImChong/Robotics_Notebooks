# RL Generalist Policy Improvement（arXiv:2611.06905）

> 来源归档（paper）

- **标题：** Reinforcement Learning Enables Scaling Generalist Robot Policy Improvement
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2611.06905>
- **PDF：** <https://arxiv.org/pdf/2611.06905>
- **项目页：** <https://lasgroup.github.io/generalist-improvement/>
- **代码：** <https://github.com/lasgroup/generalist-improvement>
- **入库日期：** 2026-11-06
- **线索来源：** [只在虚拟房间练习，人形机器人走进陌生房间能做什么？](../blogs/wechat_embodied_station_20_papers_curobov2_fast_halo_humanwam_2026-11-06.md)（具身智能小站，2026-11-06）
- **一句话说明：** 作者在仿真中把训练范围从一项扩大到 144 项，分别测试新场景与新物体。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-11-06）：仓库可达（git ls-remote）。项目页 HTTP 200。

## 核心摘录（早先转述）

- 练过更多物体，策略能把经验用到哪里。对本已有一定成功率的策略，增加训练物体种类并用价值估计选动作，更容易把收益带到新任务。
- 作者在仿真中把训练范围从一项扩大到 144 项，分别测试新场景与新物体。
- 指标：公众号转述：对本已有一定成功率的策略，增加训练物体种类并用价值估计选动作，更容易把收益带到新任务。

## 对 wiki 的映射

- [paper-rl-generalist-policy-improvement](../../wiki/entities/paper-rl-generalist-policy-improvement.md)
- [按路段调速的规划、虚拟房间到真机的人形动作与人类视频缩放：具身智能小站 11-06 期 20 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-06-20-papers-technology-map.md)

## 一手全文核对

- **固定原文：** <https://arxiv.org/pdf/2611.06905v1>
- **核对范围：** §3–5、表 1/3/4/5、图 10、不同任务多样性与 value 扩展的消融。
- **通读：** 已完成

OGPO 将价值引导的筛选内化到策略提取；BO-N 改进是推理时用 critic 排序候选，而非更改参数。图 10 的 OGPO/AWR 优于简单 FSFT+BoN；这不是所有 critic 或机器人都满足的理论结论。

工程边界：分别记录参数更新、推理时采样预算和任务分割。先确认基策略能有非平凡进展，此前提用于构建实验任务；评估新场景、物体和技能不要复用同一划分。

[对应节点](../../wiki/entities/paper-rl-generalist-policy-improvement.md)。

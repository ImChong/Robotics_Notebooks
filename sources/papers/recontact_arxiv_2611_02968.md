# ReContact（arXiv:2611.02968）

> 来源归档（paper）

- **标题：** ReContact: Reconstruct and Retarget Human Contacts from Video for Contact-Rich Humanoid Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2611.02968>
- **PDF：** <https://arxiv.org/pdf/2611.02968>
- **项目页：** <https://recontact-robot.github.io/>
- **入库日期：** 2026-11-04
- **线索来源：** [机器人做错了，奖励模型为什么还在加分？｜附代码与评测入口](../blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)（具身智能小站，2026-11-04）
- **一句话说明：** 从视频恢复物体中心的接触计划，再学习锚点、力向和滑移模式；用于遮挡下的换抓与支撑转移，仿真统计和G1真机展示需要分开理解。

## 开源状态

- **项目页未列 GitHub**（步骤 2.5 核查，2026-11-04）：项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。

## 历史摘录（二手线索；原文核对见下）

- 人形换抓时，不能只模仿物体轨迹。
- 从视频恢复物体中心的接触计划，再学习锚点、力向和滑移模式；用于遮挡下的换抓与支撑转移，仿真统计和G1真机展示需要分开理解。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-recontact](../../wiki/entities/paper-recontact.md)
- [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-04-57-papers-technology-map.md)

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2611.02968v1>
- **核对范围：** 14 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

表 II(a) 大腿支撑换抓的仿真完成度 89.0±8.6%、成功率 83.52±5.20%，两指标分开。Fig. 8–9 是实机技能与复合展示，不是相同分母的复验。

实机并未在所有过程中在线追踪物体；走路依赖既有控制器和预计算路线，不代表整套视觉语言导航或完全同协议零样本。

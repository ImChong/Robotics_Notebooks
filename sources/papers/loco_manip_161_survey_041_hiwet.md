# HiWET
- **核对范围：** 已通读仓库本地原始抓取正文（sources/raw/wechat_humanoid_loco_manip_161_2026-06-26.md），核对原文架构与结论。
- **通读：** 已完成

> 来源归档（ingest · 人形 Loco-Manip 161 篇长文 第 041/161）

- **标题：** HiWET: Hierarchical World-Frame End-Effector Tracking for Long-Horizon Humanoid Loco-Manipulation
- **类型：** paper
- **Loco-Manip 161 分类：** 02 上半身中心控制与移动操作接口
- **机构：** Shanghai Jiao Tong University、Shanghai Innovation Institute、Tongji University、Tsinghua University
- **项目页：** （见原文）
- **发表日期：** 2026年2月6日
- **入库日期：** 2026-06-26
- **一句话说明：** HiWET 把本体状态与关节序列、仿真交互数据、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、VLM 语义规划/路由、分层技能/专家策略训练或组合全身策略，最终输出全身轨迹/动作序列、末端执行器/腕手目标、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

## 核心摘录（策展，非全文）

- **在 161 篇地图中的位置：** 02 上半身中心控制与移动操作接口，编号 **041/161**。
- **算法实现总结（公众号）：** HiWET 把本体状态与关节序列、仿真交互数据、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、VLM 语义规划/路由、分层技能/专家策略训练或组合全身策略，最终输出全身轨迹/动作序列、末端执行器/腕手目标、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

## 对 wiki 的映射

- [paper-loco-manip-161-041-hiwet](../../wiki/entities/paper-loco-manip-161-041-hiwet.md)
- [loco-manip-161-category-02-upper-body-interface](../../wiki/overview/loco-manip-161-category-02-upper-body-interface.md)

## 参考来源（原始）

- 微信公众号编译：[wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- 原始抓取：[wechat_humanoid_loco_manip_161_2026-06-26.md](../raw/wechat_humanoid_loco_manip_161_2026-06-26.md)

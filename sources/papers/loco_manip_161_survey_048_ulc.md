# ULC
- **核对范围：** 已通读仓库本地原始抓取正文（sources/raw/wechat_humanoid_loco_manip_161_2026-06-26.md），核对原文架构与结论。
- **通读：** 已完成

> 来源归档（ingest · 人形 Loco-Manip 161 篇长文 第 048/161）

- **标题：** ULC: A Unified and Fine-Grained Controller for Humanoid Loco-Manipulation
- **类型：** paper
- **Loco-Manip 161 分类：** 02 上半身中心控制与移动操作接口
- **机构：** （见原文）
- **项目页：** https://hellod035.github.io/ULC/
- **发表日期：** 2026年3月2日
- **入库日期：** 2026-06-26
- **一句话说明：** ULC 把本体状态与关节序列、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、全身控制器/WBC/MPC、分层技能/专家策略训练或组合全身策略，最终输出关节位置/力矩命令、全身轨迹/动作序列、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

## 核心摘录（策展，非全文）

- **在 161 篇地图中的位置：** 02 上半身中心控制与移动操作接口，编号 **048/161**。
- **算法实现总结（公众号）：** ULC 把本体状态与关节序列、接触力/触觉信号转成可跟踪的身体目标，并通过PPO/RL 策略训练、全身控制器/WBC/MPC、分层技能/专家策略训练或组合全身策略，最终输出关节位置/力矩命令、全身轨迹/动作序列、低层控制器目标。关键点是把任务拆成可路由的技能或专家策略，再用高层模块在执行中选择和组合。

## 对 wiki 的映射

- [paper-loco-manip-161-048-ulc](../../wiki/entities/paper-loco-manip-161-048-ulc.md)
- [loco-manip-161-category-02-upper-body-interface](../../wiki/overview/loco-manip-161-category-02-upper-body-interface.md)

## 参考来源（原始）

- 微信公众号编译：[wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- 原始抓取：[wechat_humanoid_loco_manip_161_2026-06-26.md](../raw/wechat_humanoid_loco_manip_161_2026-06-26.md)

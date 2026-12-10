# FRoM-W1

> 来源归档（ingest · 人形 Loco-Manip 161 篇长文 第 096/161）

- **标题：** FRoM-W1: Towards General Humanoid Whole-Body Control with Language Instructions
- **类型：** paper
- **Loco-Manip 161 分类：** 04 生成式运动、语言控制与轨迹规划
- **机构：** Fudan University、Shanghai Innovation Institute
- **项目页：** https://openmoss.github.io/FRoM-W1
- **发表日期：** 2026年1月19日
- **入库日期：** 2026-06-26
- **核对范围：** `arXiv:2601.12799v1` HTML 全文（§1–§5 H-GPT 语言动作生成、H-ACT 重定向与 RL 跟踪、实验、结论及附录 RoboJuDo 架构）与 `OpenMOSS/FRoM-W1` `QUICKSTART.md` / `HansZ8/RoboJuDo` README
- **通读：** 已完成
- **一句话说明：** FRoM-W1 先从语言指令、本体状态与关节序列、仿真交互数据恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、VLM 语义规划/路由生成全身轨迹/动作序列。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。

## 核心摘录（策展，非全文）

- **在 161 篇地图中的位置：** 04 生成式运动、语言控制与轨迹规划，编号 **096/161**。
- **算法实现总结（公众号）：** FRoM-W1 先从语言指令、本体状态与关节序列、仿真交互数据恢复场景、目标或运动表征，再用PPO/RL 策略训练、ACT/行为克隆模仿学习、VLM 语义规划/路由生成全身轨迹/动作序列。关键点是把示范轨迹压成可监督的动作预测问题，再通过动作 chunk 或闭环执行降低时序抖动。

## 对 wiki 的映射

- [paper-loco-manip-161-096-from-w1](../../wiki/entities/paper-loco-manip-161-096-from-w1.md)
- [loco-manip-161-category-04-generative-language-trajectory](../../wiki/overview/loco-manip-161-category-04-generative-language-trajectory.md)

## 参考来源（原始）

- 微信公众号编译：[wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- 原始抓取：[wechat_humanoid_loco_manip_161_2026-06-26.md](../raw/wechat_humanoid_loco_manip_161_2026-06-26.md)

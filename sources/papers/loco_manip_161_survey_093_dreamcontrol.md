# DreamControl
- **核对范围：** 已通读仓库本地原始抓取正文（sources/raw/wechat_humanoid_loco_manip_161_2026-06-26.md），核对原文架构与结论。
- **通读：** 已完成

> 来源归档（ingest · 人形 Loco-Manip 161 篇长文 第 093/161）

- **标题：** DreamControl: Human-Inspired Whole-Body Humanoid Control for Scene Interaction via Guided Diffusion
- **类型：** paper
- **Loco-Manip 161 分类：** 04 生成式运动、语言控制与轨迹规划
- **机构：** （见原文）
- **项目页：** https://genrobo.github.io/DreamControl/
- **发表日期：** 2025年9月30日
- **入库日期：** 2026-06-26
- **一句话说明：** DreamControl 先从本体状态与关节序列、人类视频/动捕轨迹、仿真交互数据恢复场景、目标或运动表征，再用PPO/RL 策略训练、扩散策略/流匹配、分层技能/专家策略生成全身轨迹/动作序列、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 核心摘录（策展，非全文）

- **在 161 篇地图中的位置：** 04 生成式运动、语言控制与轨迹规划，编号 **093/161**。
- **算法实现总结（公众号）：** DreamControl 先从本体状态与关节序列、人类视频/动捕轨迹、仿真交互数据恢复场景、目标或运动表征，再用PPO/RL 策略训练、扩散策略/流匹配、分层技能/专家策略生成全身轨迹/动作序列、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 对 wiki 的映射

- [paper-loco-manip-161-093-dreamcontrol](../../wiki/entities/paper-loco-manip-161-093-dreamcontrol.md)
- [loco-manip-161-category-04-generative-language-trajectory](../../wiki/overview/loco-manip-161-category-04-generative-language-trajectory.md)

## 参考来源（原始）

- 微信公众号编译：[wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- 原始抓取：[wechat_humanoid_loco_manip_161_2026-06-26.md](../raw/wechat_humanoid_loco_manip_161_2026-06-26.md)

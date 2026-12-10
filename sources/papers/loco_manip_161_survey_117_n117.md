# 多阶段强化学习的人形全身羽毛球
- **核对范围：** 已通读仓库本地原始抓取正文（sources/raw/wechat_humanoid_loco_manip_161_2026-06-26.md），核对原文架构与结论。
- **通读：** 已完成

> 来源归档（ingest · 人形 Loco-Manip 161 篇长文 第 117/161）

- **标题：** Humanoid Whole-Body Badminton via Multi-Stage Reinforcement Learning
- **类型：** paper
- **Loco-Manip 161 分类：** 05 动捕、人类视频与交互动作规划
- **机构：** （见原文）
- **项目页：** https://humanoid-badminton.github.io/Humanoid-Whole-Body-Badminton-via-Multi-Stage-Reinforcement-Learning/
- **发表日期：** 2026年4月27日
- **入库日期：** 2026-06-26
- **一句话说明：** 这篇工作先从相机图像/多视角观测、本体状态与关节序列、人类视频/动捕轨迹恢复场景、目标或运动表征，再用PPO/RL 策略训练、AMP/运动先验、全身控制器/WBC/MPC生成全身轨迹/动作序列、低层控制器目标。关键点是把PPO/RL 策略训练、AMP/运动先验放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

## 核心摘录（策展，非全文）

- **在 161 篇地图中的位置：** 05 动捕、人类视频与交互动作规划，编号 **117/161**。
- **算法实现总结（公众号）：** 这篇工作先从相机图像/多视角观测、本体状态与关节序列、人类视频/动捕轨迹恢复场景、目标或运动表征，再用PPO/RL 策略训练、AMP/运动先验、全身控制器/WBC/MPC生成全身轨迹/动作序列、低层控制器目标。关键点是把PPO/RL 策略训练、AMP/运动先验放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

## 对 wiki 的映射

- [paper-loco-manip-161-117-n117](../../wiki/entities/paper-loco-manip-161-117-n117.md)
- [loco-manip-161-category-05-mocap-human-video](../../wiki/overview/loco-manip-161-category-05-mocap-human-video.md)

## 参考来源（原始）

- 微信公众号编译：[wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- 原始抓取：[wechat_humanoid_loco_manip_161_2026-06-26.md](../raw/wechat_humanoid_loco_manip_161_2026-06-26.md)

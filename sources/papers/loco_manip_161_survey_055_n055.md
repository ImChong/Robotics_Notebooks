# 用于跨人形运动的可扩展和通用全身控制
- **核对范围：** 已通读仓库本地原始抓取正文（sources/raw/wechat_humanoid_loco_manip_161_2026-06-26.md），核对原文架构与结论。
- **通读：** 已完成

> 来源归档（ingest · 人形 Loco-Manip 161 篇长文 第 055/161）

- **标题：** Scalable and General Whole-Body Control for Cross-Humanoid Locomotion
- **类型：** paper
- **Loco-Manip 161 分类：** 02 上半身中心控制与移动操作接口
- **机构：** （见原文）
- **项目页：** https://xhugwbc.github.io
- **发表日期：** 2026年6月9日
- **入库日期：** 2026-06-26
- **一句话说明：** 这篇工作主要解决数据闭环：用相机图像/多视角观测、本体状态与关节序列、遥操作/外骨骼数据采集人类操作和机器人状态，再通过AMP/运动先验、全身控制器/WBC/MPC转成可训练、可复用的全身轨迹/动作序列、低层控制器目标。关键点是把AMP/运动先验、全身控制器/WBC/MPC放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

## 核心摘录（策展，非全文）

- **在 161 篇地图中的位置：** 02 上半身中心控制与移动操作接口，编号 **055/161**。
- **算法实现总结（公众号）：** 这篇工作主要解决数据闭环：用相机图像/多视角观测、本体状态与关节序列、遥操作/外骨骼数据采集人类操作和机器人状态，再通过AMP/运动先验、全身控制器/WBC/MPC转成可训练、可复用的全身轨迹/动作序列、低层控制器目标。关键点是把AMP/运动先验、全身控制器/WBC/MPC放在同一条训练/部署链路里，减少高层目标到低层动作之间的断点。

## 对 wiki 的映射

- [paper-loco-manip-161-055-n055](../../wiki/entities/paper-loco-manip-161-055-n055.md)
- [loco-manip-161-category-02-upper-body-interface](../../wiki/overview/loco-manip-161-category-02-upper-body-interface.md)

## 参考来源（原始）

- 微信公众号编译：[wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- 原始抓取：[wechat_humanoid_loco_manip_161_2026-06-26.md](../raw/wechat_humanoid_loco_manip_161_2026-06-26.md)

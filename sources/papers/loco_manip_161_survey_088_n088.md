# 基于基础模型的自主人形抓取快速部署管道
- **核对范围：** 已通读仓库本地原始抓取正文（sources/raw/wechat_humanoid_loco_manip_161_2026-06-26.md），核对原文架构与结论。
- **通读：** 已完成

> 来源归档（ingest · 人形 Loco-Manip 161 篇长文 第 088/161）

- **标题：** A Rapid Deployment Pipeline for Autonomous Humanoid Grasping Based on Foundation Models
- **类型：** paper
- **Loco-Manip 161 分类：** 03 视觉感知驱动的人形移动操作
- **机构：** reconstruction systems such as Meta SAM、D [] can gen-
- **项目页：** https://linqi-ye.github.io/video/
- **发表日期：** 2026年4月19日
- **入库日期：** 2026-06-26
- **一句话说明：** 这篇工作先从相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图恢复场景、目标或运动表征，再用扩散策略/流匹配、IK/动作重定向生成关节位置/力矩命令、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 核心摘录（策展，非全文）

- **在 161 篇地图中的位置：** 03 视觉感知驱动的人形移动操作，编号 **088/161**。
- **算法实现总结（公众号）：** 这篇工作先从相机图像/多视角观测、本体状态与关节序列、深度/点云/高度图恢复场景、目标或运动表征，再用扩散策略/流匹配、IK/动作重定向生成关节位置/力矩命令、地形/场景表征。关键点是把动作生成看成条件生成问题，用扩散或流匹配在多模态动作分布里采样可执行轨迹。

## 对 wiki 的映射

- [paper-loco-manip-161-088-n088](../../wiki/entities/paper-loco-manip-161-088-n088.md)
- [loco-manip-161-category-03-visuomotor](../../wiki/overview/loco-manip-161-category-03-visuomotor.md)

## 参考来源（原始）

- 微信公众号编译：[wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- 原始抓取：[wechat_humanoid_loco_manip_161_2026-06-26.md](../raw/wechat_humanoid_loco_manip_161_2026-06-26.md)

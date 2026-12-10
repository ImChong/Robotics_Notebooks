# EgoVLA

> 来源归档（ingest · 人形 Loco-Manip 161 篇长文 第 161/161）

- **标题：** EgoVLA: Learning Vision-Language-Action Models from Egocentric Human Videos
- **类型：** paper
- **Loco-Manip 161 分类：** 10 从人类第一视角视频学习
- **机构：** UC San Diego、MIT、NVIDIA
- **项目页：** https://rchalyang.github.io/EgoVLA/
- **论文：** <https://arxiv.org/abs/2507.12440>
- **核对范围：** 核对 [arXiv:2507.12440v3](https://arxiv.org/abs/2507.12440) 全文 PDF（70,188 字：第一视角人手轨迹与机器人动作空间统一及共训架构、未见背景空间分析）与官方项目页，结合 161 篇长文导读。
- **通读：** 已完成
- **发表日期：** 2025年7月18日
- **入库日期：** 2026-06-26
- **一句话说明：** EgoVLA 的实现路径是先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用ACT/行为克隆模仿学习、VLA 多模态动作模型、潜变量/动作 token预测全身轨迹/动作序列、末端执行器/腕手目标。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。

## 核心摘录（策展，非全文）

- **在 161 篇地图中的位置：** 10 从人类第一视角视频学习，编号 **161/161**。
- **算法实现总结（公众号）：** EgoVLA 的实现路径是先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用ACT/行为克隆模仿学习、VLA 多模态动作模型、潜变量/动作 token预测全身轨迹/动作序列、末端执行器/腕手目标。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。

## 对 wiki 的映射

- [paper-loco-manip-161-161-egovla](../../wiki/entities/paper-loco-manip-161-161-egovla.md)
- [loco-manip-161-category-10-ego-video](../../wiki/overview/loco-manip-161-category-10-ego-video.md)

## 参考来源（原始）

- 微信公众号编译：[wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)
- 原始抓取：[wechat_humanoid_loco_manip_161_2026-06-26.md](../raw/wechat_humanoid_loco_manip_161_2026-06-26.md)

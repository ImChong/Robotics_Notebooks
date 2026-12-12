# UniAD: Planning-oriented Autonomous Driving（arXiv:2212.10156）

- **核对范围：** arXiv:2212.10156v2 正文 §1–§4 与补充 A–H（任务、消融、规划设置与结果）；源码静态读取 OpenDriveLab/UniAD@609ee083ea51c3521c323f1279dfc4cee0e60467 的评测入口和 detector。
- **通读：** 已完成

> 来源归档（ingest）

- **标题：** Planning-oriented Autonomous Driving
- **缩写：** **UniAD**
- **类型：** paper / end-to-end autonomous driving
- **arXiv：** <https://arxiv.org/abs/2212.10156>
- **Venue：** CVPR 2023 Best Paper
- **机构：** 自动驾驶开放实验室（OpenDriveLab）；武汉大学（WHU）；商汤科技（SenseTime）
- **项目页：** https://opendrivelab.github.io/UniAD/
- **代码：** https://github.com/OpenDriveLab/UniAD
- **入库日期：** 2026-07-24
- **策展来源：** [深蓝AI 端到端十大盘点](../../sources/blogs/wechat_shenlan_ai_ad_e2e_top10.md)
- **一句话说明：** 以规划为优化中心，把多视角相机 BEV 上的 Track/Map/Motion/Occ 与 Planner 串成可解释端到端管线。

## 开源状态（2026-07-24）

- **已开源** — 代码：https://github.com/OpenDriveLab/UniAD；项目页：https://opendrivelab.github.io/UniAD/

## 核心摘录

- **演进线索：** 规划导向
- **机制要点：** 见 wiki 实体页「核心原理」
- **指标索引：** nuScenes 多子任务 SOTA；文内/盘点称规划平均碰撞率约 **0.29%**（以原论文表为准）。

## 对 wiki 的映射

- 主实体：[paper-uniad](../../wiki/entities/paper-uniad.md)
- 父节点：[e2e-autonomous-driving-top10-algorithms](../../wiki/overview/e2e-autonomous-driving-top10-algorithms.md)
- 策展博客：[wechat_shenlan_ai_ad_e2e_top10](../../sources/blogs/wechat_shenlan_ai_ad_e2e_top10.md)

## 本轮原文复核

正文 Table 6 的 UniAD（R101）是 nuScenes 开环 1/2/3 s 的 L2 与碰撞；含不同骨干的补充表要独立看。论文开环轨迹结果不验证真机安全，也不是传感到执行延迟。

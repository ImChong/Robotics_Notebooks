# EgoLive: A Large-Scale Egocentric Dataset from Real-World Human Tasks

- **类型：** paper
- **作者：** Yihang Li 等，通讯作者 Yihang Li、Liang Lin
- **机构：** 京东探索研究院（Joy Future Academy），归属见[团队页](https://research.joyai.com/team/embodied-ai)
- **版本：** [arXiv:2604.23570v1](https://arxiv.org/abs/2604.23570v1)，2026-04-26 提交 · [HTML 全文](https://arxiv.org/html/2604.23570v1) · [PDF](https://arxiv.org/pdf/2604.23570v1)
- **项目页：** [EgoLive](https://research.joyai.com/egolive) · [官网与开放核查](../sites/egolive.md)
- **数据集：** [京东云商城](https://robotdata-market.jdcloud.com/console/market)，访客需登录。项目页未列官方标注实现。
- **索引来源：** [具身智能研究室 · Ego 9 篇专题](../blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md) 第 02/9 篇，01 数据采集
- **入库日期：** 2026-06-01
- **核对范围：** 2026-12-21 通读 arXiv v1 HTML 全文，含摘要、§1–6、图注、表 1–3 与参考文献。核查数据分布、自动标注与精度评测的适用条件。
- **通读：** 已完成

## 原文摘记

- §1、§2.2、§3.1：共 1,680 小时、65,866 段、346 个任务。家政、零售、药房等真实作业通常每段持续 1–3 分钟。JoyEgoCam 每眼 2160 × 2160、60 帧/秒，另有 200 Hz 惯性测量、相机标定和触发时间戳。
- §3.2、图 3：HaMeR 单视图估计后用双目投影约束优化手部关键点，ORB-SLAM3 融合图像和惯性读数估计相机运动。FoundationStereo 单独输出深度。检测和跟踪结果驱动子任务切分，微调后的 Qwen3-VL-32B 生成描述。
- §3.3：根据指令词频和图像特征投影，与当时的 EgoDex、Xperience-10M 比较语义覆盖。样本量不同，分布图无法直接量化策略迁移效果。
- §4：图 7–8 展示手部关键点贴合度。表 2 以标定板角点为参照，0.5 m、0.7 m、0.9 m、3.5 m 处深度平均误差分别为 3.059、3.045、5.381、18.035 mm。表 3 给出四例指令判分，未列全量准确率。本文没有机器人闭环成功率实验。

## 对 wiki 的映射

- [paper-ego-02-egolive](../../wiki/entities/paper-ego-02-egolive.md)
- [ego-9-papers-technology-map](../../wiki/overview/ego-9-papers-technology-map.md)
- [ego-category-01-data-collection](../../wiki/overview/ego-category-01-data-collection.md)

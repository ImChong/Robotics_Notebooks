# RoboVAD（arXiv:2609.17843）

> 来源归档（paper）

- **标题：** RoboVAD: A Large Cross-Domain Evaluation Benchmark for Anomaly Detection in Robotic Arm Manipulation Videos
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.17843>
- **PDF：** <https://arxiv.org/pdf/2609.17843>
- **项目页：** https://zenodo.org/records/22754659
- **入库日期：** 2026-09-20
- **一句话说明：** 1,078 episode、5 类任务、5 类异常、2 视角；跨域未见任务为测试重点；最难设置下所有方法帧级 micro-AUC 均低于 70%。

## 开源状态

- **部分开源**（步骤 2.5 核查，2026-09-20）

## 核心摘录

1. **策展来源：** [具身智能小站 11 篇盘点](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)
2. **机制：** 大规模跨域机械臂操作视频；正常/异常 episode 标注；强调未见任务域迁移评测。

**对 wiki 的映射**

- [paper-robovad](../../wiki/entities/paper-robovad.md)

## 原文通读核对

- **版本：** arXiv:2609.17843v1；[HTML](https://arxiv.org/html/2609.17843v1) · [PDF](https://arxiv.org/pdf/2609.17843v1)。
- **核对范围：** 主文 §I–VI 全文：基准采集、异常标注与切分、FlowJigsaw 两种模式、结果表 I–III 和结论；此版本无独立附录。
- **通读：** 已完成
- **协议核对：** 两个相机视角按 episode 绑定，不跨 split。跨任务保留倒米与套环；碰撞与放置失败不参与训练。表 II 同时报告 micro 与 macro AUC，双未见条件最高 micro 67.4%，但 UR-DMU 的 macro 为 71.9%。论文链接 Zenodo 原始数据记录，本次未核实文件可下载或官方实现发布。

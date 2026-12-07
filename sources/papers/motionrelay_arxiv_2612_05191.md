# MotionRelay: Real-Time Generation and Continuous Execution of Long-Horizon Humanoid Motions

- **类型：** 论文
- **作者：** Yuwei Gui、Shuai Yuan、Siyuan Meng、Wenhao Cui、Ruibing Hou、Bingpeng Ma、Shiguang Shan
- **机构：** 中国科学院计算技术研究所、中国科学院大学、松延动力（Noetix Robotics）
- **原文：** [arXiv v1](https://arxiv.org/abs/2612.05191v1) · [HTML](https://arxiv.org/html/2612.05191v1) · [PDF](https://arxiv.org/pdf/2612.05191v1)
- **版本：** v1，2026-12-03 提交
- **通读：** 已完成
- **核对范围：** 19 页 v1 PDF 正文 §§1–5、附录架构与训练、指标、真机部署；重点核对图 2/4/5 与表 1–4 的设置和口径。
- **对应节点：** [MotionRelay](../../wiki/entities/paper-motionrelay.md)
- **开放状态：** 截至 2026-12-07 未核实 MotionRelay 官方生成、缓冲编排代码、权重或独立项目页。论文采用的 MimicLite 是独立的跟踪器，不是 MotionRelay 源码。

## 核对要点

1. §3 将跟踪与生成拆进两个时钟；在线只替换可变后缀，既有承诺帧不追溯更改。映射：实体页方法。
2. §4.1 同一四步生成器和跟踪器下比较接力策略，表 1 的跃变及 jerk 衡量参考更新边界。映射：实体页评测。
3. 表 3 计的是生成计算，50 步教师至 4 步学生：文本 0.8276 至 0.1170 秒，音乐 2.4365 至 0.1913 秒。图 4 真机为定性示范。映射：实体页局限。

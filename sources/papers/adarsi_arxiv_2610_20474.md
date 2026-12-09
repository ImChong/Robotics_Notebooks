# AdaRSI: On-Demand Recursive Self-Improvement for Embodied Agents

- **类型：** paper
- **机构：** 东北大学、智元机器人（AgiBot）、中国科学院大学、清华大学
- **作者：** Peidong Wang、Ying Chang、Zhiming Ma、Lirong Che、Zihao Liu、Xiaocui Yang、Shi Feng、Daqi Liu、Yuzhe Yang、Xu Cao、Chuang Wang、Jian Su、Daling Wang
- **作者说明：** Peidong Wang 和 Lirong Che 在智元实习期间完成相关工作；Shi Feng 和 Jian Su 为通讯作者。
- **版本：** arXiv:2610.20474v2（2026-11-17 修订）
- **原文：** [摘要与版本](https://arxiv.org/abs/2610.20474v2) · [全文与补充材料](https://arxiv.org/html/2610.20474v2) · [PDF](https://arxiv.org/pdf/2610.20474v2)
- **核对范围：** v2 正文 §1–6、图 1–5、表 1–5、补充材料 A–D（表 6–10 与图 6）；以 v2 为数值口径。
- **通读：** 已完成

## 核对笔记

1. §3–4 和附录 A：典型流程是两轮执行框架改进加一轮权重适配。先通过更换指令、起始姿态或接近方式判断是否值得训练，再从匹配调用状态采示范。临时微调仅接受同条件子步骤验收中成功率差值为正的数据，不等于统计显著性保证。
2. §5.1–5.3 和附录 A–C：RoboCasa365 复合未见任务的 13.3% 是完整任务成功率，仅改执行框架为 9.9%。与全量训练相比，2,106 对 6,113 GPU 分钟，894 对 2,498 条示范计数；同一轨迹可能计入多个探针，894 条目去重后 836 条。LIBERO-Pro 2.0 的 49.1% 只覆盖预筛的静态扰动子集。
3. §5.4–5.5 和附录 D：两个真机平台的底座均已用人工示范微调。A3U 的倒瓶恢复新增 20 条 IK 采集示范；SO-ARM101 旋转药盒案例由工具调整腕姿、保持权重冻结，与小酒杯专用策略是两种不同修法。
4. 正文与附录交代了训练设置，但未找到作者可公开运行的 AdaRSI 代码、适配权重或采集数据。基准与原执行器的公共实现不是这篇论文的发布物。

## 对 wiki 的映射

- [AdaRSI：按需训练具身执行器](../../wiki/entities/paper-adarsi.md)

# JOP-VLN 论文原文核对

- **标题：** Joint On-and-Off Policy Learning for Vision-and-Language Navigation
- **类型：** paper
- **作者：** Qingrong He、Lin Zhao、Kevin Zheng、Liang Lin
- **机构：** 京东探索研究院（论文署名 Joy Future Academy）
- **来源：** [arXiv:2607.13461v1](https://arxiv.org/abs/2607.13461v1)，2026-07-15 提交，作者注明 IROS 2026 接收。[PDF 全文](https://arxiv.org/pdf/2607.13461v1) 的标题另带 JOP-VLN 前缀。
- **项目页：** [作者主页](https://qingrongh.github.io/JOP-VLN/) · [项目页与站点仓库核查](../sites/jop-vln.md)
- **入库日期：** 2026-12-21
- **一句话说明：** 京东探索研究院将专家纠偏与组内相对策略优化用于视觉语言导航。
- **核对范围：** v1 共 8 页，通读摘要、§I–VI 与参考文献，核对模型上下文、三阶段训练、式 (1)–(8)、表 I–II、实景设置与失误分析。该版无附录。
- **通读：** 已完成

## 原文定位

1. §III–IV 的推理单位是动作块。阶段一联合训练动作预测和视频转指令。阶段二重放策略访问过的全部状态，由专家为每个状态重标动作块。
2. §IV-C、§V-B 在第二轮 DAgger 中记录模型动作词元的熵，选高熵样本给 GRPO，用专家纠正词元占比给模仿样本排序。式 (8) 的模仿权重在前 200 步从 0.5 衰减至 0.05。式 (4) 写的是归一化位移误差，原文没给出四项奖励合并时该项的符号或权重。
3. §V 表 I 的 R2R / RxR 未见场景成功率为 69.9% / 68.0%。表 II 只在 R2R 消融。第三阶段继续纯模仿为 68.1%，用 GRPO 为 67.5%，联合训练为 68.7%，叠加纠错排序为 69.9%。
4. §V-A、§V-C 的 Go2 实验在花园、办公室分别采集 10 条轨迹微调。图 6 展示定性结果，相似门口可能导致误入、绕路或提前终止。

**对 wiki 的映射：** [JOP-VLN 论文详情](../../wiki/entities/paper-joint-on-off-vln.md)

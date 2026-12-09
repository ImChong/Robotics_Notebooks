# LuBan：用已学动力学与对抗先验优化四足多步态 | LuBan: Learned-Dynamics Unrolled Backpropagation with Adversarial Natural-Gait Priors for Quadruped Locomotion

- **原文：** [arXiv:2612.08572v1](https://arxiv.org/abs/2612.08572v1) · [PDF](https://arxiv.org/pdf/2612.08572v1) · [HTML](https://arxiv.org/html/2612.08572v1)，2026-12-05 提交。
- **作者、机构：** Leihong Xu、Kun Zhang、Zhaoyang Cai（通讯）、Lei Zhang；北京建筑大学。
- **核对范围：** PDF 全文 §§I–VI、图 1–7、表 I–V 和算法 1；PDF 未附独立附录。查对 arXiv 与作者发表线索，未确认公开 Qua 控制源码或权重。用户同批给出的人形运控仓单独核对，不作为本研究实现。
- **通读：** 已完成

| 证据 | 内容 |
|---|---|
| §III、算法 1 | 回放训练、连续梯度项、停止梯度隐对齐及 PPO 后的 32 步反传。 |
| §§IV–V 与表 IV/V | 仿真速度、高度、接触、地形对照和消融；种子固定、失败纳入速度与高度误差。 |
| §V-C 与图 1/6/7 | 自研 Qua 零样本迁移展示，固定控制增益；没有真机成功率表。 |

- **对 wiki 的映射：** [LuBan 四足多步态控制](../../wiki/entities/paper-luban-quadruped.md)

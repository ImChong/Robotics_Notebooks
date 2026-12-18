# IndoorUAV-v2: Benchmarking Indoor Vision-Language UAV Navigation at Larger Scale and Higher Fidelity

- **类型：** paper
- **作者：** Yu Liu、Bosijin Zhang、Hubert Lim、Xu Liu、Xida Liu、Manni Cui、Zhouhui Lian
- **机构：** 北京大学王选计算机研究所、华中科技大学电子信息与通信学院。
- **原文：** [arXiv v1](https://arxiv.org/abs/2612.20084v1) · [PDF](https://arxiv.org/pdf/2612.20084v1)
- **核对范围：** arXiv v1 的 24 页正文 §§1–6 和随文附录 A–F，重点对照重建/数据、Algorithm 1、表 1–4、两赛道分母、碰撞和房间判据，以及附录的示例、训练与推理说明。
- **通读：** 已完成

## 核心摘录（归纳）

1. 10,000 个场景由 1,000 个实景扫描及 9,000 个合成场景组成；2DGS 外观与显式碰撞网格在同一度量坐标下进入 UE5。对 wiki 的映射：[核心原理](../../wiki/entities/paper-indooruav-v2.md#核心原理)。
2. 表 1 的 2,697,915 个 VLN 任务、3,078,444 个 VLA 任务由 691,120 条仿真轨迹派生。RoomSR 不等于终点欧氏阈值。对 wiki 的映射：[评测](../../wiki/entities/paper-indooruav-v2.md#评测)。
3. 表 3 的 NavMaster 与 GPT-6 Astra 共用 3,000 条长程子集；微调模型使用全部 8,000 条。即使 NavMaster 得分较高，仍有 63.81% 回合发生至少一次碰撞。对 wiki 的映射：[评测](../../wiki/entities/paper-indooruav-v2.md#评测)。

# DexWAM: Learning General Dexterous World Action Model from Egocentric Human Data

- **类型：** paper
- **机构：** 清华大学、生数科技
- **原文：** [arXiv 2612.09718v1](https://arxiv.org/abs/2612.09718v1) · [HTML](https://arxiv.org/html/2612.09718v1) · [PDF](https://arxiv.org/pdf/2612.09718v1)
- **项目页：** https://zhaorw02.github.io/DexWAM/
- **代码：** https://github.com/zhaorw02/DexWAM
- **核对范围：** 2612.09718v1，18 页；方法、实验、局限与随文附录，重点见下列对应页。
- **通读：** 已完成

## 核心摘录

1. §3–4 将手腕相对运动与手指动作分开建模，并把相机外参作为条件，避免把相机运动和操作者运动混作同一目标。目标机器人后训练仍需要该机器人示范。部署侧的 RTC 用于缓解相邻动作块换块时的跳变。 对 wiki 的映射：[详情](../../wiki/entities/paper-dexwam.md#核心原理)。
2. §5 与附录：五项真机任务使用相同的目标任务机器人数据对照 π0.5 与 OpenWAM-α；表 3 完整预训练数据在堆叠布局、翻转物体和抓取背景变化下分别达 100%、20%、40% 完整成功。超过 5 万小时属于人类数据，不是机器人示范；不同尺寸物体翻转仍难。比较数据效率时固定机器人示范数，并分开记录部分与完整成功。 对 wiki 的映射：[详情](../../wiki/entities/paper-dexwam.md#评测)。
3. 作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。 HF 文件 dexwam_pretrained.pt 是预训练权重，不代表已发布完整人类数据或所有真机任务权重。 对 wiki 的映射：[详情](../../wiki/entities/paper-dexwam.md#工程实践)。
4. **表 2 固定示范数：** 同为 50 条目标任务机器人示范，叠放成功率为 80%（人类数据预训练）与 30%（无该预训练）；不要把这组结果与布局 OOD 或表 3 的指标合并。对 wiki 的映射：[对比与消融](../../wiki/entities/paper-dexwam.md#对比与消融)。

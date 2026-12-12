# Frame-Coded Legged Locomotion（arXiv:2609.10273）

- **核对范围：** [arXiv 2609.10273v1 PDF](https://arxiv.org/pdf/2609.10273v1)，共 11 页；核对正文有限帧、删失鲁棒性、随机帧阈值及证明与参考文献。
- **通读：** 已完成

> 来源归档（ingest）

- **标题：** 噪声地形上的帧编码腿式运动理论
- **英文标题：** Frame-Coded Legged Locomotion over Noisy Terrain
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.10273>
- **PDF：** <https://arxiv.org/pdf/2609.10273>
- **开源：** 截至入库日 **未见** 官方仓库（步骤 2.5：项目页/arXiv 未给出可运行代码链接）。
- **入库日期：** 2026-09-14
- **策展索引：** [wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md](../blogs/wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md)

## 核心论文摘录

### 1) 多足接触帧编码

- 有限字母表 + 擦除噪声模型。
- **对 wiki 的映射：** [../../wiki/entities/paper-frame-coded-legged-locomotion-noisy-terrain.md](../../wiki/entities/paper-frame-coded-legged-locomotion-noisy-terrain.md)

### 2) 可恢复性/噪声放大/刚度极限

- 理论界限指导控制设计。
- **对 wiki 的映射：** [../../wiki/entities/paper-frame-coded-legged-locomotion-noisy-terrain.md](../../wiki/entities/paper-frame-coded-legged-locomotion-noisy-terrain.md)

### 3) 纯理论无真机策略

- 供分析与算法设计，非端到端 RL。
- **对 wiki 的映射：** [../../wiki/entities/paper-frame-coded-legged-locomotion-noisy-terrain.md](../../wiki/entities/paper-frame-coded-legged-locomotion-noisy-terrain.md)

## 步骤 2.5 开源核查

- 已检索 arXiv 摘要与常见项目页关键词（GitHub/code）；**未发现**可运行官方实现。
- 若后续发布代码，应同步 `sources/repos/` 与本 wiki 页「工程实践」与「源码运行时序图」。

## 当前提炼状态

- [x] 公众号周更 ingest 映射
- [x] wiki 实体页

## 复核补记 · 2026-12-12

- 阈值 R<q 建立在独立存活接触概率 q 及随机高斯帧的模型上，原文给出的是渐近无噪声恢复与剩余噪声下放大关系，不是机器人越障通过率。
- 写明体级指令维数、剩余接触、误差模型及非零刚度假设；非独立滑移、地面非线性和驱动饱和不能直接套用推导。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-frame-coded-legged-locomotion-noisy-terrain.md)。

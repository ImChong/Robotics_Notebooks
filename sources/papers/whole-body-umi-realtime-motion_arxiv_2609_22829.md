# Whole-Body UMI（arXiv:2609.22829）

- **通读：** 已完成
- **核对范围：** [arXiv 2609.22829v2 正文](https://arxiv.org/html/2609.22829v2)：§I–V、表 I–VI 及参考文献；HTML 快照 SHA-256 `7fdad7539ecd112dbfb19f95a076b53b1350089ac6b848b8635276b3d5f24489`。未运行仿真、训练或硬件。
- **原文口径：** 仿真表 VI 按方法对同一条搁板抓放轨迹重复 100 次，不是 100 条独立示范。真机仅测试所提层级，每项用 200 条 UMI 任务示范训练末端策略；关抽屉 9/10、分层搁板抓放 8/10、投球 3/10、走动抓放 4/10。4090 上 64/104 ms 是两级平均推理时延，不能合成机械臂端到端闭环时延。
- **公开实现边界：** 原文列出的独立组件不等于发布完整方法；未确认可运行的官方 WB-UMI 实现。

> 来源归档（paper）

- **标题：** Whole-Body UMI: Transferring UMI Manipulation Skills to Humanoid Whole-Body Manipulation via Real-Time Motion Generation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.22829>
- **PDF：** <https://arxiv.org/pdf/2609.22829>
- **入库日期：** 2026-09-28
- **一句话说明：** 扩散策略预测 UMI 末端轨迹；独立实时全身生成器转参考；G1 异步层级闭环。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-28）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)
2. **机制：** Decouple task diffusion on EE + real-time whole-body motion generator.

**对 wiki 的映射**

- [paper-whole-body-umi-realtime-motion](../../wiki/entities/paper-whole-body-umi-realtime-motion.md)

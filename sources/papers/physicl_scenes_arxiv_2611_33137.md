# Physicl Scenes: An Artist-created 3D Dataset for Learning Perception and Action

- **作者：** Yueh-Cheng Liu、Snehal Jauhri、Matthias Nießner、Angela Dai。
- **机构：** 慕尼黑工业大学（Technical University of Munich）；场景由 Physicl 艺术家制作。
- **版本：** arXiv:2611.33137v1，2026-11-24（UTC）。
- **原文：** [arXiv](https://arxiv.org/abs/2611.33137v1) · [PDF](https://arxiv.org/pdf/2611.33137v1) · [HTML](https://arxiv.org/html/2611.33137v1)。
- **核对范围：** v1 正文 §§1–6、表 1–8、图 1–7；附录 A–F 的场景类型、资产处理、数据集对比、部件可供性、复现实验和深度/法向评测（含补充图表 A1–A8、A1–A5）。
- **通读：** 已完成
- **官方项目页：** [项目页归档](../sites/physicl_scenes.md)。
- **对 wiki 的映射：** [Physicl Scenes](../../wiki/entities/paper-physicl-scenes.md)。

## 原文核对索引

- §3.1 与表 1：住宅、公共建筑内部及室外三类；567,506 是摆放实例数，约 115K 才是资产数。
- §§3.2–3.3、附录 B/D/E.4：艺术家负责建模与布置；尺度、PBR、可碰撞和物理属性经处理，仿真示范是专家规划再闭环筛选的结果，并非人工采集或 6,499 场景全覆盖。
- §§4.1–4.3、表 3–5：内在分解、实例分割、重建的训练和测试数据口径不同；作者没有主张每个指标都改进。
- §4.4、表 6–8：分开阅读混合规划移动取放、ScanNet++ 场景的 real-to-sim 抓取，以及可供性监督消融。都不是上线真机成绩。
- §5：人工扩展昂贵；静态场景、刚体、有限任务；部件可供性标签与具体任务意图并不总一致。

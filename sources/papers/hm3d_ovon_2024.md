# HM3D-OVON（2024）

> 来源归档 — Light Origins Tech Blog ingest（LightNav-0：以规模化 Real2Sim2Real 实现零样本通用导航）

- **标题：** Open-Vocabulary Object Goal Navigation with Embodied Foundation Models
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2409.14296>
- **PDF：** <https://arxiv.org/pdf/2409.14296>
- **Tech Blog：** <https://www.lightorigins.com/blog/lightnav-0>
- **入库日期：** 2026-09-21
- **一句话说明：** HM3D 上开放词汇目标导航设定；LightNav-0 十项单目评测之一。

## 开源状态

- **待核实**（步骤 2.5，2026-09-21）

## 核心摘录

1. **引用上下文：** [lightorigins_lightnav_0_2026-09-01.md](../blogs/lightorigins_lightnav_0_2026-09-01.md)
2. **导读：** LightNav 跨任务泛化评测矩阵中的 ObjectNav 轴。

## 对 wiki 的映射

- [paper-hm3d-ovon](../../wiki/entities/paper-hm3d-ovon.md)
- [3 篇技术地图](../../wiki/overview/lightorigins-3blogs-technology-map.md)

## 版本化原文复核

- **原文：** <https://arxiv.org/pdf/2409.14296v1>
- **核对范围：** §III–VI、表 I–VI 的三种划分、噪声试验与定性例子。
- **通读：** 已完成

拆分 VAL SEEN、VAL SEEN SYNONYMS、VAL UNSEEN 且保持房间划分和停止规则；在同一划分内同时记录 SR 与 SPL，不把类别、语言和环境换成同一项变量。

表 III 的 DAgRL+OD 在全新类别集为 37.1% SR / 19.9% SPL，已见类别 SR 最高反而是 DAgRL 的 41.3%。这些是 Habitat 上的模拟导航结果，不是多机器人或真机数据。

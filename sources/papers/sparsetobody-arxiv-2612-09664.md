# SParseToBody: Automated Loco-Manipulation Generation via Agentic Sparse Whole-Body Control

- **作者：** Chongyang Xu、Zipeng Ye、Yuchen Xie、Ziliang Feng。
- **机构：** 四川大学、美团；第一作者工作在美团 LongCat 实习期间完成。
- **版本：** arXiv:2612.09664v1，2026-12-06。[原文 PDF](https://arxiv.org/pdf/2612.09664v1) · [HTML](https://arxiv.org/html/2612.09664v1)
- **项目页：** [SParseToBody](https://chongyang-99.github.io/SparseToBody/)；另见[页面与公开演示源码](../repos/sparsetobody-live-studio.md)。
- **核对范围：** v1 全文、图 2、表 II–III、算法 1 与阶段二计划；作者页、在线仿真源码和回放资产用于区分开放边界。
- **通读：** 已完成

## 摘录与映射

1. §III-A/B：冻结的低层控制跟踪骨盆、躯干朝向、双腕和双踝，并接收五指指令。任务计划先在物体坐标中表达，编译器再按人体形态修正和插值。对 wiki 的映射：[全身运动跟踪](../../wiki/methods/whole-body-motion-tracking.md)。
2. §III-C、算法 1：仿真记录触发内层连续修正或外层计划改写，之后从起点重放以验收。对 wiki 的映射：[SParseToBody](../../wiki/entities/paper-sparsetobody.md)。
3. §§IV–V：表 III 的 52/52 是预定技能与四种仿真机型的组合；12 机是一个共同场景。VLA 蒸馏和真机迁移没有在这版完成。对 wiki 的映射：[移动操作](../../wiki/tasks/loco-manipulation.md)。

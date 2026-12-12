# Härkegård：约束最小二乘控制分配

- **正式来源：** O. Härkegård, *Efficient Active Set Algorithms for Solving Constrained Least Squares Problems in Aircraft Control Allocation*, IEEE CDC 2002，[作者原文 PDF](https://research.harkegard.se/papers/cdc2002_ca.pdf)。
- **通读：** 已完成
- **核对范围：** 作者 PDF 全 6 页，含公式 (1)–(5)、§3 主动集与 §4 仿真；原文件 SHA-256 001230ad48f85278b094ee82b2bec5f86bf6b337961b8988efaa4e138414f2bb。本页仅使用一般凸控制分配的数学，不迁移论文特定平台参数或时限。
- **源码核对：** 作者 QCAT [模型和接口说明](https://research.harkegard.se/qcat/intro.html)、[sls_alloc 完整源码](https://research.harkegard.se/qcat/qcat/sls_alloc.html) 与 [wls_alloc](https://research.harkegard.se/qcat/qcat/wls_alloc.html)，不声称部署或实测。
- **边界：** 顺序最小二乘先保证最小任务残差；加权单目标只在极限条件下趋向顺序目标。源码迭代上限仍取决于外部配置。

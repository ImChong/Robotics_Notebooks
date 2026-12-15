# Basilisk 几何 VOF 与静态液滴测试

- **类型：** 官方源码与可运行测试。
- **代码入口：** [静态液滴 spurious.c](https://basilisk.fr/src/test/spurious.c)。`main` 配置密度、黏度、张力与网格，`init` 初始化圆形界面，`logfile` 记录寄生速度与形状误差。
- **上游实现：** [vof.h](https://basilisk.fr/src/vof.h) 重构并输运体积分数；[tension.h](https://basilisk.fr/src/tension.h) 表面张力与毛细时间步；[centered.h](https://basilisk.fr/src/navier-stokes/centered.h) 压力投影；可选 [conserving.h](https://basilisk.fr/src/navier-stokes/conserving.h) 使速度与相输运相容。
- **通读：** 已完成
- **核对范围：** 2026-12-15 从上述文件官方 raw 入口读取源码，按测试入口和 include 的事件回调静态核对，未运行求解器。
- **实施边界：** 静态液滴测试针对平衡力误差。Hysing 的上升气泡是独立的定量耦合基准，其原始参考解来自其他方法。

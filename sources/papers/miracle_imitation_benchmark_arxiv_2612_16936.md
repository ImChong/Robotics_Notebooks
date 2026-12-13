# MIRACLE: A Benchmark for Robot Imitation from Actionless Demonstrations under Embodiment Shift

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.16936v1) · [PDF](https://arxiv.org/pdf/2612.16936v1) · [HTML](https://arxiv.org/html/2612.16936v1) · [作者资料](https://github.com/Alonso94/MIRACLE) · [Alfa-d 评测基线固定版本](https://github.com/Alonso94/Alfa-d/tree/a11e55fc6f24a56f8cbdce36e55e9f611ea2bd2f) · [固定源码快照](https://github.com/Alonso94/MIRACLE/tree/9290b1532f8c2643ac839e9bc3d6f22e6a1687bb)
- **通读：** 已完成
- **范围：** arXiv v1 正文与相关实验附录，重点核对§VII 与真机评分口径。
- **作者/维护方：** Ali Younes、Vignesh Prasad、Davide Tateo、Georgia Chalvatzaki（达姆施塔特工大 PEARL Lab、Hessian.AI、隆德大学）。

## 核对记录

- 方法：用不同控制接口与分级初始状态构造任务—机体组合，在仿真训练并校准 point-mass 的任务空间接口；再把固定策略移到 Franka，不在真机更新权重。
- 实验或发布证据：主评测 600 次 Franka 试验；到达任务 300/300 指至少进入目标区一次，不要求终点停留。FixColour 的部分仿真满分检查点在真机得 0.00–0.70；另有 120 次应力测试未计入主评测。
- 边界：接触结果受物体初始朝向和摩擦等影响。开放评测和参考基线不自动覆盖真实工位配置。

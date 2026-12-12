# Optimization-based Locomotion Planning, Estimation, and Control Design for the Atlas Humanoid Robot

- **类型：** 期刊论文
- **作者：** Scott Kuindersma、Robin Deits、Maurice Fallon、Andrés Valenzuela、Hongkai Dai、Frank Permenter、Twan Koolen、Pat Marion、Russ Tedrake。
- **发表：** Autonomous Robots 40(3), 429–455 (2016)，DOI [10.1007/s10514-015-9479-3](https://doi.org/10.1007/s10514-015-9479-3)。
- **原文：** [爱丁堡大学归档的作者稿 PDF](https://www.pure.ed.ac.uk/ws/portalfiles/portal/20203783/15_kuindersma_ar.pdf)；[MIT 开放存档记录](https://dspace.mit.edu/entities/publication/6cb6cad7-9288-419c-aa5a-cc44744f2e91)。爱丁堡文件 47 页（含封页），SHA-256 `bf4418fc54e63b0b994e2fbe5b0b1d39df31f0e6ca32fbbb4c5b044620868189`。
- **通读：** 已完成
- **核对范围：** 作者稿 §§1–8：Atlas 平台、足步可行区域与混合整数规划、质心动力学全身规划、时变 LQR 代价构成与全身 QP、关节控制、异步状态估计、真机与仿真实验及局限。图 6 的估计/规划/控制接口、表 2 的时延口径及图 9–15 的不同实验条件单独核对。
- **代码范围：** §6 指向 Drake 的规划/控制与仿真示例；核对 [Drake 历史 MATLAB 快照](https://github.com/RobotLocomotion/drake/tree/d7f3c011d37d471d7b9293ecf2066c98d88b2a05) 的 `drake/examples/Atlas/runAtlasWalking.m`、`drake/matlab/systems/robotInterfaces/@Biped/` 下的 `runWalkingDemo.m` 与 `simulateWalking.m`。图中的源码时序仅对应这个仿真入口，依赖 MATLAB、Gurobi 和 LCMGL；没有执行，不是当年实机完整部署或其精确版本。

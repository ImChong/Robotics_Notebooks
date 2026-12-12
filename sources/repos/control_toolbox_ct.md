# Control Toolbox（ct） 一手资料

> 来源归档（repo / 官方文档）

- **标题：** Control Toolbox（ct）
- **类型：** repo
- **链接：** <https://github.com/ethz-adrl/control-toolbox>
- **入库日期：** 2026-11-03
- **线索来源：** [wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md](../blogs/wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md)
- **许可（核查）：** BSD-2-Clause（README：BSD-2 clause license；仓库根目录未见独立 LICENSE 文件）
- **最近提交：** 2021-07-05
- **论文 / 文档：** Giftthaler 等，The Control Toolbox - An Open-Source C++ Library for Robotics, Optimal and Model Predictive Control（ICRA 2018，arXiv:1801.04290，已核对标题）
- **沉淀到 wiki：** [`wiki/entities/control-toolbox-ct.md`](../../wiki/entities/control-toolbox-ct.md)

## 一手描述（README / 官方文档）

README：efficient C++ library for control, estimation, optimization and motion planning in robotics；求解器列表含 Classical Single Shooting、iLQR/iLQG、Multiple-shooting iLQR、GNMS、Direct Multiple Shooting 等；可用于大规模最优控制问题的 MPC 求解。

## 固定版本一手资料复核

- **源码快照：** [7d36e42f](https://github.com/ethz-adrl/control-toolbox/tree/7d36e42ff665c9f4b6c5f3e4ddce04a0ab41628a)。
- **通读：** 已完成
- **核对范围：** [README.md](https://github.com/ethz-adrl/control-toolbox/blob/7d36e42ff665c9f4b6c5f3e4ddce04a0ab41628a/README.md)、[ct_core/examples/src/DampedOscillatorCustomController.cpp](https://github.com/ethz-adrl/control-toolbox/blob/7d36e42ff665c9f4b6c5f3e4ddce04a0ab41628a/ct_core/examples/src/DampedOscillatorCustomController.cpp)、[ct_optcon/examples/DMS.cpp](https://github.com/ethz-adrl/control-toolbox/blob/7d36e42ff665c9f4b6c5f3e4ddce04a0ab41628a/ct_optcon/examples/DMS.cpp)、[ct_optcon/examples/KalmanFiltering.cpp](https://github.com/ethz-adrl/control-toolbox/blob/7d36e42ff665c9f4b6c5f3e4ddce04a0ab41628a/ct_optcon/examples/KalmanFiltering.cpp)，以覆盖本节点描述的功能边界为限；未构建、执行或连接设备。
- **许可核对：** README 和示例代码头标注 BSD-2-Clause；固定根树没有独立 LICENSE 文件。
- **实现与复现边界：** DMS.cpp 组装优化问题并选择 IPOPT，KalmanFiltering.cpp 则走控制器、积分器与 EKF 闭环。可选后端及绘图依赖不是每个 CT 模块的通用前置条件。

# fzi-forschungszentrum-informatik/cartesian_controllers：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `f8aad776` 核对 `README.md`、`LICENSE`、8 个子包 `package.xml`、`cartesian_controller_simulation/config/controller_manager.yaml`、`cartesian_controller_base/src/cartesian_controller_base.cpp` 与 `cartesian_compliance_controller/src/cartesian_compliance_controller.cpp`
- **通读：** 已完成
- **核对的提交：** `f8aad77697802d9b9ca08d044b87ce58167e4bf9`
- **README：** https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers/blob/f8aad77697802d9b9ca08d044b87ce58167e4bf9/README.md
- **维护方短描述：** A set of Cartesian controllers for the ROS1 and ROS2-control framework.
- **文档段落：** 入门指引、引用信息
- **核对结论：** 该仓库（默认分支 `ros2`，BSD-3-Clause 许可）为 `ros2_control`（另有 `ros1` 分支）提供一套面向关节位置或速度接口的笛卡尔空间运动、力控与柔顺控制器套件，包含 `cartesian_controller_base`、`cartesian_motion_controller`、`cartesian_force_controller`、`cartesian_compliance_controller`、`cartesian_controller_handles`、`cartesian_controller_utilities`、`cartesian_controller_simulation`（集成 MuJoCo 仿真）与 `cartesian_controller_tests` 共 8 个 `ament_cmake` 包。核心基类 `CartesianControllerBase` 通过 `kdl_parser` 解析 URDF 运动学链并借助 `pluginlib` 加载逆运动学求解器（默认 `forward_dynamics`，基于虚拟孪生前向动力学积分生成无延迟关节位置/速度指令）；`CartesianComplianceController` 多重继承运动与力控基类，在每次 `update()` 中将空间弹簧力与力/力矩传感器误差叠加为净力向量并执行内部仿真子步迭代。编译与运行时依赖 `rclcpp`、`controller_interface`、`hardware_interface`、`pluginlib`、`kdl_parser`、`realtime_tools` 等 ROS2 包，不包含末端碰撞检测模块。
- [README.md](https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers/blob/f8aad77697802d9b9ca08d044b87ce58167e4bf9/README.md)
- [cartesian_controller_base/src/cartesian_controller_base.cpp](https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers/blob/f8aad77697802d9b9ca08d044b87ce58167e4bf9/cartesian_controller_base/src/cartesian_controller_base.cpp)
- [cartesian_compliance_controller/src/cartesian_compliance_controller.cpp](https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers/blob/f8aad77697802d9b9ca08d044b87ce58167e4bf9/cartesian_compliance_controller/src/cartesian_compliance_controller.cpp)
- [cartesian_controller_simulation/config/controller_manager.yaml](https://github.com/fzi-forschungszentrum-informatik/cartesian_controllers/blob/f8aad77697802d9b9ca08d044b87ce58167e4bf9/cartesian_controller_simulation/config/controller_manager.yaml)

# HKUST-Aerial-Robotics/EPSILON：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HKUST-Aerial-Robotics/EPSILON
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`core/*/package.xml`、`app/planning_integrated/package.xml`、`app/planning_integrated/launch/test_ssc_with_eudm_ros.launch` 与 `app/planning_integrated/src/test_ssc_with_eudm.cc`。
- **通读：** 已完成
- **核对的提交：** `155f1b1c4dae3ae29287d5b0b967d7d6ce230c73`
- **README：** https://github.com/HKUST-Aerial-Robotics/EPSILON/blob/155f1b1c4dae3ae29287d5b0b967d7d6ce230c73/README.md
- **核对结论：** 该仓库虽托管于 HKUST-Aerial-Robotics 组织名下，但实际内容为 IEEE T-RO 2021 自动驾驶规划系统论文 *EPSILON: An Efficient Planning System for Automated Vehicles in Highly Interactive Environments* 的官方 C++/ROS1 代码与轻量级多智能体仿真器。系统通过 `catkin_make` 构建，核心由物理仿真器（`phy_simulator`）、前向仿真与运动预测（`forward_simulator`、`motion_predictor`）、语义地图管理（`semantic_map_manager`）、行为决策（`eudm_planner` / `behavior_planner`）与时空语义走廊轨迹规划（`ssc_planner`）组成，并由 `aux_tools/src/terminal_server.py` 提供基于 Pygame 的交通参与者交互控制。集成入口 `app/planning_integrated/src/test_ssc_with_eudm.cc` 将 `RosAdapter` 地图更新回调绑定至 `EudmPlannerServer`（20 Hz），再将行为决策更新回调推送至 `SscPlannerServer`（20 Hz），底层二次规划求解依赖 OOQP、参数配置使用 Protobuf。仓库根级声明 MIT 许可（各 ROS 子包 `package.xml` 多保留 `TODO` 或 `BSD` 占位），README 标注在 Ubuntu 16.04（ROS Kinetic）与 18.04（ROS Melodic）完成测试。
- [README.md](https://github.com/HKUST-Aerial-Robotics/EPSILON/blob/155f1b1c4dae3ae29287d5b0b967d7d6ce230c73/README.md)
- [app/planning_integrated/launch/test_ssc_with_eudm_ros.launch](https://github.com/HKUST-Aerial-Robotics/EPSILON/blob/155f1b1c4dae3ae29287d5b0b967d7d6ce230c73/app/planning_integrated/launch/test_ssc_with_eudm_ros.launch)
- [app/planning_integrated/src/test_ssc_with_eudm.cc](https://github.com/HKUST-Aerial-Robotics/EPSILON/blob/155f1b1c4dae3ae29287d5b0b967d7d6ce230c73/app/planning_integrated/src/test_ssc_with_eudm.cc)
- [core/behavior_planner/package.xml](https://github.com/HKUST-Aerial-Robotics/EPSILON/blob/155f1b1c4dae3ae29287d5b0b967d7d6ce230c73/core/behavior_planner/package.xml)

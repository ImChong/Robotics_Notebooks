# Robotics-STAR-Lab/REMANI-Planner：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Robotics-STAR-Lab/REMANI-Planner
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`LICENSE`、各子功能包 `package.xml`、`mm_controller/src/mm_controller_node.cpp`、`remani_planner/plan_manage/launch/exp0.launch`、`remani_planner/plan_manage/launch/run_in_sim.launch` 与 `remani_planner/plan_manage/launch/advanced_param_sim.xml`。
- **通读：** 已完成
- **核对的提交：** `2ddc9b2b6383855de9724c706d847a6f1adab9d1`
- **README：** https://github.com/Robotics-STAR-Lab/REMANI-Planner/blob/2ddc9b2b6383855de9724c706d847a6f1adab9d1/README.md
- **维护方短描述：** \[ICRA'24\] Real-time Whole-body Motion Planning for Mobile Manipulators Using Environment-adaptive Search and Spatial-temporal Optimization
- **文档段落：** 入门指引
- **核对结论：** 该仓库为 ICRA 2024 论文《REMANI-Planner》的官方 ROS 1 Noetic C++ 实现，面向移动操作臂（Mobile Manipulator）的实时全身运动规划，结合环境自适应路径搜索与时空轨迹优化。系统由规划核心 `remani_planner`（`plan_env`、`path_searching`、`mm_config`、`remani_planner_node`）、状态机控制器 `mm_controller`（`mm_controller_node`）、轻量仿真器 `mm_simulator`（`fake_mm`、`local_sensing` CUDA 深度/点云渲染、`map_generator`）与 `Utils/`（`mm_utils`、`quadrotor_msgs`、`rviz_plugins`）构成，通过 `exp0.launch` 等启动仿真并在 RViz 中以 `2D Nav Goal` 触发规划。顶层 `LICENSE` 与 README 声明 GPL-3.0 协议（部分子包保留 `LGPLv3`/`BSD` 或 `TODO`）；本次仅做静态源码与启动链路核对，未进行 catkin 编译或仿真运行验证。
- [mm_controller/src/mm_controller_node.cpp](https://github.com/Robotics-STAR-Lab/REMANI-Planner/blob/2ddc9b2b6383855de9724c706d847a6f1adab9d1/mm_controller/src/mm_controller_node.cpp)
- [remani_planner/plan_manage/launch/exp0.launch](https://github.com/Robotics-STAR-Lab/REMANI-Planner/blob/2ddc9b2b6383855de9724c706d847a6f1adab9d1/remani_planner/plan_manage/launch/exp0.launch)
- [remani_planner/plan_manage/launch/run_in_sim.launch](https://github.com/Robotics-STAR-Lab/REMANI-Planner/blob/2ddc9b2b6383855de9724c706d847a6f1adab9d1/remani_planner/plan_manage/launch/run_in_sim.launch)
- [remani_planner/plan_manage/launch/advanced_param_sim.xml](https://github.com/Robotics-STAR-Lab/REMANI-Planner/blob/2ddc9b2b6383855de9724c706d847a6f1adab9d1/remani_planner/plan_manage/launch/advanced_param_sim.xml)

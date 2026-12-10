# HKUST-Aerial-Robotics/Teach-Repeat-Replan：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `98505a7f74b13c8b501176ff838a38423dbef536` 下的 `README.md`、`LICENSE`、`global_planner/package.xml`、`local_replanner/local_replanner/package.xml`、`local_replanner/local_perception/package.xml`、`local_replanner/local_sensing/package.xml`、`global_planner/src/teach_repeat_planner.cpp` 与 `local_replanner/local_replanner/src/replanner_node.cpp`。
- **通读：** 已完成
- **核对的提交：** `98505a7f74b13c8b501176ff838a38423dbef536`
- **README：** https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan/blob/98505a7f74b13c8b501176ff838a38423dbef536/README.md
- **维护方短描述：** Teach-Repeat-Replan: A Complete and Robust System for Aggressive Flight in Complex Environments
- **核对结论：** 该仓库为四旋翼无人机“示教-复飞-重规划”（Teach-Repeat-Replan）自主竞速与复杂环境高速飞行系统的 ROS Kinetic（Ubuntu 16.04）开源实现，主仓库采用 GPLv3 协议（其中仿真子包 `simulation/state_machine` 标注 LGPLv3）。系统涵盖凸多面体飞行走廊生成（`polyhedron_generator`）、全局时空贝塞尔轨迹规划（`global_planner/src/teach_repeat_planner.cpp`）、基于局部 ESDF 地图的梯度带 B 样条在线重规划（`local_replanner/local_replanner/src/replanner_node.cpp`）以及 `so3_quadrotor_simulator` 仿真闭环，依赖 Mosek（学术许可）、OOQP（需 MA27）与 NLopt 求解器，并支持在 `local_sensing` 与 `polyhedron_generator` 中可选开启 CUDA 加速；实机部署（含 DenseSurfelMapping 与 VINS-Fusion）则维护在独立 `experiment` 分支。

## 已核对的关键文件

- [README.md](https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan/blob/98505a7f74b13c8b501176ff838a38423dbef536/README.md)
- [global_planner/src/teach_repeat_planner.cpp](https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan/blob/98505a7f74b13c8b501176ff838a38423dbef536/global_planner/src/teach_repeat_planner.cpp)
- [local_replanner/local_replanner/src/replanner_node.cpp](https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan/blob/98505a7f74b13c8b501176ff838a38423dbef536/local_replanner/local_replanner/src/replanner_node.cpp)
- [global_planner/package.xml](https://github.com/HKUST-Aerial-Robotics/Teach-Repeat-Replan/blob/98505a7f74b13c8b501176ff838a38423dbef536/global_planner/package.xml)

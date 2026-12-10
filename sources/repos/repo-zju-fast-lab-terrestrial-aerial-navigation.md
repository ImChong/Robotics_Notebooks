# ZJU-FAST-Lab/Terrestrial-Aerial-Navigation：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `b95ee3169b606ead6246dde092a836918ef3ef2b` 下通读 `README.md`、`LICENSE`、`src/run.sh`、`src/TIE_navigation/plan_manage/launch/kino_replan.launch`、`src/TIE_navigation/plan_manage/launch/kino_algorithm.xml`、`src/TIE_navigation/plan_manage/src/fast_planner_node.cpp`、`src/TIE_navigation/plan_manage/src/kino_replan_fsm.cpp`、`src/TIE_navigation/plan_manage/src/planner_manager.cpp` 与 `src/TIE_navigation/plan_manage/src/traj_server.cpp`。
- **通读：** 已完成
- **核对的提交：** `b95ee3169b606ead6246dde092a836918ef3ef2b`
- **README：** https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation/blob/b95ee3169b606ead6246dde092a836918ef3ef2b/README.md
- **维护方短描述：** An autonomous navigation framework that brings complete autonomy to terrestrial-aerial bimodal vehicles (TABVs)
- **文档段落：** 入门指引
- **核对结论：** 该仓库实现 IEEE RA-L 2022 论文《Autonomous and Adaptive Navigation for Terrestrial-Aerial Bimodal Vehicles》（TABV）的陆空双模态自主导航规划栈与配套仿真器。框架基于 ROS 1（`catkin_make`）、`Fast-Planner`、NLopt 与 `libarmadillo-dev`，通过 `src/run.sh` 启动 `plan_manage/launch/kino_replan.launch`，在 `fast_planner_node` 中运行五状态重规划有限状态机 `KinoReplanFSM` 与 `FastPlannerManager`，针对混合陆地滚动与空中飞行模态引入非完整约束（`BsplineOptimizer::NON_HOLONOMIC`）生成双模态 B 样条轨迹并由 `traj_server` 发布控制指令。全仓遵循 GPL-3.0 开源许可；其中 `src/uav_simulator/local_sensing/CMakeLists.txt` 含 CUDA `sm_75` 编译选项，需按实际 GPU 架构调整。

## 已核对的关键上游文件

- [src/run.sh](https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation/blob/b95ee3169b606ead6246dde092a836918ef3ef2b/src/run.sh)
- [src/TIE_navigation/plan_manage/launch/kino_replan.launch](https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation/blob/b95ee3169b606ead6246dde092a836918ef3ef2b/src/TIE_navigation/plan_manage/launch/kino_replan.launch)
- [src/TIE_navigation/plan_manage/src/kino_replan_fsm.cpp](https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation/blob/b95ee3169b606ead6246dde092a836918ef3ef2b/src/TIE_navigation/plan_manage/src/kino_replan_fsm.cpp)
- [src/TIE_navigation/plan_manage/src/planner_manager.cpp](https://github.com/ZJU-FAST-Lab/Terrestrial-Aerial-Navigation/blob/b95ee3169b606ead6246dde092a836918ef3ef2b/src/TIE_navigation/plan_manage/src/planner_manager.cpp)

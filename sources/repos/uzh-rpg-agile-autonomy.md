# uzh-rpg/agile_autonomy

> 来源归档

- **链接：** https://github.com/uzh-rpg/agile_autonomy
- **固定版本：** [958c0d22e11d28a4d73b627029cf62ef1a1a95ab](https://github.com/uzh-rpg/agile_autonomy/tree/958c0d22e11d28a4d73b627029cf62ef1a1a95ab)。
- **许可：** GPL-3.0。
- **核对范围：** README；`data_generation/agile_autonomy/launch/simulation.launch`、`src/agile_autonomy.cpp`；`planner_learning/test_trajectories.py`、`dagger_training.py`、`src/PlannerLearning/PlannerBase.py`、`models/plan_learner.py`。静态核对，未启动模拟器或真机。
- **评测入口：** 仿真 launch 启动仿真与轨迹节点；Python 测试入口读 YAML、加载 Trainer。PlannerBase 使用 ROS 的状态和深度输入，推理后发布 MultiTrajectory 给 C++ 轨迹节点。
- **发布边界：** README 提供预训练权重、ROS/Flightmare 仿真、数据采集与训练入口；需另装依赖及渲染组件。

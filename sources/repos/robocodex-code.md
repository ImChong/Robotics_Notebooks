# RoboCodeX-source/RoboCodeX_code

- **URL：** <https://github.com/RoboCodeX-source/RoboCodeX_code>
- **项目页：** <https://sites.google.com/view/robocodexplus>
- **通读：** 已完成
- **核对范围：** 通读 `RoboCodeX-source/RoboCodeX_code@d5b3f198` 的 `README.md`、`instruct_to_policy/scripts/eval_generated_code.py`、`instruct_to_policy/scripts/run_eval.sh` 与 `instruct_to_policy/scripts/run_cap_moveit_gazebo.py`。

## 运行入口核对

- **提交及入口：** [`RoboCodeX-source/RoboCodeX_code@d5b3f198`](https://github.com/RoboCodeX-source/RoboCodeX_code/tree/d5b3f198f081a999879bb9ade2128a56277fd58e) · [`instruct_to_policy/scripts/eval_generated_code.py`](https://github.com/RoboCodeX-source/RoboCodeX_code/blob/d5b3f198f081a999879bb9ade2128a56277fd58e/instruct_to_policy/scripts/eval_generated_code.py)、[`instruct_to_policy/scripts/run_cap_moveit_gazebo.py`](https://github.com/RoboCodeX-source/RoboCodeX_code/blob/d5b3f198f081a999879bb9ade2128a56277fd58e/instruct_to_policy/scripts/run_cap_moveit_gazebo.py)
- **核对结果：** 基于 ROS 1 Noetic + MoveIt + Gazebo；`run_eval.sh` 通过 `rosrun instruct_to_policy eval_generated_code.py` 读取生成代码与评测清单，构造 `TrueGroundingEnv` 与 `Evaluator` 执行仿真评测；同时包含 `franka_policy`、`grasp_detection` 与 `joint_prediction` 模块。
- **对应条目：** [RoboCodeX](../../wiki/entities/paper-agentic-2402-16117.md)

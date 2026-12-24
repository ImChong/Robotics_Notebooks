# ALORE 官方实现与底层 WBC 关联仓库

- **仓库：** <https://github.com/Zhihaibi/ALORE_Legged_Manipulator>（GPL-3.0）
- **固定提交：** [870e86d7976eb74b09507ffc12f237d4b09b869f](https://github.com/Zhihaibi/ALORE_Legged_Manipulator/tree/870e86d7976eb74b09507ffc12f237d4b09b869f)
- **低层相关仓：** [Interactive Navigation for Legged Manipulator，8c5ea5ce2e1e97392e1bf3c0302a73b8b4e26c12](https://github.com/Zhihaibi/Interactive-Navigation-for-legged-manipulator/tree/8c5ea5ce2e1e97392e1bf3c0302a73b8b4e26c12/low_level_WBC)
- **论文/项目：** [论文归档](../papers/alore-arxiv-2602-04214.md) · [官网归档](../sites/alore.md)
- **核对日期：** 2026-12-24
- **核对范围：** 两仓固定提交树（955 / 3587 文件树条目）及完整 README、LICENSE，ALORE 的 Training 任务注册、env/配置、低层模型、定制 RSL-RL actor/critic/估计器/GNN/PPO/runner，Simulation 入口/配置/ROS 桥及 FSM，Deployment B2/Z1 控制器、配置、FSM、视觉及地图入口；规划器 plan_manager 的任务回调、BnB/Hungarian、规划入口/launch，front/back-end/MPC 源码路径，底层关联仓 legged_gym 的训练/回放、B2Z1 config/env/rewards。下载与静态解析 36 个 ALORE Python 和 22 个低层 Python 文件均成功。未逐行审计 vendored SDK、第三方数学库/Isaac Gym、资产二进制、全部大型 C++ 优化细节；未启动仿真与真机。
- **通读：** 已完成

## 公开范围、训练与部署的实际接口

- README 给 Isaac Sim 4.5 / Isaac Lab 2.1（文字链接又指旧版）、ROS Noetic、Python 3.8；外部 Google Drive 的机器人/物体资产未独立下载运行，FoundationPose、Pinocchio、Livox、YOLO、DDR-opt 需外部配置依赖。README 含作者本地绝对路径，不能直接视为一次命令可跑。
- 训练任务注册为 `Isaac-Velocity-Flat-B2Z1MultiObjWBCGNNPLAN-Direct-v0`；注册字符串指向 `b2z1_multiobj_wbc_gnn_plan_env`，文件树实际为 `b2z1_multiobj_wbc_gnn_plan_env_train.py`，需对齐文件名；`env_cfg` 默认 3 环境、须为 3 的倍数、20 s、decimation 4、sim dt 0.005 s；RSL-RL flat 默认 6000 iter，与论文 900 环境和 10000 iter 区分。固定低层训练权重路径 `model_78000.pt` 是本机路径。
- 高层 actor 每步 70 维：关节角/角速度各 18、底座 roll/pitch 2 + 角速度 3、上次动作 9、物体速度目标 3、末端 SE(3) 7、物体 SE(3) 7、类别 3；当前观测及历史十帧拼 770。估计器 LSTM 从 11×70 回归三维速度，预测重复拼给 11 帧；GNN 128，与 actor 输入合计 931。GNN 通过训练侧 critic_obs 构图，15 维节点 / 7 维边、max 聚合、均值池、MLP；代码拓扑未含底座→末端直边，论文 Eq.8 有。不能据训练图代码假定公开 TorchScript 导出保留同样输入。
- 训练 PPO `PhysicActorCritic` 用共享 MLP 加两个 head（base 3 + arm 6），`Physic_ppo.py` 更新 MSE 估计器和策略；环境将 9 动作缩放截断（配置第二维横向速度裁剪为 0），`_apply_action()` 调冻结 WBC 但置低层后六臂维为零，以高层臂目标补足并设置关节位置。论文任务含 vx/vy/ωz 并不等于此公开配置允许横移。
- ROS 规划实发 `plan_manager.hpp` 的 `task_plan_callback` 默认调用 `solvePathWithGreedy()`，BnB 调用被注释；`solvePathWithBranchAndBound()` 使用固定 item_i→target_i、JPS 路长矩阵，`branch_and_bound.hpp` 贪心可行解是**上界**，剩余固定对距离和最近未访物距离构成下界；并非论文书面联合 Hungarian/Prim 与连续时间全局最优的默认执行。该差异需先澄清后复现 Table VII。
- 真机 `Deployment/object_arrangement_fsm.py` 将物体/目标 poses 发给 `/task_plan/poses`，收 `/task_plan/results`，通过 `/planner_start_pose`、`/planner_goal_pose` 和 marker 路径切换 WAIT→ROBOT_TRACKING→GRASPING→OBJECT_TRACKING→RELEASING。感知 `env_perception_auto/mocap.py` 发布 `/env_obs`，APRIL/YOLO 其他话题供规划；B2 控制器订阅 `/env_obs` 和 `/b2z1_control_data`，按 FSM 的跟踪状态取上层动作/底座速度，另向 Z1 发布 `arm_target_pos`，DDS `rt/lowcmd` 发送腿命令。主 while 循环高低层各一次，配置 0.02 s（名义 50 Hz），不宣称其真机运行低层网络为 200 Hz。低层输入为 799，输出 18；高层 770 入/9 出。真机高层代码对桌/箱物体平移写固定值、四元数置零、类别槽置零，需核对正式发布模型和观测修订，不能宣称每类部署完全使用论文位姿闭环。
- ALORE 固定树无 .pt/.pth/.onnx/.jit；配置请求 `B2Z1_78000_KP360_KD5.pt` 与 `physical_policy_vel_002.pt`，YOLO 另请求本机 `best.pt`；Simulation 指向本机 `model_5999.pt`，权重与精确训练配置未确认。相关低层仓 README 说明从 Visual WBC 修改、低层和上层分开训练；实际 B2Z1 config 799 入/18 出、decimation 4，`train.py` 通过 task_registry 启动 PPO。其公开文件树有 `low_level_WBC/logs/b2z1-low/kp_350_kd_5/model_0.pt` 和 `model_57000.pt`，不等同 ALORE 78000/KP360 配置，未验证权重兼容性。未运行下载模型或接入机器人。

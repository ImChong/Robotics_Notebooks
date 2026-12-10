---
type: entity
status: complete
project_id: repo-zhefan-xu-navrl
updated: '2026-12-10'
tags:
- repo
- github
summary: Zhefan-Xu/NavRL 是 IEEE RA-L 2025 动态环境安全避障导航框架 NavRL 的官方仓库，覆盖 OmniDrones/Isaac Sim PPO 训练、2D 快速演示与 ROS1/ROS2 安全护盾部署栈。
code: https://github.com/Zhefan-Xu/NavRL
repository_owner: Zhefan-Xu
original:
- ../../sources/repos/repo-zhefan-xu-navrl.md
sources:
- ../../sources/repos/repo-zhefan-xu-navrl.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/robot-state-estimation-workflow.md
---

# NavRL 仓库详情 | Zhefan-Xu/NavRL

## 一句话定义

`Zhefan-Xu/NavRL` 是 IEEE RA-L 2025 论文 *NavRL: Learning Safe Flight in Dynamic Environments*（`arXiv:2409.15634`）的官方代码库，提供从 Isaac Sim/OmniDrones 大规模并行速度策略训练到 ROS1（无人机）与 ROS2（四足机器狗）带安全屏障实时部署的完整链路。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PPO | Proximal Policy Optimization | 近端策略优化，`isaac-training/training/scripts/ppo.py` 基于 TorchRL 实现的导航策略算法 |
| GAE | Generalized Advantage Estimation | 广义优势估计，搭配 `ValueNorm` 与 `HuberLoss` 用于 PPO 价值与优势更新 |
| ESDF | Euclidean Signed Distance Field | 欧氏符号距离场，`map_manager` 维护的占据/距离地图之一，支撑射线投射与安全护盾 |
| MAVROS | MAVLink to ROS | ROS 与 PX4 飞控间的通信桥，`navigation.py` 通过其订阅里程计并下发速度/位置目标 |

## 为什么重要

在动态障碍物密集环境中，纯几何规划容易在复杂杂乱场中陷入局部极小，而纯端到端 RL 缺乏硬性碰撞安全保障。`NavRL` 将训练端（目标对齐局部坐标系下的 LiDAR 图像 + 动态障碍状态编码 + `IndependentBeta` 有界速度策略）与部署端（`onboard_detector` 动态检测 + `map_manager` 射线感知 + `rl_navigation/get_safe_action` 安全速度投影层）解耦并统一成跨无人机（PX4/Gazebo）与四足（Unitree Go2）可复用的速度控制范式。

## 核心机制与资料入口

- **Isaac Sim / OmniDrones 并行训练（`isaac-training/`）**：基于 `third_party/OmniDrones` 与 `Isaac Sim 2023.1.0-hotfix.1` 构建 `NavigationEnv`（`env.py`），内部使用 `RayCaster` 模拟激光雷达与静态/动态障碍场；`train.py` 通过 Hydra 加载 `cfg/train.yaml`，利用 `VelController(LeePositionController)` 将速度动作转为底层推力姿态控制，并用 TorchRL `SyncDataCollector` 收集多机样本更新 `PPO`。
- **多模态感知融合与目标对齐动作空间（`ppo.py`）**：`PPO` 分别用 3 层卷积网络编码 LiDAR 矩阵、MLP 编码动态障碍物状态（`[1, dyn_obs_num, 10]`），再与机体系自身状态拼接输入 256×256 MLP；`ProbabilisticActor` 输出 Beta 分布映射至 `[-action_limit, action_limit]` 的局部速度，最后经 `vec_to_world()` 变换为世界系速度指令。
- **ROS1 / ROS2 部署与安全护盾（`ros1/`、`ros2/`）**：以 `ros1/navigation_runner/scripts/navigation_node.py` 为例，启动 `Navigation`（`navigation.py`）后以 20 Hz 定时器并行查询 `map_manager/RayCast` 与 `onboard_detector/GetDynamicObstacles`，调用 `PPO` 生成原始速度 `cmd_vel_world`，再请求 `rl_navigation/get_safe_action`（`GetSafeAction` 服务）求解安全速度后发送至 `/mavros/setpoint_raw/local` 或仿真器 `/CERLAB/quadcopter/cmd_vel`。ROS2 侧则面向 Unitree Go2 与 `isaac-go2-ros2`。另在 `quick-demos/` 提供免 Isaac Sim 的 2D Matplotlib 演示脚本。

### 项目流程

```mermaid
flowchart LR
    Sim["Isaac Sim 2023.1.0-hotfix.1 + OmniDrones"] --> Env["NavigationEnv (RayCaster + 静态/动态障碍)"]
    Env --> Train["isaac-training/training/scripts/train.py (PPO + VelController)"]
    Train --> Ckpt["策略检查点 navrl_checkpoint.pt"]
    Ckpt --> Demo["quick-demos/ (2D 预训练演示)"]
    Ckpt --> ROS["ROS1 (PX4/Gazebo) / ROS2 (Go2) navigation_runner"]
    ROS --> Shield["map_manager + onboard_detector -> GetSafeAction 安全速度输出"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Node as "navigation_node.py (Navigation)"
    participant Map as "map_manager & onboard_detector"
    participant Policy as "PPO (ppo.py)"
    participant Safe as "rl_navigation/get_safe_action"
    participant Ctrl as "MAVROS / 仿真底盘"

    Node->>Policy: "init_model() 加载 navrl_checkpoint.pt"
    loop "20 Hz ROS Timer (control_callback / raycast / dyn_obs)"
        Node->>Map: "服务调用 RayCast 与 GetDynamicObstacles"
        Map-->>Node: "静态射线距离与动态障碍位置/速度/尺寸"
        Node->>Policy: "传入构造好的 TensorDict 观测"
        Policy-->>Node: "输出目标速度 cmd_vel_world"
        Node->>Safe: "请求 GetSafeAction(pos, vel, obstacles, raypoints)"
        Safe-->>Node: "返回安全修正速度 safe_cmd_vel_world"
        Node->>Ctrl: "发布 PositionTarget 或 TwistStamped 指令"
    end
```

> 图依据：基于 `isaac-training/training/scripts/train.py`、`ppo.py`、`env.py` 及 `ros1/navigation_runner/scripts/navigation_node.py` 与 `navigation.py` 的实际实现整理。

## 工程实践

- **仿真器版本严格绑定**：`README.md` 明确要求训练阶段必须使用 **Isaac Sim `2023.1.0-hotfix.1`**（通过旧版容器拷贝并配置 `ISAACSIM_PATH` 后运行 `isaac-training/setup.sh`），不同版本会导致 OmniDrones 与 `omni.isaac.orbit` 接口不兼容；仅部署可运行 `setup_deployment.sh` 创建最小 `NavRL` Conda 环境。
- **ROS1 与 ROS2 工作空间隔离**：`ros1/` 使用 `catkin_make` 并需把 `gazeboSetup.bash` 路径指向 `catkin_ws/src/ros1/uav_simulator/`；`ros2/` 使用 `colcon build --symlink-install` 并配合外部仓库 `Zhefan-Xu/isaac-go2-ros2`（若是旧版 `ros2 foxy` 需切换 `ros2-foxy` 分支）。
- **跨包许可证差异**：根目录 `LICENSE` 与 `ros1/*/package.xml` 声明 **MIT**，而 `ros2/` 下的 `map_manager`、`navigation_runner` 与 `onboard_detector` 的 `package.xml` 声明 **Apache License 2.0**。

## 局限

本页面是在固定提交 `3725bcc2e7c1` 下的静态代码核对结果，未在本地安装 Isaac Sim `2023.1.0-hotfix.1` 或 ROS1/ROS2 运行训练、Gazebo 仿真与真机飞行测试，未实际验证动态避障成功率与计算耗时。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/Zhefan-Xu/NavRL)
- [核对的 README](https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/README.md)
- [训练入口 train.py](https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/isaac-training/training/scripts/train.py)
- [PPO 网络与更新 ppo.py](https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/isaac-training/training/scripts/ppo.py)
- [ROS1 导航节点 navigation.py](https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/ros1/navigation_runner/scripts/navigation.py)
- [档案与版本信息](../../sources/repos/repo-zhefan-xu-navrl.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

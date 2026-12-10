---
type: entity
status: complete
project_id: repo-rongbohou-px4-fast-planner
updated: '2026-12-10'
tags:
- repo
- github
summary: rongbohou/px4_fast_planner 的独立仓库级详情；梳理 PX4 SITL、MAVROS 与 ego-planner-swarm 在 ROS1 Noetic 下的 launch 集成链路及 Python 桥接节点实现。
code: https://github.com/rongbohou/px4_fast_planner
repository_owner: rongbohou
original:
- ../../sources/repos/repo-rongbohou-px4-fast-planner.md
sources:
- ../../sources/repos/repo-rongbohou-px4-fast-planner.md
related:
- ../methods/robot-navigation-workflow.md
- ../methods/trajectory-optimization.md
---

# px4_fast_planner 仓库详情 | rongbohou/px4_fast_planner

## 一句话定义

`rongbohou/px4_fast_planner` 是面向 Ubuntu 20.04 与 ROS1 Noetic 将开源无人机轨迹规划器 `ego-planner-swarm` 接入 PX4 飞控、MAVROS 与 Gazebo 深度相机仿真的集成与桥接功能包。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PX4 | PX4 Autopilot | 开源无人机飞控固件，本仓库支持 Gazebo SITL 仿真与实机 MAVROS 接入 |
| SITL | Software-in-the-Loop | 软件在环仿真，通过 `px4/posix_sitl.launch` 联合 Gazebo 验证避障飞行 |
| MAVROS | MAVLink to ROS Bridge | ROS 与 PX4 飞控间通信节点，负责接收 `/mavros/setpoint_raw/local` 并回传里程计 |
| TF | Transform Library | ROS 坐标变换系统，`camera_pose_publisher.py` 据此提取相机位姿供建图使用 |

## 为什么重要

`ego-planner-swarm` 默认依赖定制的伪仿真器与四旋翼控制消息（`quadrotor_msgs/PositionCommand`），直接迁移到 PX4 飞控或 Gazebo 仿真环境时面临坐标变换定义不一致、Offboard 起飞状态机缺失及控制话题格式不兼容等工程障碍。该仓库提供了一套可复用的 launch 编排、深度相机 SDF 模型与 Python 话题转换节点，打通了 PX4 SITL 闭环自主避障链路。

## 核心机制与资料入口

仓库默认分支为 `dev`，采用 MIT 协议开源。自身 `CMakeLists.txt` 未编译新的 C++ 可执行文件，主要通过三层组件串联外部 `ego_planner`、`px4` 与 `mavros` 包：

1. **仿真与飞控启动编排（`launch/`、`models/`、`worlds/`）**：
   - `launch/px4_ego_planner.launch` 作为总入口：发布 `world -> map` 与 `base_link -> camera_link` 静态 TF；拉起 `mavros.launch`（启动 PX4 `posix_sitl.launch` 配合 `iris_depth_camera` SDF 与 `outdoor_village.world`，以及 MAVROS 节点）；随后拉起 `px4_ego_planner_core.launch` 与 `rviz_ego.launch`。
   - `px4_ego_planner_core.launch` 加载 `ego_algorithm.xml` 启动 `ego_planner_node`、`traj_server` 与 `waypoint_generator`，将 `/mavros/local_position/odom`、`/camera/pose` 与 `/camera/depth/image_raw` 映射为规划器输入。
   - 同时提供 `run_ego_planner_data_player.sh` 与 `run_ego_planner_record_bag_data.sh` 用于 rosbag 回放与全话题录制。
2. **Python 桥接与控制节点（`scripts/`）**：
   - `scripts/camera_pose_publisher.py`：以 30Hz 查询 `world -> camera_link` TF 变换并发布 `geometry_msgs/PoseStamped` 到 `/camera/pose`，供 `ego_planner` 栅格建图定位深度图。
   - `scripts/offboard_node.py`：在未启用几何控制器（`use_geo_controller=false`）时运行，循环向 `/mavros/setpoint_raw/local` 发送初始目标点 `(0, 0, 2)`，调用 `/mavros/cmd/arming` 解锁并切换 `OFFBOARD` 模式，到达并偏离阈值后置位退出接管。
   - `scripts/trajectory_msg_converter.py`：订阅 `planning/ref_traj`（`quadrotor_msgs/PositionCommand`），同时转换为 `trajectory_msgs/MultiDOFJointTrajectory`（发布至 `command/trajectory` 供几何控制器）和 `mavros_msgs/PositionTarget`（发布至 `/mavros/setpoint_raw/local` 驱动 PX4）。

### 仿真与控制链路流程

```mermaid
flowchart LR
    A["Gazebo (iris_depth_camera) + PX4 SITL"] --> B["MAVROS (/mavros/local_position/odom + state)"]
    B --> C["camera_pose_publisher.py (TF -> /camera/pose)"]
    A --> D["ego_planner_node + traj_server (/planning/ref_traj)"]
    C --> D
    D --> E["trajectory_msg_converter.py"]
    E --> F["/mavros/setpoint_raw/local -> PX4 执行"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Launch as "px4_ego_planner.launch"
    participant Mavros as "PX4 SITL & MAVROS"
    participant CamPub as "camera_pose_publisher.py"
    participant Ego as "ego_planner_node & traj_server"
    participant Offboard as "offboard_node.py"
    participant Conv as "trajectory_msg_converter.py"

    Launch->>Mavros: 启动 posix_sitl 与 mavros 节点
    Launch->>Offboard: 启动解锁与 OFFBOARD 悬停状态机 (z=2m)
    Launch->>CamPub: 启动 30Hz TF 监听 (world -> camera_link)
    Launch->>Ego: 加载 ego_algorithm.xml 并订阅里程计/深度/相机位姿
    loop 控制闭环
        CamPub->>Ego: 发布 /camera/pose
        Mavros->>Ego: 发布 /mavros/local_position/odom
        Ego->>Conv: 发布 planning/ref_traj (PositionCommand)
        Conv->>Mavros: 转换并发送 /mavros/setpoint_raw/local (PositionTarget)
    end
```

> 图依据：`launch/px4_ego_planner.launch`、`launch/px4_ego_planner_core.launch`、`launch/ego_algorithm.xml`、`scripts/camera_pose_publisher.py`、`scripts/offboard_node.py` 与 `scripts/trajectory_msg_converter.py` 源码。

## 工程实践

- **外部依赖安装**：核心 `ego-planner-swarm` 与 PX4 固件不在本仓库中，须通过 `install/setup.sh` 拉取与配置（在机载电脑部署实机时按 README 提示跳过 PX4 安装步骤），运行前需 `source ./src/px4_fast_planner/setup_env.sh`。
- **模式切换与脚本状态核查**：核对 `scripts/trajectory_msg_converter.py` 可见其 `if __name__ == '__main__':` 后为空（实例化调用或版本兼容需注意），且 `offboard_node.py` 在到达 `(0, 0, 2)` 悬停并由规划器接管偏离超过 `0.25m` 后会停止发布初始悬停点；真实飞行前务必逐行检查话题重映射、`type_mask` 掩码（当前默认 `motion_type = 0` 仅控制位置与偏航）与失效保护逻辑。

## 局限

本文档是对上游提交 `32c9e0870a` 的静态源码与 launch 配置核对，并非 Gazebo SITL 或实机飞行验证报告。尚未在 ROS1 Noetic + PX4 环境中执行 `install/setup.sh` 或测试飞行避障稳定性；此外 `trajectory_msg_converter.py` 末尾入口存在未闭合细节，直接运行前需按目标系统补齐或核对实际分支状态。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [trajectory-optimization](../methods/trajectory-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/rongbohou/px4_fast_planner)
- [核对的 README](https://github.com/rongbohou/px4_fast_planner/blob/32c9e0870a3cb30c1bd724e5507c312782ee88ee/README.md)
- [总启动文件 px4_ego_planner.launch](https://github.com/rongbohou/px4_fast_planner/blob/32c9e0870a3cb30c1bd724e5507c312782ee88ee/launch/px4_ego_planner.launch)
- [轨迹消息转换脚本 trajectory_msg_converter.py](https://github.com/rongbohou/px4_fast_planner/blob/32c9e0870a3cb30c1bd724e5507c312782ee88ee/scripts/trajectory_msg_converter.py)
- [Offboard 起飞脚本 offboard_node.py](https://github.com/rongbohou/px4_fast_planner/blob/32c9e0870a3cb30c1bd724e5507c312782ee88ee/scripts/offboard_node.py)
- [档案与版本信息](../../sources/repos/repo-rongbohou-px4-fast-planner.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

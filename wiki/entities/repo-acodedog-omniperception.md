---
type: entity
status: complete
project_id: repo-acodedog-omniperception
updated: '2026-12-10'
tags:
- repo
- github
summary: aCodeDog/OmniPerception 的独立仓库级详情；本站归类为感知与视觉估计，基于 Warp/Taichi 的多平台 GPU 激光雷达仿真模块与验证边界。
code: https://github.com/aCodeDog/OmniPerception
repository_owner: aCodeDog
original:
- ../../sources/repos/repo-acodedog-omniperception.md
sources:
- ../../sources/repos/repo-acodedog-omniperception.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# OmniPerception 仓库详情 | aCodeDog/OmniPerception

## 一句话定义

`aCodeDog/OmniPerception` 是 CoRL 2025 论文《Omni-Perception: Omnidirectional Collision Avoidance for Legged Locomotion in Dynamic Environments》对应的开源仓库，当前核心可运行部分为面向多仿真器的 GPU 加速激光雷达仿真包 `LidarSensor`。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| LiDAR | Light Detection and Ranging | 本仓库通过光线求交模拟的激光雷达传感器 |
| FoV | Field of View | 网格激光雷达配置中的水平与垂直视场角范围 |
| RL | Reinforcement Learning | `Train/reference/` 与 README 中提及的策略训练阶段 |
| ROS 2 | Robot Operating System 2 | `lidar_vis_ros2.py` 发布点云与 TF 的通信框架 |

## 为什么重要

在腿足机器人全向避障与大规模并行仿真训练中，传统 CPU 光线投射或单机渲染难以支撑数千环境的实时点云采样。该仓库将 Livox 非重复扫描模式（`.npy`）与传统多线旋转雷达模式统一到 `LidarSensor` 接口下，并提供跨越 IsaacGym、IsaacLab、Genesis 与 MuJoCo 的示例，同时在仓库首页明确区分了已发布模块（`LidarSensor`）与尚未完备的训练/部署代码边界。

## 核心机制与资料入口

仓库主体由传感器包 `LidarSensor/`、自遮挡预处理与机器人 URDF 资源 `resources/`，以及参考观测模块 `Train/reference/observations.py` 组成：

1. **统一传感器配置与射线生成**：`LidarSensor/LidarSensor/lidar_sensor.py` 中的 `LidarSensor` 继承自 `BaseSensor`，接收 `LidarConfig`（含 `LidarType` 枚举），在 `_setup_ray_generation()` 中按传感器类型分派至简单网格（`SIMPLE_GRID` / `HEIGHT_SCANNER`）、`LivoxGenerator`（读取 `scan_mode/*.npy` 如 `mid360.npy`、`avia.npy`）或 `SpinningLidarGenerator`（HDL-64、VLP-32、OS-128）。
2. **GPU 光线求交与多后端支持**：通过 `LidarWarpKernels`（基于 NVIDIA Warp）和 `sensor_kernels/lidar_kernels_taichi*.py`（基于 Taichi / BVH）在 GPU 上并行计算射线与环境及机器人自遮挡网格的交点，并在 `isaacgym_camera_sensor.py` 中另提供 `IsaacGymCameraSensor` 深度/语义像素缓冲封装。
3. **跨平台集成与训练参考**：`example/isaacgym/unitree_g1.py` 演示在 `G1Env` 中驱动 `LidarSensor` 采样并保存 `.pt` 观测张量；`sensor_pattern/sensor_lidar/lidar_vis_ros2.py` 基于 MuJoCo 与 Taichi 发布 `PointCloud2`、`MarkerArray` 和 TF；`Train/reference/observations.py` 定义扩展自 IsaacLab `RayCaster` 的 `SphereRayCaster`，将命中点转换至球坐标并可选调用 `fpsample`/`torch_fpsample` 进行最远点采样。

### 项目流程

```mermaid
flowchart LR
    A["LidarConfig 配置 (LidarType / 量程 / 频率)"] --> B["射线生成 (网格 / Livox .npy / 旋转雷达)"]
    B --> C["GPU 求交内核 (Warp / Taichi BVH)"]
    D["环境与自遮挡网格 (process_body_mesh.py)"] --> C
    C --> E["点云 / 球坐标输出 (LidarSensor / SphereRayCaster)"]
    E --> F["仿真示例与可视化 (IsaacGym / Genesis / IsaacLab / MuJoCo ROS2)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "unitree_g1.py (__main__)"
    participant Env as "G1Env"
    participant Sensor as "LidarSensor"
    participant Gen as "LivoxGenerator / SpinningLidarGenerator"
    participant Kernel as "LidarWarpKernels (Warp)"

    Main->>Env: "创建 G1Env(num_envs=4, num_obstacles=10)"
    Env->>Sensor: "初始化 LidarSensor(env, env_cfg, LidarConfig)"
    Sensor->>Gen: "在 _setup_ray_generation() 中构建射线模式"
    Sensor->>Sensor: "initialize_ray_vectors() 与 init_tensors()"
    loop "主仿真循环"
        Main->>Env: "env.step() 推进物理与键盘位姿控制"
        Env->>Sensor: "更新传感器位姿张量并触发测距"
        Sensor->>Kernel: "调用 Warp 内核执行并行光线求交"
        Kernel-->>Env: "返回局部点云张量并按需保存 .pt"
    end
```

> 图依据：`LidarSensor/LidarSensor/example/isaacgym/unitree_g1.py` 与 `LidarSensor/LidarSensor/lidar_sensor.py`。

## 工程实践

- **自遮挡预处理**：使用带机器人本体网格的示例（如 Unitree G1）前，文档要求先在 `LidarSensor/resources/robots/g1_29/` 运行 `process_body_mesh.py` 处理自遮挡网格。
- **平台与版本约束**：主 README 注明需 Python 3.8+、CUDA 11.0+ 及 `warp-lang[extras]`、`taichi`，且明确提示不支持 Isaac Sim 5.0（仅列 Isaac Sim `<= 4.5`）；`Train/reference/observations.py` 中的 `SphereRayCaster` 依赖 `isaaclab` 及可选的 `fpsample`/`torch_fpsample`。
- **ROS 2 可视化入口**：`lidar_vis_ros2.py` 需先 `source /opt/ros/humble/setup.bash` 并使用系统 `/usr/bin/python3` 启动 `LidarVisualizer` 节点。
- **模块完成度区分**：截至核对提交，顶层 README 表格标明 `Training Code` 为 `In Progress`、`Deploy Code` 为 `Planned`，`LidarSensor/LidarSensor/examples_optimized_usage.py` 仍为空文件占位。

## 局限

本文档仅基于仓库在固定提交 `a1059ae` 的源码与配置文件进行静态核对，未执行依赖安装、CUDA/Warp 内核编译、仿真性能压测或真实机器人训练验证；顶层 README 徽章标注 MIT 协议而 `LidarSensor/setup.py` 标注 `BSD-3-Clause`，实际商用或分发前需单独核对许可证条款。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/aCodeDog/OmniPerception)
- [核对的 README](https://github.com/aCodeDog/OmniPerception/blob/a1059ae3ffb91ebea2854f8633a28027a0477d1c/README.md)
- [LidarSensor 核心类](https://github.com/aCodeDog/OmniPerception/blob/a1059ae3ffb91ebea2854f8633a28027a0477d1c/LidarSensor/LidarSensor/lidar_sensor.py)
- [IsaacGym G1 示例](https://github.com/aCodeDog/OmniPerception/blob/a1059ae3ffb91ebea2854f8633a28027a0477d1c/LidarSensor/LidarSensor/example/isaacgym/unitree_g1.py)
- [MuJoCo ROS2 可视化](https://github.com/aCodeDog/OmniPerception/blob/a1059ae3ffb91ebea2854f8633a28027a0477d1c/LidarSensor/LidarSensor/sensor_pattern/sensor_lidar/lidar_vis_ros2.py)
- [档案与版本信息](../../sources/repos/repo-acodedog-omniperception.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

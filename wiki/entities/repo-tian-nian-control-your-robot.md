---
type: entity
status: complete
project_id: repo-tian-nian-control-your-robot
updated: '2026-12-10'
tags:
- repo
- github
summary: Tian-Nian/control_your_robot 的独立仓库级详情；面向多品牌机械臂与底盘的数据采集、格式转换及 VLA 策略真机部署框架。
code: https://github.com/Tian-Nian/control_your_robot
repository_owner: Tian-Nian
original:
- ../../sources/repos/repo-tian-nian-control-your-robot.md
sources:
- ../../sources/repos/repo-tian-nian-control-your-robot.md
related:
- ../methods/imitation-learning.md
- ../methods/robotic-manipulation-systems.md
---

# control_your_robot 仓库详情 | Tian-Nian/control_your_robot

## 一句话定义

`Tian-Nian/control_your_robot` 是面向多型号机械臂、灵巧手与移动底盘的 Python 具身智能数据采集与策略部署框架，打通从遥操作采集、HDF5 格式转换到离线回放评测与真机策略服务端联调的全链路。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 仓库数据流最终服务的视觉-语言-动作策略模型 |
| HDF5 | Hierarchical Data Format version 5 | 采集、转换与离线回放使用的示范轨迹存储格式 |
| IPC | Inter-Process Communication | 遥操作、异步客户端及共享内存分支采用的进程间通信 |
| QP | Quadratic Programming | `third_party/Realman_IK/demo.py` 中用于逆运动学求解的二次规划 |

## 为什么重要

不同品牌的实体机械臂（如松灵 Piper、睿尔曼 RM65、Franka、UR、Y1）与视觉传感器（RealSense 等）SDK 接口各异，导致模仿学习与 VLA 团队往往需要为每台设备重写数据录制与推理客户端。该仓库把底层硬件封装为统一的 `Controller` 抽象基类与 `my_robot/` 组合接口，同时对接 `XPolicyLab` 训练管线与 `xspark`/ACT/OpenPI/RDT 格式转换脚本，降低了跨硬件复现成本。

## 核心机制与资料入口

仓库以 `src/robot/` 为核心包（`pyproject.toml` 声明 `setuptools` 打包目录为 `src`，支持 `uv` workspace）：

1. **统一控制器抽象与多硬件驱动（`src/robot/controller/`、`my_robot/`）**：`Controller` 基类约定 `set_up()`、`get_information()`、`move_controller()` 与 `collect_info` 采集字段列表，并自动注入纳秒级 `timestamp`；具体驱动涵盖 `Piper_controller.py`、`PiperAgx_controller.py`、`Realman_controller.py`、`RealmanRos_controller.py`、`FrankaFranky_controller.py`、`URUrx_controller.py`、`Y1_controller.py` 以及底盘 `Tracer_controller.py`、`Bunker_controller.py`，并在 `third_party/` 附带基于 Pinocchio 的重力补偿例程与 Realman QP 逆解示例。
2. **数据采集与多格式转换（`example/collect/`、`example/teleop/`、`scripts/`）**：`collect.py` 实例化机器人对象（如 `TestRobot`），按 `save_freq` 频率调用 `robot.get()` / `robot.collect()` 录制原始 HDF5；`scripts/` 提供向 ACT、OpenPI、RDT 等格式的转换与 Rerun 可视化脚本，而 README 文档主推通过 `tools/transform2xspark.py` 与 `write_xpolicy_instruction.py` 转为带语言指令的 `xspark v1.0` 布局以喂给 `XPolicyLab`。
3. **离线回放与真机部署客户端（`example/deploy/`、`scripts/client.py`、`eval_offline.sh`）**：离线评测通过 `my_robot/replay_robot.py` 配合 `replay_robot.yml` 读取 HDF5 图像/指令向策略服务请求动作；在线真机可通过 `example/deploy/real_env_client.py`（WebSocket 对接 `WsModelClient`）或 `scripts/client.py`（`BiSocket` JPEG 编码传输多相机帧与 14 维双臂关节状态）驱动。

### 项目流程

```mermaid
flowchart LR
    A["硬件驱动层 (Piper / Realman / Franka / UR / Tracer)"] --> B["my_robot 组合封装与数据采集 (collect.py / teleop)"]
    B --> C["原始 HDF5 (save/{task_name}/*.hdf5)"]
    C --> D["格式转换 (transform2xspark / convert2act / convert2openpi)"]
    D --> E["外部训练 (XPolicyLab 等)"]
    E --> F["离线回放 (replay_robot.py) 或真机推理客户端 (real_env_client / client.py)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Main as "example/collect/collect.py"
    participant Robot as "my_robot (如 TestRobot)"
    participant Ctrl as "Controller 子类 (controller.py)"
    participant Store as "HDF5 Collection"

    Main->>Robot: "实例化机器人并调用 robot.set_up()"
    loop "每个采集回合 (episode_id)"
        Main->>Robot: "robot.reset() 并等待 robot.is_start() 与回车确认"
        loop "按 save_freq 固定频率采样"
            Main->>Robot: "robot.get() 汇总多传感器与关节状态"
            Robot->>Ctrl: "调用 get_information() 并附加 timestamp"
            Ctrl-->>Main: "返回字典观测 data"
            Main->>Robot: "robot.collect(data) 写入缓冲"
        end
        Main->>Store: "回车结束并调用 robot.finish(episode_id) 落盘 HDF5"
    end
```

> 图依据：`example/collect/collect.py`、`src/robot/controller/controller.py` 与 `README_CN.md`。

## 工程实践

- **分支功能区分**：`README.md` 与 `README_CN.md` 明确提示截至 2026-10，共享内存运行时（`cyr` 与 `robot.runtime.session.Session`）位于 `feat/shm-runtime` 分支，而当前 `main` 分支保留采集、`xspark` 转换与 `XPolicyLab` 部署链路，不含 `config/runtime/`。
- **Python 与平台依赖**：`pyproject.toml` 要求 `requires-python >= 3.10`，核心依赖含 `h5py`、`pyrealsense2`、`opencv-python`、`scipy`、`keyboard`、`msgpack>=1.0.5`；部分驱动（如 `keyboard` 库在 Linux 上常需 root 权限、CAN 总线 `socketcan`、`pyAgxArm` 或 `third_party` SDK）需按目标硬件单独安装。
- **Apache-2.0 许可**：根目录 `LICENSE` 与 `pyproject.toml` 声明 Apache-2.0 协议。

## 局限

本文档仅在固定提交 `0a101d1` 对 README、打包配置、控制器基类及采集/客户端脚本进行静态核对，未连接真实机械臂、RealSense 相机或策略服务端执行采集、回放与推理验证；部分 `README` 提及的转换工具（如 `tools/transform2xspark.py`）位于未在 `tree_sample` 前 200 项展开的深层或分支目录中，实际运行前需以工作区检出文件为准。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)

## 参考来源

- [上游 GitHub](https://github.com/Tian-Nian/control_your_robot)
- [核对的 README](https://github.com/Tian-Nian/control_your_robot/blob/0a101d1931e1b68f639b0657302b5fe60ffaf76d/README.md)
- [中文说明 README_CN.md](https://github.com/Tian-Nian/control_your_robot/blob/0a101d1931e1b68f639b0657302b5fe60ffaf76d/README_CN.md)
- [控制器基类 controller.py](https://github.com/Tian-Nian/control_your_robot/blob/0a101d1931e1b68f639b0657302b5fe60ffaf76d/src/robot/controller/controller.py)
- [采集入口 collect.py](https://github.com/Tian-Nian/control_your_robot/blob/0a101d1931e1b68f639b0657302b5fe60ffaf76d/example/collect/collect.py)
- [Socket 客户端 client.py](https://github.com/Tian-Nian/control_your_robot/blob/0a101d1931e1b68f639b0657302b5fe60ffaf76d/scripts/client.py)
- [档案与版本信息](../../sources/repos/repo-tian-nian-control-your-robot.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

---
type: entity
status: complete
project_id: mobile-aloha
updated: '2026-12-18'
tags:
- repo
- github
summary: MarkFzp/mobile-aloha 的独立仓库级详情；双臂移动操作遥操作与 HDF5 示范数据采集工程仓，配套 Interbotix 四臂、RealSense 相机与 AgileX Tracer 底盘。
code: https://github.com/MarkFzp/mobile-aloha
repository_owner: MarkFzp
arxiv: "2401.02117"
project: https://mobile-aloha.github.io/
original:
- ../../sources/papers/shenlan-course-mobile-aloha.md
- ../../sources/repos/repo-markfzp-mobile-aloha.md
sources:
- ../../sources/papers/shenlan-course-mobile-aloha.md
- ../../sources/repos/repo-markfzp-mobile-aloha.md
related:
- ../methods/imitation-learning.md
- ../methods/robotic-manipulation-systems.md
---

# Mobile ALOHA：双臂移动操作论文与官方实现 / Mobile ALOHA: Learning Bimanual Mobile Manipulation with Low-Cost Whole-Body Teleoperation

## 一句话定义

`MarkFzp/mobile-aloha` 是 Mobile ALOHA 双臂移动操作平台的遥操作与多模态示范数据采集代码仓库，通过 ROS 1 Noetic 与 Interbotix / AgileX 驱动协调四条机械臂、三路视觉相机和移动底盘并将示范轨迹保存为 HDF5 文件。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| ROS | Robot Operating System | `4arms_teleop.launch` 调度四臂驱动与相机的通信框架 |
| HDF5 | Hierarchical Data Format version 5 | `record_episodes.py` 存储示范状态、动作与图像序列的文件格式 |
| CAN | Controller Area Network | 连接 AgileX Tracer 移动底盘的 `can0` 总线接口 |
| FK | Forward Kinematics | README 要求在 Interbotix `arm.py` 中禁用以免拖慢遥操作的正运动学计算 |

## 为什么重要

Mobile ALOHA 将固定桌面双臂遥操作系统扩展至可全身移动操作的移动底盘形态，实现了低成本、高频（`DT` 控制周期）的全身双臂模仿学习数据采集流水线。本仓库负责硬件端遥操作、底盘与机械臂同步、数据录制及回放，与策略训练仓 `MarkFzp/act-plus-plus` 形成清晰的工程解耦。

## 核心机制与资料入口

仓库主要由 ROS 配置与启动层（`config/`、`launch/`）、硬件连接件 STL（`hardware/`）以及 Python 遥操作/采集脚本（`aloha_scripts/`）组成：

1. **硬件驱动与启动配置（`launch/4arms_teleop.launch`、`config/`）**：`4arms_teleop.launch` 引入 `interbotix_xsarm_control/launch/xsarm_control.launch` 分别拉起 `master_left`、`master_right`（默认 `wx250s`）与 `puppet_left`、`puppet_right`（默认 `vx300s`），绑定 `config/*_modes_*.yaml` 中指定的串口端口。底盘通过 `pyagxrobots` 与 `can0` 接口通信，三路相机（`CAM_HIGH`、`CAM_LEFT_WRIST`、`CAM_RIGHT_WRIST`）通过 udev 规则固定设备软链接。
2. **主从遥操作控制（`aloha_scripts/one_side_teleop.py`）**：`prep_robots()` 将从臂设置为位置模式、从夹爪设置为电流限位位置模式，并关闭主夹爪力矩等待操作员闭合夹爪触发 `press_to_start()`；随后在循环中读取主臂关节角与夹爪开合映射（`MASTER2PUPPET_JOINT_FN`）以非阻塞方式下发至从臂与从夹爪。
3. **统一实机环境与示范录制（`aloha_scripts/real_env.py`、`record_episodes.py`、`constants.py`）**：`RealEnv` 封装了 14 维动作/状态空间（左右从臂各 6 关节 + 1 归一化夹爪）及相机图像观测；`record_episodes.py` 读取 `constants.py` 中的任务配置（如 `aloha_mobile_wash_pan`、`aloha_mobile_cabinet` 等），执行 `opening_ceremony()` 后按 `DT` 步长收集完整回合写入 `episode_<idx>.hdf5`，并支持通过 `replay_episodes.py` 与 `visualize_episodes.py` 回放检查。

### 项目流程

```mermaid
flowchart LR
    A["硬件绑定 (USB 串口规则 / udev 相机 / can0 底盘)"] --> B["roslaunch aloha 4arms_teleop.launch"]
    B --> C["主臂关节与夹爪状态读取 (wx250s)"]
    C --> D["RealEnv 映射控制从臂与底盘 (vx300s + Tracer)"]
    D --> E["record_episodes.py 同步采集图像与关节流"]
    E --> F["输出 episode_N.hdf5 供 ACT++ 训练"]
```

## 论文方法与实验

作者训练仓固定 [26bab07](https://github.com/MarkFzp/act-plus-plus/tree/26bab0789d05b7496bacef04f5c6b2541a4403b5) 的 `imitate_episodes.py::eval_bc`：载入权重与归一化统计，读取多相机与关节状态，预测 16 维动作块；真机分支取错位的手臂/底盘前后段，反归一后调用 `env.step(target_qpos, base_action)`。其中 13 步的底盘补偿是固定实现配置，不能直接套给其他平台。

论文将 14 维双臂关节/夹爪动作与 2 维底盘速度联合建模；输入为多视角图像和机器人自身状态。静态 ALOHA 轨迹对底盘动作补零；合训与只用移动示范在相同任务上做对照。

7 项移动任务中 Cook Shrimp、High Five 各 20 条，另 5 项各 50 条；Cook Shrimp 只评 5 次，其余各 20 次。合训 825 条静态示范、底盘维补零并均衡采样两类数据。正文与附录的相机频率写法不同，不能拿其中之一当统一规格。

软件职责分别由作者的 [硬件遥操与采集](https://github.com/MarkFzp/mobile-aloha) 和 [模型训练与评估](https://github.com/MarkFzp/act-plus-plus) 仓承担。两者都是官方实现，不是第三方复现。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "操作员与终端"
    participant Launch as "4arms_teleop.launch"
    participant Script as "record_episodes.py (main)"
    participant Env as "RealEnv / InterbotixManipulatorXS"
    participant HDF5 as "h5py 数据集文件"

    User->>Launch: "启动 ROS 驱动连接四臂与三路相机"
    User->>Script: "运行 record_episodes.py --task_name ..."
    Script->>Env: "make_real_env() 初始化从臂、图像录制器与底盘"
    Script->>Script: "opening_ceremony() 归位四臂并等待闭合主夹爪触发"
    loop "每个时间步 (DT)"
        Script->>Env: "get_action() 读取主臂位姿与夹爪指令"
        Script->>Env: "env.step(action) 驱动从臂并返回 qpos/qvel/images"
    end
    Script->>HDF5: "写入观测、动作序列及可选压缩长度至 episode_i.hdf5"
```

> 图依据：`launch/4arms_teleop.launch`、`aloha_scripts/record_episodes.py`、`aloha_scripts/real_env.py` 与 `aloha_scripts/one_side_teleop.py`。

## 工程实践

- **禁用 Interbotix 正运动学提速**：README 明确要求修改 `interbotix_xs_modules/.../arm.py` 中的 `publish_positions`，将 `self.T_sb` 置为 `None` 以避免每步计算正运动学拖慢遥操作频率。
- **电机保护与端口防漂移**：连接四臂前须避免使用 USB 集线器或延长线，需先用 Dynamixel Wizard 将从臂夹爪电机（`XM430-W350`）电流限制设为 `300` 防止过载，并确保运行 `roslaunch` 前断开 Dynamixel Wizard 占用；此外注意机械臂在无抱闸状态下断力矩会瞬间下坠。
- **OS 与训练仓边界**：当前验证环境为 Ubuntu 18.04/20.04 + ROS 1 Noetic（ROS 2 与 Ubuntu >= 22.04 仍标记为测试中）；本仓仅含遥操作与数据录制/回放脚本，ACT 策略训练需另装 `MarkFzp/act-plus-plus`。
- **开源许可注记**：根目录 `LICENSE` 与 `setup.py` 声明 MIT 协议，而 `package.xml` 保留了上游 `BSD` 字样。

## 局限

本文档仅在固定提交 `0e40324` 完成 ROS 启动配置、Python 遥操作/采集脚本及硬件装配指引的静态核对，未连接实体 ViperX/WidowX 机械臂、RealSense 相机或 AgileX Tracer 底盘执行遥操作、HDF5 录制或回放测试。

## 关联页面

- [imitation-learning](../methods/imitation-learning.md)
- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)

## 参考来源

- [上游 GitHub](https://github.com/MarkFzp/mobile-aloha)
- [核对的 README](https://github.com/MarkFzp/mobile-aloha/blob/0e403249c76054a68e757e590d4da4dba401c9e3/README.md)
- [四臂驱动启动文件 4arms_teleop.launch](https://github.com/MarkFzp/mobile-aloha/blob/0e403249c76054a68e757e590d4da4dba401c9e3/launch/4arms_teleop.launch)
- [实机环境封装 real_env.py](https://github.com/MarkFzp/mobile-aloha/blob/0e403249c76054a68e757e590d4da4dba401c9e3/aloha_scripts/real_env.py)
- [回合数据录制脚本 record_episodes.py](https://github.com/MarkFzp/mobile-aloha/blob/0e403249c76054a68e757e590d4da4dba401c9e3/aloha_scripts/record_episodes.py)
- [单侧遥操作脚本 one_side_teleop.py](https://github.com/MarkFzp/mobile-aloha/blob/0e403249c76054a68e757e590d4da4dba401c9e3/aloha_scripts/one_side_teleop.py)
- [档案与版本信息](../../sources/repos/repo-markfzp-mobile-aloha.md)

## 继续阅读

- [抓取与操作课表第七章](../overview/shenlan-robot-grasping-manipulation-curriculum.md)

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

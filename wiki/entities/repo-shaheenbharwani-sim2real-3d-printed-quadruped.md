---
type: entity
status: complete
project_id: repo-shaheenbharwani-sim2real-3d-printed-quadruped
updated: '2026-12-10'
tags:
- repo
- github
summary: shaheenbharwani/sim2real-3d-printed-quadruped 的仓库级技术档案；串联 Isaac Lab RSL-RL PPO 训练、TorchScript 导出、ROS 2 推理与 Arduino PCA9685 舵机控制的低成本 3D 打印四足 Sim2Real 全栈工程。
code: https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped
repository_owner: shaheenbharwani
original:
- ../../sources/repos/repo-shaheenbharwani-sim2real-3d-printed-quadruped.md
sources:
- ../../sources/repos/repo-shaheenbharwani-sim2real-3d-printed-quadruped.md
related:
- ../methods/sim2real-transfer-workflow.md
- ../methods/robot-policy-learning.md
---

# sim2real-3d-printed-quadruped 仓库详情 | shaheenbharwani/sim2real-3d-printed-quadruped

## 一句话定义

`shaheenbharwani/sim2real-3d-printed-quadruped` 是一个基于 3D 打印机架与 12 个舵机的开源四足机器人 Sim2Real 全栈项目，完整串联了 Isaac Lab 强化学习训练、PyTorch JIT 模型导出、ROS 2 实时推理节点及 Arduino 舵机串口固件。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PPO | Proximal Policy Optimization | 近端策略优化算法，仓内通过 `rsl_rl` (`AntPPORunnerCfg`) 训练四足步态策略 |
| PWM | Pulse Width Modulation | 脉冲宽度调制，Arduino 经 I2C 驱动 PCA9685 输出 PWM 信号控制 12 路 MG996R 舵机 |
| USD | Universal Scene Description | 通用场景描述格式，Isaac Lab 仿真导入 `./simulation/assets/quad5.usd` 机器人资产 |
| URDF | Unified Robot Description Format | 统一机器人描述格式，定义四足 12 自由度与关节命名规范 |

## 为什么重要

大多数四足强化学习教程面向 Unitree Go1/Go2 等高成本商业伺服平台，而个人开发者或教学实验室常使用低成本舵机与 3D 打印结构。该项目用最小化的代码体积展示了从 CAD/STL 建模、Isaac Lab 并行环境注册（`ManagerBasedRLEnv`）、72 维观测策略导出到 ROS 2 + 串口微控制器部署的端到端链路，是研究低成本硬件 Sim2Real 接口与痛点的直观案例。

## 核心机制与资料入口

根据 `simulation/`、`ros2_workspace/src/` 与 `arduino/` 源码，整个管线分为训练与真机部署两段：
1. **仿真训练端（`simulation/`）**：`simulation/__init__.py` 向 Gymnasium 注册了 `Isaac-MyQuadruped-v0` 与 `Isaac-MyQuadruped-Play-v0`；`my_quadruped_config.py` 加载 `quad5.usd` 并配置 `ImplicitActuatorCfg`（`stiffness=120.0`, `damping=20.0`）以及 50 个并行环境；`agents/rsl_rl_ppo_cfg.py` 定义了 `[400, 200, 100]` ELU MLP 策略、`clip_actions=20.0` 与学习率 `5e-4`，训练后导出 TorchScript `policy.pt`（72 维观测、12 维关节目标）。
2. **真机控制端（`ros2_workspace/src/` & `arduino/`）**：
   - `velocity_controller.py`：监听键盘 `w/a/s/d/q/e/x/SPACE` 并以 10Hz 发布 `/cmd_vel`（`Twist`）；
   - `ai_quadruped_controller.py`：加载导出的 `policy.pt`（CPU 模式），以 20Hz 定时器（`0.05s`）结合 `/cmd_vel` 运行推理并将 12 路关节目标发布到 `/joint_states`；
   - `quadruped_controller.py`：订阅 `/joint_states`，按 `joint_to_channel` 映射通过串口（`/dev/ttyACM0`, `9600` 波特率）向 Arduino 发送文本协议 `servo <channel> <angle>`，由 `arduino/quadruped_firmware.ino` 经 `Adafruit_PWMServoDriver`（PCA9685 `0x40`）转换成 50Hz PWM（102–500 脉宽）驱动舵机。

### 项目流程

```mermaid
flowchart LR
    CAD["3D 打印 CAD/STL + quad5.usd"] --> Isaac["Isaac Lab 环境 (MyQuadrupedEnvCfg)"]
    Isaac --> PPO["RSL-RL PPO 训练 (AntPPORunnerCfg)"]
    PPO --> PT["导出 TorchScript policy.pt"]
    KB["键盘输入 (velocity_controller.py)"] -->|/cmd_vel| AI["ROS2 推理节点 (ai_quadruped_controller.py, 20Hz)"]
    PT --> AI
    AI -->|/joint_states| HW["硬件桥接节点 (quadruped_controller.py)"]
    HW -->|串口 9600bps| Arduino["Arduino + PCA9685 (quadruped_firmware.ino)"]
    Arduino -->|50Hz PWM| Servos["12x MG996R 舵机实体"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant KB as "键盘节点 (velocity_controller.py)"
    participant AI as "AI 推理节点 (ai_quadruped_controller.py)"
    participant HW as "硬件接口节点 (quadruped_controller.py)"
    participant MCU as "微控制器固件 (quadruped_firmware.ino)"

    AI->>AI: "torch.jit.load(policy_path) 加载 TorchScript 策略"
    HW->>MCU: "打开串口 /dev/ttyACM0 (9600bps) 初始化 PCA9685"
    loop "闭环控制周期 (20Hz 推理 / 串口下发)"
        KB-->>AI: "定时发布 /cmd_vel (Twist 线速度与角速度)"
        AI->>AI: "control_loop 拼接观测向量并执行 policy 前向"
        AI-->>HW: "发布 12 关节位置目标到 /joint_states"
        HW->>MCU: "映射通道并写入文本指令 servo <ch> <angle>"
        MCU->>MCU: "setServoAngle 处理反向舵机并调用 pwm.setPWM"
    end
```

图依据：基于提交 `621e87f` 下的 `simulation/__init__.py`、`simulation/my_quadruped_config.py`、`ros2_workspace/src/velocity_controller.py`、`ros2_workspace/src/ai_quadruped_controller.py`、`ros2_workspace/src/quadruped_controller.py` 与 `arduino/quadruped_firmware.ino` 整理。

## 工程实践

- **硬编码路径修改点**：`ai_quadruped_controller.py` 内硬编码了作者环境的 `venv_path`（`~/quadruped_ai_env/lib/python3.12/site-packages`）和 `policy_path`（`/mnt/d/IsaacLab/logs/.../policy.pt`），`simulation/assets/README.md` 也指出需将 `quad5.usd` 放到 `simulation/assets/` 后再运行训练。
- **串口与通信瓶颈**：README 标注 AI 推理为 20Hz，但实际串口与 Arduino 通信速率受 9600 波特率文本指令限制为约 5Hz（`quadruped_firmware.ino` 针对通道 `{1, 5, 8, 10}` 做了负角度取反适配，装机前须按各自舵机安装方向核对）。
- **关节命名约定**：模型资产统一使用 `front_left_*`、`front_right_*`、`rear_left_*`、`rear_right_*`（注意采用 `rear_` 而非 `back_`）匹配 `hip`、`knee`、`ankle`。

## 局限

- 本页是对固定提交 `621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2` 的静态源码与文档核对，未实际运行 Isaac Lab 强化学习训练、ROS 2 编译或物理舵机联调。
- 物理硬件（MG996R 舵机无位置闭环回读、9600bps 串口带宽约 5Hz、无足底接触或机载 IMU 闭环接入 ROS 2 推理输入）与仿真中的 120/20 PD 驱动器存在明显动力学与通信带宽鸿沟，直接迁移需谨慎调节动作幅值与限位保护。
- 仓库整体以 MIT 许可发布，其中 `simulation/` 配置文件保留了 Isaac Lab 示例模板的 BSD-3-Clause 版权声明。

## 关联页面

- [sim2real-transfer-workflow](../methods/sim2real-transfer-workflow.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped)
- [核对的 README](https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped/blob/621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2/README.md)
- [Isaac Lab 配置 my_quadruped_config.py](https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped/blob/621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2/simulation/my_quadruped_config.py)
- [ROS2 推理节点 ai_quadruped_controller.py](https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped/blob/621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2/ros2_workspace/src/ai_quadruped_controller.py)
- [档案与版本信息](../../sources/repos/repo-shaheenbharwani-sim2real-3d-printed-quadruped.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

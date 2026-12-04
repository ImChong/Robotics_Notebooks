---
type: entity
project_id: xiaoxiaobai
project: https://github.com/AI-FanGe/A-MicroRobot-that-can-Rollerskate
code: https://github.com/AI-FanGe/A-MicroRobot-that-can-Rollerskate
status: complete
updated: 2026-12-04
tags: [open-hardware, humanoid, locomotion, reinforcement-learning, mujoco, sim2real]
summary: "小小白是约 30 cm 的桌面双足人形机器人，以 MjLab 训练步态并在树莓派端运行 ONNX，公开打印文件、控制代码与运动策略。"
original:
  - ../../sources/repos/xiaoxiaobai.md
sources:
  - ../../sources/repos/xiaoxiaobai.md
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-control-architecture.md
  - ./microban-humanoid.md
  - ./pollen-microduck-rl.md
---

# 小小白：能行走和轮滑的桌面人形机器人 | Xiaoxiaobai: A Walking and Roller-Skating Desktop Humanoid

## 一句话定义

小小白（Xiaoxiaobai）是帆哥与启元机器人团队共创的约 30 cm 桌面人形机器人。下肢行走和轮滑用不同的强化学习策略在树莓派本地运行；语音、表情和手机交互不参与底层平衡推理。

## 英文缩写速查

| 缩写 | 英文全称 | 作用 |
|---|---|---|
| RL | Reinforcement Learning | 训练步态与滑行策略 |
| ONNX | Open Neural Network Exchange | 训练到部署的策略格式 |
| IMU | Inertial Measurement Unit | 提供角速度和重力方向观测 |
| MJCF | MuJoCo XML Format | 仿真机器人和接触模型 |
| BOM | Bill of Materials | 复刻物料清单 |

## 为什么重要

桌面平台把打印结构、执行器近似与板端观测串在同一个项目里，便于定位仿真表现和实际控制之间的接口差异。

## 核心机制与流程

```mermaid
flowchart LR
    X["打印结构、关节与 IMU"] --> M["MJCF 与 MjLab"]
    M --> G["分别训练行走与轮滑"]
    G --> P["导出 ONNX 和关节元数据"]
    P --> R["树莓派端 50 Hz 调度"]
    R --> B["同步下发舵机目标"]
    B --> O["关节与 IMU 反馈"]
    O --> R
```

设计为全身 20 个总线舵机：双腿各 6、双臂各 3、头部 2；这不是每个 ONNX 都输出 20 个动作。Pi Zero 2 W 跑运动调度，OpenRB 连舵机，XIAO ESP32S3 Sense 是头部协处理器。项目说明约 1.07 kg 是 CAD 估算。轮滑需装实体滑轮鞋并切换策略，不是任意地面上自动切换的通用行走控制。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant UI as 遥控输入
    participant S as Scheduler
    participant O as Observer
    participant P as WalkMove 或 SkateMove
    participant D as 舵机控制器
    loop 默认 50 Hz
        S->>O: 读取关节、角速度与重力投影
        UI-->>S: 当前模式和速度命令
        S->>P: 回调启动、步进或退出
        P->>P: 拼装观测并调用 ONNX Runtime
        P-->>S: 返回本次关节位置目标
        S->>D: 安全检查后同步下发
        D-->>O: 更新下一周期读回
    end
```

切换步态时调度器优先处理退出的动作，再进入新动作。策略输入的角速度、重力投影、关节状态、上一动作及速度命令须和训练顺序一致；部分步态还读相位，不应只按模型文件名替换。

## 工程实践与评测

- 复刻从官方物料表和打印文件开始，先核对舵机 ID、零位、方向和 IMU 系，再比对仿真与板端相同姿态下的观测。不要把标称 50 Hz 当成板端实测最低频率。
- 本次用公开行走 ONNX 和官方 headless 检查跑了 2 秒站立、3 秒行走窗口：未触发脚本跌倒阈值，但 0.25 m/s 命令下平均平移速度仅 0.022 m/s。只能说明部署代码和观测链路可在该仿真设置运行，不证明跟踪达标。
- 官方演示展示了真实样机的行走、滑行和动作表演，但仓库未提供可据此比较的统一跌倒率、扰动通过率或续航评测。
## 局限与风险

未验证真机跟踪、连续轮滑、运行时抖动或摔倒时的保护效果。软件 GPL v3；硬件设计 CC BY-NC-SA 4.0；字体另行授权。研究与个人复刻和商业使用不具有相同授权条件。

## 与其他工作对比

[MicroBan](microban-humanoid.md) 是运动运行代码和训练环境的重要上游；[Microduck RL](pollen-microduck-rl.md) 提供执行器建模和电压、延迟随机化经验。小小白的差异是把独立行走/滑行策略、可换滑轮与桌面交互整合在同一开源方案里，并非上游官方机器人。

## 结论

最值得复用的是可检查的仿真到板端链路：明确记录 MJCF、导出元数据、观测坐标系与关节顺序，再验证策略和实际样机。

## 关联页面

- [人形运动控制](../tasks/humanoid-locomotion.md)
- [Sim2Real 迁移流程](../methods/sim2real-transfer-workflow.md)
- [机器人控制架构](../methods/robot-control-architecture.md)

## 参考来源

- [官方仓库与许可证归档](../../sources/repos/xiaoxiaobai.md)

## 推荐继续阅读

- [MOZI 桌面双足](mozi-desktop-biped.md) · [MicroBan](microban-humanoid.md)

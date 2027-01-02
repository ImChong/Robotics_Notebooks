---
type: entity
tags: [repo, open-source, humanoid, runtime, ros2, locomotion, sim2real]
status: complete
updated: 2027-01-02
project_id: agibot-link-u-os
code: https://atomgit.com/linku/linku-manifests
project_page: https://link-u-os.agibot.com/
institutions:
  - agibot
summary: "智元灵渠 OS 已公开 Alpha A2 运控链路及 1.0 的 AtomGit 社区源码入口；54 个清单仓库可匿名查询 main 引用，厂商固件及机型 backend 等仍不随社区清单发布。"
original:
  - ../../sources/repos/agibot-link-u-os.md
  - ../../sources/sites/agibot-link-u-os.md
sources:
  - ../../sources/repos/agibot-link-u-os.md
  - ../../sources/sites/agibot-link-u-os.md
related:
  - ./cn-os-aimrt.md
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-software-integration.md
---

# Link-U OS · 智元灵渠 OS

## 一句话定义

**灵渠 OS（Link-U OS）** 是智元的具身机器人软件栈。**截至 2027-01-02，灵渠 OS 1.0 的 AtomGit 社区源码清单已可获取。** 此前 GitHub Alpha 公开的是远征 A2 双足运控链路，两者不能混作同一套量产软件。

- [1.0 官网](https://link-u-os.agibot.com/) · [源码清单](https://atomgit.com/linku/linku-manifests) · [统一构建 CLI](https://atomgit.com/linku/linku-cli) · [QEMU 快速上手](https://link-u-os.agibot.com/docs/01-getting-started/quickstart.html)
- [Alpha A2 GitHub 代码](https://github.com/Link-U-OS/Link-U-OS)

## 英文缩写速查

| 缩写 | 英文全称 | 在本页中的含义 |
| --- | --- | --- |
| HAL | Hardware Abstraction Layer | 真机的硬件抽象层 |
| PPO | Proximal Policy Optimization | Isaac Gym 示例的强化学习算法 |
| ONNX | Open Neural Network Exchange | 训练策略与部署运行时之间的模型格式 |
| IMU | Inertial Measurement Unit | 给运控提供机身姿态和角速度的惯性传感器 |

## 为什么重要

它把「部署策略」拆到了可核对的接口：训练中的关节状态和动作如何映射到 ONNX 输入输出、推理节拍怎样与控制循环分开，以及并联踝的两个电机如何映射为策略使用的脚掌俯仰和横滚。它比单看行走演示更适合作为 Sim2Real 接口参考。

## 公开范围

| 层/组件 | 已核实内容 |
| --- | --- |
| [Link-U-OS 主仓库](https://github.com/Link-U-OS/Link-U-OS) | README 当前介绍 **Alpha**。主仓是 Dev Container、说明和 Git 子模块集成入口，不是把所有组件源码都放在同一仓。 |
| [rl_training](https://github.com/Link-U-OS/rl_training) | A2 的 Isaac Gym Preview 4 + PPO 训练；有 `a2_dh_stand` 示例和 ONNX 导出代码。这里是 Isaac Gym，不是 Isaac Lab。 |
| [rl_deploy](https://github.com/Link-U-OS/rl_deploy) | 有 MuJoCo 模型/启动项、`ros2_control` C++ 控制器、ONNX 示例文件，以及独立的 AimRL Python 观测与指令接口。 |
| **灵渠 OS 1.0 社区版** | 2027-01-02 实际匿名浅克隆清单和 CLI，清单内 54/54 个仓库均返回 main 的 40 位 Git SHA；另浅克隆 hal_ethercat、hal_imu 和 skill-service 验证源码与 LICENSE。 |
| 量产机型资产 | 清单 README 明确部分厂商驱动、固件及 RK3588 用户态组件需另取；hal_ethercat README 明确真实机型适配 backend 和配置不在公开框架内。不能据此宣称整机全部开源。 |

Alpha 三仓根许可证均为 **Mulan PSL v2**；1.0 清单为 MIT，CLI、抽查的两个 HAL 和 skill-service 为 Mulan PSL v2。其余组件、依赖与量产资产须逐项核对。版本与证据见[技术源归档](../../sources/repos/agibot-link-u-os.md)和[官方发布归档](../../sources/sites/agibot-link-u-os.md)。

## 1.0 社区版与 A3 的边界

- 最新清单提交 `b6eede7a`（2026-12-30）将 54 个项目的 revision 从固定提交改回 `main`。官方[版本固定指南](https://link-u-os.agibot.com/docs/02-core-capabilities/build-system/manifest-revision.html)描述固定 SHA 的流程，但本次实际清单并未固定。复现时须另外记录完整提交号，不能把分支名当成不可变版本。
- [A3 官方双域案例](https://link-u-os.agibot.com/docs/03-boards-and-cases/a3-robot.html)：HDU（RK3588S）负责感知与交互，MDU（RK3588）负责运动与执行；文档描述 Yocto Scarthgap、Linux 6.6.162 LTS + PREEMPT_RT、AimRT/ROS 2 Jazzy 与统一 HAL。公开清单有两个 A3 板卡配置，但仅凭板卡配置不代表整机量产镜像。
- [hal_ethercat](https://atomgit.com/linku/hal_ethercat)：公开的是主站框架、厂商插件 SDK 和脱敏配置，而非真实机型 backend；[hal_imu](https://atomgit.com/linku/hal_imu) 同样采用设备插件接口。[skill-service](https://atomgit.com/linku/skill-service) 是 MCP 服务，技能由结构化定义及预注册动作组成，不等于任意代码实时控制器。
- 无需购买板卡即可按官方 QEMU 指南尝试最小 ARM64 镜像；要求 Ubuntu 24.04 x86_64、至少 100 GB 磁盘，本次仅验证源码访问与静态边界，未同步全部源码、构建、启动 QEMU 或部署 A3。

## Alpha A2 流程总览

```mermaid
flowchart LR
  A["A2 模型和训练配置"] --> B["Isaac Gym + PPO"]
  B --> C["训练检查点"]
  C --> D["导出 ONNX"]
  D --> E["ros2_control 行走控制器"]
  E <-->|"关节命令 / 状态和 IMU"| F["legged_system 与 AimRT"]
  F <-->|"仿真后端"| G["MuJoCo A2"]
  F <-->|"真机后端"| H["HAL / EtherCAT 与 A2"]
```

## 核心原理：先对齐数据，再对齐频率

以公开 `rl_deploy` 的 C++ **baseline** 为例：每个观测帧 47 维，66 帧展平为 **3,102 维**。以下是单帧的 0-based 索引，不是电机编号：

| 索引 | 字段 |
| --- | --- |
| 0–4 | 步态相位的 sin/cos，前进、横移、偏航命令 |
| 5–16 | 12 个等效腿关节位置减默认角 |
| 17–28 | 12 个等效腿关节速度 |
| 29–40 | 12 个上次策略动作 |
| 41–43 | 机身角速度 |
| 44–46 | 机身 XYZ 欧拉角 |

ONNX 输出 **12 个腿部动作**，经裁剪，按 `默认角 + 0.5 × 动作` 得到等效关节目标，再向混合关节接口写入位置、速度、刚度、阻尼和前馈项。手臂不在这 12 个输出里。首次填充历史时清零的是「上一动作」段，不是整段真实本体状态。

| 节拍 | 证据和边界 |
| --- | --- |
| **1,000 Hz（配置值）** | `baseline.yaml` 的 controller_manager 更新频率。不能据此推定驱动器内部 PD 或 EtherCAT 的实测频率。 |
| **100 Hz（名义值）** | 行走模式下 `decimation=10`，`AcController` 每十个控制周期运行一次 ONNX；其余周期沿用上一次策略输出。 |
| Python SDK | 单独实现，示例 YAML 中 `hz` 与 `sync_hz` 均为 100；按 SDK 对齐观测帧运行，不是上述 C++ 控制器的插值环，也不保证实测节拍。 |

## 源码运行时序图

依据 [C++ 行走控制入口](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/deploy/rl_controllers/src/AcController.cpp)、[baseline 配置](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/deploy/rl_controllers/config/baseline.yaml)与 [硬件接口](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/deploy/legged_system/src/LeggedSystem.cpp)。仿真启动脚本和真机路径共享控制程序概念，后端和动力学误差仍需分别验证。

```mermaid
sequenceDiagram
    autonumber
    participant B as MuJoCo / 真机 HAL
    participant H as LeggedSystem
    participant C as ros2_control / AcController
    participant M as ONNX Runtime
    loop 行走模式的控制器更新
        B->>H: 电机状态和 IMU
        H->>C: 转换并联机构，提供等效关节状态
        opt 每 10 个控制周期
            C->>C: 写入本帧观测并更新历史
            C->>M: 推理 66 帧观测
            M-->>C: 12 个动作
        end
        C->>H: 由最新动作换算关节目标并写入混合命令
        H->>B: 映射为执行器命令
    end
```

## 工程实践

1. **先从仿真看接口**：按部署 README 找 `start_a2_t2d0_ultra.sh`、`start_rl_control_sim.sh` 和虚拟摇杆入口。先用仓库配套模型确认接口，再替换自己导出的模型。
2. **换策略先核对契约**：比对训练和部署提交、ONNX 形状、关节顺序、零位、IMU 坐标约定、动作限幅与频率。踝电机 A/B 不能直接当成 pitch/roll 输入。
3. **真机另验收**：官方部署指南明确了 A2 旗舰版硬件与 Ubuntu 22.04 / ROS 2 Humble 的条件。清点包版本和后端接口，在隔离条件下执行官方安全流程；仿真能走不代表真机验收完成。

## 局限与风险

- 本页包含 Alpha 静态源码核对和 1.0 社区仓库公开入口验证，**未构建容器/镜像、没有运行策略或验证真机**。
- 主仓 pin 的子模块提交与本次核对的各组件默认分支提交不同。不能把新 Python SDK 或某个 baseline 配置直接当作最初 Alpha 快照的能力；迁移时应固定版本。
- 1.0 社区源码、量产 A3 专有部件以及 Alpha A2 行走样例是不同范围。清单引用可读不等于全部仓库已克隆、依赖可获取或可复现构建；不把文档实时性宣称当作独立实测。

## 关联页面

- [AimRT](./cn-os-aimrt.md)：通信、模块生命周期和部署运行时，不等于 A2 行走策略。
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：把代码配置扩展到仿真回归、真机验收和可复测记录。

- [机器人软件系统集成](../methods/robot-software-integration.md)：对照运行时、硬件抽象、通信与部署边界。

## 参考来源

- [智元灵渠 OS 技术文档与代码归档](../../sources/repos/agibot-link-u-os.md)
- [智元 1.0 发布公告与开放边界](../../sources/sites/agibot-link-u-os.md)

## 推荐继续阅读

- [官方 Dev Container、产品包构建和部署指南](https://github.com/Link-U-OS/Link-U-OS/tree/main/document/cn)：看环境、包版本和目标机约束。
- [官方部署说明](https://github.com/Link-U-OS/rl_deploy/blob/main/README.zh_CN.md)：对照仿真启动、ros2_control 和 Python SDK 两条路径。

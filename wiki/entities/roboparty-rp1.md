---
type: entity
project_id: roboparty-rp1
project: https://roboparty.com/products/RP1
code: https://github.com/Roboparty/RP1
tags: [humanoid, hardware, open-source, ros2, roboparty]
status: complete
updated: 2026-12-07
related:
  - ./roboto-origin.md
  - ./roboparty.md
  - ./humanoid-robot.md
  - ./open-source-humanoid-hardware.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/sites/roboparty_rp1_official.md
  - ../../sources/repos/roboparty_rp1.md
original:
  - ../../sources/sites/roboparty_rp1_official.md
  - ../../sources/repos/roboparty_rp1.md
summary: "RP1（ROBOTO 01）是 RoboParty 面向研究与开发的人形机器人平台，官方公开硬件、机器人描述、固件、部署和训练等模块入口；各模块开放状态与许可证需按仓库核验。"
---

# RoboParty RP1（ROBOTO 01）

## 一句话定义

RP1（ROBOTO 01）是 RoboParty 发布的人形机器人开发平台，目标是把本体设计、仿真模型、底层系统、部署和学习工作流放在可检查、可扩展的开放体系中。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RP1 | RoboParty 1 / ROBOTO 01 | RoboParty 全栈人形机器人平台名称 |
| DoF | Degrees of Freedom | 产品页列出 RP1 24 DoF 与 RP1 Pro 30 DoF 配置 |
| CAD | Computer-Aided Design | 机械零件与整机设计源文件 |
| PCB | Printed Circuit Board | 电子控制板设计与生产文件 |
| BOM | Bill of Materials | 硬件装配所需物料清单 |
| URDF | Unified Robot Description Format | 机器人运动学与仿真描述格式 |
| MJCF | MuJoCo XML Format | MuJoCo 场景和模型描述格式 |
| ROS 2 | Robot Operating System 2 | 部署文档采用的机器人软件中间件 |
| CAN FD | Controller Area Network Flexible Data-rate | 关节驱动器与主控板之间的高速总线 |
| MCU | Microcontroller Unit | 主控板内负责运动调度、电源时序与急停的 480 MHz 实时单元 |

## 为什么重要

开源机器人硬件常见的断点是 CAD、驱动、仿真模型和策略部署分别散落，导致开发者很难确认一份策略对应哪台本体、哪组关节和哪套 I/O。RP1 的官方仓库总览与技术文档把这些模块放在同一项目入口，使训练模型、导出策略与真机电机映射共享同一套关节定义，并配套产品配置、仿真模型与分路线快速开始文档，便于按模块检查和扩展。

## 核心原理

RP1 是一组相互衔接的仓库和产品配置，而不是单一代码仓。总览仓库（`Roboparty/RP1`@`310a5c1`，2026-12-07 核查）本身只有 README、许可证、引用文件和图片（共 15 个文件），不含任何工程代码；其核心设计把全栈平台组织为**三层开放结构与四层软件/控制栈**：

- **电气与实时分离架构**（文档《简介》《电气系统与硬件设计》）：整机含 14 块板卡；主控板 `RBE-MAIN-RK3588S`（V1.6.1pro）采用应用处理器与实时控制分离设计——`RK3588`（6 TOPS NPU、8 GB LPDDR4x、32 GB eMMC）负责视觉、语音与推理，`480 MHz` 实时 MCU 负责运动调度、电源时序与硬线/433 MHz 独立急停（直接切断电机使能，不经过操作系统）。电源采用 48 V 主锂电池组 + 30 V 热插拔备用小电池双支路；背部接口板 `RBE_PWR_BACKHUB` 通过 USB 3.0 FPC 与千兆以太网连主控，并预留 Jetson Orin NX 16G 扩展位。
- **控制闭环与数据流**（总览 `architecture.svg` 与文档《简介》）：输入/感知（XR 动捕、手柄、急停、IMU、相机/雷达）→ 运控基座（`GMR` / `SOMA` / `HHTools` 动作重定向，与 `BeyondMimic` / `MimicLite` / `UFO` / `IBFM` / `PBFM` 运动策略）→ 实时控制（动作解码与并联踝串联解算，架构图标注控制 500 Hz；默认 24 轴部署步长 4 ms / 250 Hz、每 5 步 50 Hz 推理，单帧 81 维 × 3 帧 = 243 维输入，输出 24 维关节目标偏移 × 0.25 缩放）→ 整机执行（5 路 CAN-FD 接 `ROMOMO` 关节模组内置本地电流/速度/位置环，以及 `RP Hand` 灵巧手）。

每个子项目在本库有独立详情节点：

### 硬件与工具

| 子项目 | 详情节点 | 范围 |
|--------|----------|------|
| `rp1_hardware` | [RP1 Hardware](./rp1-hardware.md) | 机械源文件、电子、测试与装配 SOP |
| `ROMOMO` | [ROMOMO](./romomo.md) | 关节模组规格、图纸、文档与测试资料 |
| `rp_dexhand` | [RP Hand](./rp-hand.md) | 灵巧手产品文档、接线、配套应用、CAD 与模型，含 SDK 入口 |
| `rp1_test` | [RP1 Test](./rp1-test.md) | RP1 整机测试 |
| `roboparty_joystick` | [RoboParty Joystick](./roboparty-joystick.md) | 手柄与 App |

### 软件与系统

| 子项目 | 详情节点 | 范围 |
|--------|----------|------|
| `roboparty_deploy` | [roboparty_deploy](./roboparty-deploy.md) | RPO / RP1 部署框架与 imu / motor / inference / camera SDK |
| `RP1_description` | [RP1 Description](./rp1-description.md) | URDF / MJCF、网格与机器人配置 |
| `roboparty_train` | [roboparty_train](./roboparty-train.md) | Isaac Lab 训练工作区（RSL-RL、重定向） |
| `RP1_firmware` | [RP1 Firmware](./rp1-firmware.md) | Linux BSP、USB-CAN bridge、底层 SDK |

### Demo 与相关论文

| 子项目 | 详情节点 | 范围 |
|--------|----------|------|
| AMP | [robolab AMP](./roboparty-robolab-amp.md) | 对抗运动先验 locomotion 任务（`robolab` 仓内模块） |
| BeyondMimic | [robolab BeyondMimic](./roboparty-robolab-beyondmimic.md) | 全身动作跟踪任务（`robolab` 仓内模块） |
| Parkour | [robolab Parkour](./roboparty-robolab-parkour.md) | 感知式越障 locomotion（RP1 支持待发布） |
| MimicLite | [MimicLite](./mimiclite.md) | 通用人形运动跟踪训练 / 部署基础设施 |
| UFO | [UFO](./roboparty-ufo.md) | 无监督 RL（FB / TeCH）通用人形控制框架 |
| PBFM | [P-BFM](./paper-p-bfm.md) | 感知式行为基础模型 |
| IBFM | [I-BFM](./paper-i-bfm.md) | 奖励条件化的人形交互（搬运 / 推 / 踢箱） |
| INTACT-JEPA | [INTACT](./paper-intact.md) | JEPA 意图到动作映射（RP1 支持待发布） |
| 相关论文 | [PredActor](./paper-predactor.md)、[From Hitter to Player](./paper-from-hitter-to-player-humanoid-table-tennis.md)、[VIStream](./vistream.md) | README「Related papers」其余条目 |

### 生态入口

[Party OS](./party-os.md)、[Roboto Origin（RPO）](./roboto-origin.md)、[human-humanoid-tools](./human-humanoid-tools.md) 与 [ROMOMO](./romomo.md) 在 README 中作为 RoboParty 生态仓库展示。

## 官方规格与配置

RoboParty 产品页与文档《简介》列出 1.35 m 高（站立尺寸 1350 × 450 × 200 mm，大腿 250 mm、小腿 300 mm）、24 主动自由度的 RP1（单臂 500 mm、约 39 kg）与 30 主动自由度的 RP1 Pro（单臂 670 mm、约 41 kg，含电池和末端）。整机负载 3 kg、最高跑步速度 ≤4 m/s、爬坡 30°、最大台阶跨越 50 mm，100 mm 外径关节模组峰值扭矩标注 160 N·m（四款自研双级行星内转子模组）；采用 **6 Ah** 电池（48 V 主电池 + 30 V 热插拔备用小电池双电池设计，140 W USB-C 快充与磁吸充电，1.5 h 充电、标称约 3 h 续航）。1.3 版结构将髋关节 Pitch 电机上移、缩小双腿间距、手部电机改为串联方案并把关节截面改为圆形。

自由度统计口径需区分**身体运动关节**与**整机主动自由度**：

| 配置口径 | 身体运动关节（腿 + 腰 + 臂） | 头部 / 末端附加自由度 | 说明与仓库状态 |
|---|---|---|---|
| **24 轴**（`rp1_24dof`） | 6×2 + 2 + 5×2 = 24 | 头部 0（运控头）/ 假手 | 当前训练、Sim2Sim 与部署唯一完整贯通的配置 |
| **28 轴**（`rp1`） | 6×2 + 2 + 7×2 = 28（每臂腕部多 Yaw/Pitch 2 轴） | 头部 0 / 假手 | `RP1_description` 含模型，`roboparty_deploy` 仅有配置但缺 `policy.onnx` |
| **30 DoF**（RP1 Pro） | 28 身体关节 | + 2 自由度头部 | 产品页标配交互头、单目 RGB 与 6 自由度 RP Hand（11 机械自由度）；暂无公开训练/部署链路 |
| **42 DoF** | 28 身体关节 | + 2 头部 + 双 RP Hand（6×2） | 仅在 `RP1` 总览 README 配置表中列出，暂无完整资源 |

页面同时说明实际运动性能和续航受负载、地形、电池状态及软件配置影响；这些数字应视为厂商规格，不能代替统一负载和工况下的实测。

## 源码运行时序图

**不适用**：`Roboparty/RP1`@`310a5c1`（2026-12-07 核对）是总览仓库，仅含 `README.md`、`README.zh-CN.md`、`LICENSE`、`CITATION.cff` 与 `assets/` 下的图片，共 15 个文件，没有训练、推理、部署脚本或 CLI 入口，README 也没有可执行的运行步骤，只列出各子仓库的链接，所以没有可画的运行时调用关系。可运行的入口在各子仓库，请看对应详情节点，例如 [roboparty_deploy](./roboparty-deploy.md)、[roboparty_train](./roboparty-train.md)、[RP1 Firmware](./rp1-firmware.md)。

## 工程实践

官方《快速上手》与《部署流程》把开发路径拆成三条路线并最终汇入“模型 → 训练 → 导出 → Sim2Sim → 真机”：

1. **先核对版本和 DoF**：选择与实体机器人一致的 URDF/MJCF、执行器映射和控制配置。目前仅 **24 轴**（`rp1_24dof`）具备完整的“训练 → `play.py` 导出 `policy.pt` / `policy.onnx` → MuJoCo Sim2Sim（`sim2sim_rp1.3.py` / `sim2sim_rp1.3_bm.py`）→ 真机部署”链路；注意 `RP1_description` 的 `mjcf/rp1_flat.xml` 引用 28 轴 `robot.xml`，而训练仓同名的 `rp1_flat.xml` 引用 24 轴 `robot_24dof.xml`，切勿混用。
2. **先做仿真与训练核对**：无真机时可先按路线 A 安装 `mujoco` 运行 `RP1_description` 中的 `mjcf/rp1_flat.xml` 或官方 `rp1_hold_demo.py`（固定机身并用 PD 驱动双肩摆动）。训练侧《强化学习训练》文档的固定基线为 Python 3.11 + Isaac Sim 5.1.0 + Isaac Lab 2.3.2（`roboparty_train@613193a725`，任务名 `RP1.3-Flat`/`Rough`/`AMP`/`BeyondMimic`），而 [roboparty_train](./roboparty-train.md) 仓库 HEAD 已演进到 Isaac Lab 3.0 + RSL-RL 5.5.1 + Newton/MJWarp（任务名 `RP1-Flat` 等）；复现时须严格锁定源码提交与环境依赖。
3. **检查部署仓库状态与真机入口**：[roboparty_deploy](./roboparty-deploy.md) 主 README 仍把 RP1 专用部署指南标为 Coming soon，但文档与推理子仓 `robots/rp1_24dof/` 已落地配置与 ONNX，运行环境为 Ubuntu 22.04 + ROS 2 Humble（需在 `/etc/security/limits.conf` 开放 `rtprio 98` 与 `memlock unlimited`），上电后需确认 `can0–can3` 与 `can_hipnuc` 接口在线、用 `scripts/set_zero.py` 标零并执行 `./tools/start_robot.sh --robot rp1_24dof --policy default`（或 `beyondmimic`；未指定 `--robot` 时默认会加载 `rpo`）。`rp1_24dof/ufo` 缺 `FBcprAuxModel.onnx` 与 `latents/zs_66.npz`，28 轴 `rp1/default` 缺 `models/policy.onnx`，均不可直接启动。
4. **真机分阶段验证与急停边界**：标零、复位和首次推理可能突然输出力矩。官方文档要求使用承重保护架、清空工作区并保证物理急停可随手触及（手柄 X 键与 `/stop_inference` 仅属软件停止，不能替代物理急停）；Sim2Sim 通过不能视为真机安全或稳定的保证。
5. **逐仓检查许可**：产品的“全栈开放”定位不意味着所有子仓、第三方代码、模型或资产共享同一许可。文档《简介》明确硬件设计为 `CERN-OHL-W-2.0`、硬件文档为 `CC BY-SA 4.0`、固件与部署软件为 `GPL-3.0`、训练代码为 `BSD-3-Clause`，实施前仍须逐仓核对 `LICENSE` 与 `LICENSES.md`。

购买、组装或移植策略前，应以目标 Release 的 BOM、模型、标定文件与驱动配置为准。

## 机制与架构图

```mermaid
flowchart LR
    H["硬件与描述 (rp1_hardware / ROMOMO / RP1_description URDF-MJCF)"] --> T["训练工作区 (roboparty_train / Isaac Lab)"]
    T -->|"导出策略 (ONNX)"| S["MuJoCo 仿真检查 (Sim2Sim)"]
    S --> D["部署与固件 (roboparty_deploy / RP1_firmware USB-CAN)"]
    D --> R["RP1 真机验证 (24 DoF / 保护架与急停)"]
```

## 局限与风险

- **与 RPO 区分**：[Roboto Origin](./roboto-origin.md) 是 RoboParty 的另一套开源本体项目。不能把 RPO 参数、模型或策略训练结果直接当作 RP1 的属性。
- **训练与部署配置存在缺口**：训练仓仅见 24 轴训练配置（文档对应 `RP1.3-*`，最新仓对应 `RP1-*`），RP1 Parkour 仍未注册；部署端 `rp1_24dof/ufo` 缺 `FBcprAuxModel.onnx` 与 `latents/zs_66.npz`，28 轴 `rp1/default` 缺 `models/policy.onnx`，30 / 42 DoF 暂无可用模型、训练与部署链路。详见 [roboparty_train](./roboparty-train.md) 与 [RP1 Description](./rp1-description.md)。
- **文档与代码版本存在漂移**：文档站仍以 Isaac Sim 5.1.0 / Isaac Lab 2.3.2（`@613193a725`）为基线，而 `roboparty_train` HEAD 已迁至 Isaac Lab 3.0 + RSL-RL 5.5.1 + Newton/MJWarp；部署仓 README 仍将 RP1 部署标为 Coming soon；此外文档站 `RP1 White Paper`（`tech-report`）页面当前尚无正文或可下载 PDF。引用时须注明具体 commit 与文档页面。
- **规格不是独立测评**：峰值扭矩、速度、爬坡和续航为厂商页面指标，工况与持续时间会影响结果。
- **许可是多仓分立的**：RP1 总览仓库、硬件仓库、训练仓库与固件/部署仓库各自适用不同开源协议，第三方文件及部分二进制固件亦保留各自条款。

## 关联页面

- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md) — 模型→训练→导出→Sim2Sim→真机链路需要一致的 DoF、策略和执行器配置。

- [Roboto Origin（RPO）](./roboto-origin.md)
- [RoboParty（公司）](./roboparty.md)
- [人形机器人](./humanoid-robot.md)
- [开源人形机器人硬件方案对比](./open-source-humanoid-hardware.md)
- [Locomotion 任务](../tasks/locomotion.md)

## 参考来源

- [RoboParty RP1 官方产品与文档核查](../../sources/sites/roboparty_rp1_official.md)
- [RP1 官方仓库体系归档](../../sources/repos/roboparty_rp1.md)
- [RoboParty GitHub 组织](https://github.com/Roboparty)
- [RPO 官方聚合仓库](https://github.com/Roboparty/roboto_origin)

## 推荐继续阅读

- [RP1 官方技术文档](https://roboparty.com/documents/roboto-01)
- [RP1 GitHub 总览](https://github.com/Roboparty/RP1)
- [RP1 硬件设计文件](https://github.com/Roboparty/rp1_hardware)

# RoboParty RP1（ROBOTO 01）

> 来源归档（ingest · 官方代码仓库）

- **标题：** RP1: An OpenSource Full-Stack Platform for Agentic Humanoids
- **类型：** repo（官方仓库总览及分模块仓库）
- **来源：** RoboParty（GitHub 组织）
- **链接：** https://github.com/Roboparty/RP1
- **官方产品页：** https://roboparty.com/products/RP1
- **技术文档：** https://roboparty.com/documents/roboto-01
- **入库日期：** 2026-10-27（2026-12-07 复核 `310a5c1`）
- **许可证：** 总览仓库 GPL-3.0；子仓库各自维护许可证。硬件仓库声明 CERN-OHL-W-2.0，文档 CC BY-SA 4.0。
- **一句话说明：** RP1（ROBOTO 01）是 RoboParty 的开放式人形机器人平台；总览仓库导航到机械电气、关节模组、模型、固件、ROS 2 部署与训练等独立仓库。
- **沉淀到 wiki：** 是（`wiki/entities/roboparty-rp1.md`）
- **核对范围：** 通读 `/tmp/seq-repos/roboparty-rp1/`（`Roboparty/RP1`@`310a5c1`）全仓 15 个文件，包括 `README.md`、`README.zh-CN.md`、`LICENSE`（GPL-3.0）、`CITATION.cff` 及 `assets/architecture.svg` / `architecture-en.svg` 架构图文本
- **通读：** 已完成

## 官方仓库职责

| 仓库 | 官方说明 |
|---|---|
| [RP1](https://github.com/Roboparty/RP1) | 全栈平台总览；索引各模块，具体版本、配置与贡献入口以子仓库为准（本仓仅含 README/LICENSE/CITATION/assets，不含业务代码） |
| [rp1_hardware](https://github.com/Roboparty/rp1_hardware) | 机械源文件、电气拓扑、原理图、PCB 走线、Gerber、线束、热管理、测试与 SOP 装配指南 |
| [ROMOMO](https://github.com/Roboparty/ROMOMO) | 关节模组：驱动器原理图、PCB 走线、Gerber、固件与上位机 |
| [RP1_description](https://github.com/Roboparty/RP1_description) | URDF、MJCF 模型、3D 网格资源及机器人与 RP Hand 配置（README 列出 24 / 28 / 30 / 42 DoF 构型表，实际以描述仓发布为准） |
| [roboparty_deploy](https://github.com/Roboparty/roboparty_deploy) | 面向 RPO 与 RP1 的部署框架，提供 `imu`、`motor`、`inference`、`camera` 等 C++ / Python SDK；README 当前仍标 Coming soon，但文档与子仓已落地 `rp1_24dof` |
| [RP1_firmware](https://github.com/Roboparty/RP1_firmware) | Linux 底层 BSP、HPM USB-CAN 桥、底层 SDK 与软件包源 |
| [roboparty_train](https://github.com/Roboparty/roboparty_train) | 基于 Isaac Lab 的运动策略训练工作区（总览文字写 RPO locomotion policies，涵盖 AMP、BeyondMimic、Parkour 与 RSL-RL/动作重定向；子仓已包含 RP1 24 轴任务） |
| [RP1_TEST](https://github.com/Roboparty/rp1_test) | RP1 整机测试相关内容 |
| [roboparty_joystick](https://github.com/Roboparty/roboparty_joystick) | RoboParty 手柄与 Android App 控制接口 |
| [RP Hand](https://github.com/Roboparty/rp_dexhand) | 灵巧手文档、接线、配套软件、CAD 与模型，提供 C++ / Python / ROS 2 SDK 入口 |

## 控制架构与 Demo / 论文索引（取自 `README.zh-CN.md` 与 `architecture.svg`）

- **四层控制架构**：输入/感知（XR 动捕、手柄、急停；IMU、相机、雷达）→ 运控基座（运动重定向 `GMR · SOMA · HHTools`；运动策略 `BeyondMimic · MimicLite · UFO · IBFM · PBFM`）→ 实时控制（动作解码与串联解算，**控制 500 Hz**）→ 整机执行（`ROMOMO` 关节模组、`RP-hand` 灵巧手）及高频反馈闭环与急停链路。
- **Demo 索引**：`robolab` 内 AMP / BeyondMimic / Parkour、MimicLite、UFO、PBFM；IBFM、PredActor、INTACT-JEPA 均标注 *(即将支持 RP1)*。
- **Related papers**：P-BFM（`2610.15833`）、I-BFM（`2610.06129`）、PredActor（`2609.24840`）、From Hitter to Player（`2610.14067`）、INTACT（`2607.26056`）、VIStream。
- **生态卡片**：`ROMOMO`、`Party_OS`、`roboto_origin`、`human-humanoid-tools`。

## 可复现入口

官方 RP1 文档提供三条起步路径：

1. **仿真查看**：安装 MuJoCo，克隆 `RP1_description`，加载 MJCF 模型。
2. **策略训练与验证**：在支持的工作站按官方训练文档配置 Isaac Lab，再用 MuJoCo 做 Sim2Sim 验证。
3. **真机运行**：文档以 24 轴 RP1、Ubuntu 22.04 + ROS 2 Humble 和游戏手柄举例；首次标定与推理需要保护架和急停。

不要把同名文件或工作区混用：RP1_description 中的 `rp1_flat.xml` 与训练仓库中的 Sim2Sim 场景可能针对不同自由度配置。

## 维护与许可边界

- 官方总览说明贡献应提交到对应子仓库，不向总览仓库提模块 PR。
- 硬件仓库 README 明确硬件设计使用 CERN-OHL-W-2.0，文档为 CC BY-SA 4.0。
- RP1 总览仓库声明 GPL-3.0；其它子仓库、Git 子模块、二进制和第三方资产须分别阅读许可说明。
- RP1 产品页所述开放范围是厂商声明。能否复现某项能力仍取决于对应机器人配置、发布文件、权重/数据可用性和许可。

## 关联来源

- [RP1 官方产品与文档核查](../sites/roboparty_rp1_official.md)
- [RoboParty RP1 开源状态快照（2026-10-15）](../sites/roboparty_rp1_opensource_status_2026-10-15.md)
- [Roboto Origin 聚合仓库](./roboto_origin.md)

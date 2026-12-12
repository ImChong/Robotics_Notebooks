---
type: entity
tags: [mobile-manipulation, open-source, lerobot, imitation-learning, raspberry-pi]
status: complete
updated: 2026-12-12
project_id: lekiwi-mobile-manipulator
code: https://github.com/SIGRobotics-UIUC/LeKiwi
summary: "LeKiwi：低成本开源移动操作机器人，全向三轮（Kiwi）底盘 + SO-ARM 机械臂，Raspberry Pi，原生支持 LeRobot，Apache-2.0。"
related:
  - ./lerobot.md
  - ./painode-170-soarm100.md
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
  - ../overview/robot-open-source-wechat-githubstore-18-projects.md
sources:
  - ../../sources/repos/last500-20261212-0062-lekiwi-mobile-manipulator.md
  - ../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md
original: ../../sources/repos/last500-20261212-0062-lekiwi-mobile-manipulator.md
---

# LeKiwi

## 一句话定义

**LeKiwi** 是低成本开源移动操作机器人，仓库 [SIGRobotics-UIUC/LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BOM | Bill of Materials | 物料清单 |
| LeRobot | Hugging Face LeRobot | 开源机器人学习框架 |
| IL | Imitation Learning | 模仿学习 |
| DoF | Degrees of Freedom | 自由度 |

## 为什么重要

- LeRobot 生态里把 SO-ARM 扩展到移动操作的低成本样板。
- 在微信文章《想进入机器人领域吗？学习这18个开源项目就够了》中排第 **15** 位。

## 核心要点（据文章）

- 全向三轮（Kiwi）底盘 + SO-ARM 系列机械臂，使用 Raspberry Pi，原生支持 LeRobot（遥操作、数据采集、模仿学习）。
- 仓库提供 BOM、3D 打印文件、组装指南和软件说明；Apache-2.0。

## 工程实践

- 适合同时学习移动与操作：先装 SO-ARM 与底盘，再用 LeRobot 采集数据训练模仿学习策略。
- 以上规格与许可证均出自文章叙述，**未逐项核对官方仓库**；动手前请以官方 README/BOM 为准。

## 机制与架构图

```mermaid
flowchart LR
    Docs["开源设计资料 (BOM / 3D 打印文件 / 组装指南)"] --> Chassis["全向三轮 Kiwi 底盘"]
    Docs --> Arm["SO-ARM 系列机械臂"]
    Chassis --> Pi["Raspberry Pi 机载计算"]
    Arm --> Pi
    Pi --> LeRobot["LeRobot 原生软件栈 (遥操作 / 数据采集)"]
    LeRobot --> IL["模仿学习策略训练与移动操作部署"]
```

## 源码运行时序图

**不适用**（纯硬件设计与组装文档仓）：经核查 `SIGRobotics-UIUC/LeKiwi`（`main` 分支）全仓文件树，仓库内仅包含 3D 打印网格（`3DPrintMeshes/` STL/STEP）、仿真模型描述（`URDF/LeKiwi.urdf`、`URDF/JOINT_NAMES.md`）以及物料清单与装机文档（`BOM.md`、`3DPrinting.md`、`Assembly.md`、`DynamixelLeKiwi/`），**不含任何可运行的 Python/C++ 控制、遥操作或训练入口源码**。`README.md` 与 `DynamixelLeKiwi/README.md` 均将软件运行入口外链至 Hugging Face [LeRobot](./lerobot.md) 官方文档（`https://huggingface.co/docs/lerobot/lekiwi`）及派生提交 `SIGRobotics-UIUC/lerobot@cc4adff`。

- **已核查仓库文件（`SIGRobotics-UIUC/LeKiwi` @ `main`）：** `README.md`、`BOM.md`、`3DPrinting.md`、`Assembly.md`、`URDF/LeKiwi.urdf`、`URDF/JOINT_NAMES.md`、`DynamixelLeKiwi/README.md`、`DynamixelLeKiwi/BOM.md`、`DynamixelLeKiwi/3DPrinting.md`、`DynamixelLeKiwi/Assembly.md`（全仓无 `.py` / `.cpp` / `.sh` 可执行软件代码）。

## 局限与风险

- 本页仅基于一篇第三方公众号文章，规格数字可能随版本变化。
- 仓库迁移、分叉和许可证以官方当前状态为准。

## 核心机制

主底板孔径 3.5 mm、孔距 20 mm 是可扩展的机械接口；LeRobot 所描述的数据控制链与 Dynamixel 版零件仍需分别核对。

## 关联页面

- [lerobot](./lerobot.md)
- [painode-170-soarm100](./painode-170-soarm100.md)
- [manipulation](../tasks/manipulation.md)
- [imitation-learning](../methods/imitation-learning.md)
- [机器人开源项目 18 例（微信 GitHubStore）索引](../overview/robot-open-source-wechat-githubstore-18-projects.md)

## 推荐继续阅读

- [LeKiwi 仓库](https://github.com/SIGRobotics-UIUC/LeKiwi)

## 参考来源

- [一手原文核对](../../sources/repos/last500-20261212-0062-lekiwi-mobile-manipulator.md)：主底板孔径 3.5 mm、孔距 20 mm 是可扩展的机械接口；LeRobot 所描述的数据控制链与 Dynamixel 版零件仍需分别核对。

- [wechat_githubstore_18_open_source_robot_projects.md](../../sources/blogs/wechat_githubstore_18_open_source_robot_projects.md)

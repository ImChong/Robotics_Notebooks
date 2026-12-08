---
type: entity
tags: [roboparty, humanoid, open-source, hardware, infrastructure]
status: complete
updated: 2026-12-08
related:
  - ./roboto-origin.md
  - ./roboparty-rp1.md
  - ./party-os.md
  - ./paper-robohome.md
  - ../overview/roboparty-lab-party-os-technology-map.md
  - ./open-source-humanoid-hardware.md
  - ./humanoid-robot.md
  - ./mimiclite.md
  - ./roboparty-ufo.md
  - ./human-humanoid-tools.md
  - ./paper-tech-humanoid-control.md
  - ./paper-intact.md
  - ./unitree.md
sources:
  - ../../sources/sites/roboparty_motion_control_knowhow.md
  - ../../sources/repos/roboparty-train.md
  - ../../sources/sites/roboparty_com.md
  - ../../sources/sites/lab_roboparty_com.md
  - ../../sources/sites/roboparty_com_roboto_origin_doc.md
  - ../../sources/repos/roboto_origin.md
  - ../../sources/repos/party_os.md
  - ../../sources/repos/roboparty-intact-jepa.md
  - ../../sources/blogs/wechat_roboparty_lab_party_os_3_tools.md
  - ../../sources/repos/roboparty_train.md
  - ../../sources/sites/roboparty_rp1_opensource_status_2026-10-15.md
  - ../../sources/sites/roboparty_rp1_official.md
  - ../../sources/repos/roboparty_rp1.md
  - ../../sources/repos/roboparty_deploy.md
original:
  - ../../sources/repos/roboto_origin_readme_reading_rp3.md
summary: "RoboParty（上海萝博派对科技）是国内专注全栈开源双足人形的创业公司：Roboto Origin 整机开源基线 + RoboParty Lab / Party OS 研发基础设施（MimicLite、UFO、hhtools）；Lab 联署 INTACT 等世界模型工作。"
---

# RoboParty（萝博派对）

**RoboParty（上海萝博派对科技有限公司）** 是国内少数将「全栈开源双足人形」作为公司主线的创业团队：先以 [Roboto Origin](./roboto-origin.md) 开源整机与文档降低复现门槛，再以 [RoboParty Lab](https://lab.roboparty.com) 与 [Party OS](./party-os.md) 沉淀训练、控制与数据工具链基础设施。

## 一句话定义

RoboParty 是以「全栈开源双足人形」为主线的国内创业公司：整机基线 Roboto Origin 加 Lab / Party OS 研发基础设施。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RPO | Roboto Origin / RoboParty Origin | 萝博头原型机开源整机项目代号 |
| Party OS | Party Operating System | Lab 侧人形研发基础设施聚合层 |
| BFM | Behavior Foundation Model | 可复用、可 prompt 的身体运控基座 |
| HSI | Human-Scene Interaction | 人–场景交互（行走、攀爬等） |
| HOI | Human-Object Interaction | 人–物体交互（抓取、操作等） |
| VLA | Vision-Language-Action | 视觉–语言–动作多模态策略 |
| AGI | Artificial General Intelligence | 通用人工智能（公司愿景语境） |

## 为什么重要

1. **开源人形的新范式**：不只开源代码片段，而是公开硬件 BOM、训练、部署与 Know-How 文档，把「黑盒整机」拆成可学习、可复现的工程系统。
2. **整机 → 基础设施的演进**：2026 年起从 [Roboto Origin](./roboto-origin.md) 走向 [Party OS](./party-os.md)，显式解决年轻研究者「idea 输在基建」的问题。
3. **工程与学术双线**：Lab 侧同时推进 MimicLite（监督跟踪）、UFO（无监督 RL）、[TeCH](./paper-tech-humanoid-control.md) 等可对标 SONIC / BFM-Zero 的产出，并与 [mjlab](./mjlab.md) 等训练栈对齐；另联署 [INTACT](./paper-intact.md)（意图→动作无搜索世界模型，组织镜像 [Roboparty/INTACT-JEPA](https://github.com/Roboparty/INTACT-JEPA)）。
4. **生态位**：在国内开源人形谱系中与 [OpenLoong](./openloong.md)、[Berkeley Humanoid Lite](./berkeley-humanoid-lite.md) 等形成不同门槛与软件栈的对照（见 [开源人形硬件对比](./open-source-humanoid-hardware.md)）。

## 核心原理

公司的做法是把整机研发链路（结构、电子、训练、部署）公开为可复现的子仓库，再把运控方法沉淀为 Lab 工具。依据 roboto_origin README：原型四个月完成，可经淘宝采购与嘉立创打样自行组装，配合开源训练与部署代码实现行走与奔跑；聚合仓仅是子仓快照，贡献应提交到各子仓。详见下节「核心结构」。

## 核心结构

RoboParty 对外可理解为 **公司门户 + 整机开源 + Lab 基础设施** 三层：

```mermaid
flowchart TB
  RP["RoboParty 公司\nroboparty.com"]
  RPO["Roboto Origin\n整机开源基线"]
  LAB["RoboParty Lab\nlab.roboparty.com"]
  POS["Party OS\n研发底座"]
  RP --> RPO & LAB
  LAB --> POS
  POS --> ML["MimicLite"] & UFO["UFO"] & HHT["hhtools"]
  RPO -.->|"真机与数据"| POS
```

| 层级 | 入口 | 职责 |
|------|------|------|
| **公司** | [roboparty.com](https://roboparty.com) | 品牌、融资与里程碑、产品与支持 |
| **整机** | [Roboto Origin](./roboto-origin.md) | RPO 硬件/固件/训练/部署全栈开源 |
| **Lab** | [lab.roboparty.com](https://lab.roboparty.com) | 开放实验室、成果与招聘 |
| **基础设施** | [Party OS](./party-os.md) | 动作准备 → 监督跟踪 → 无监督控制工具链 |

### 公司信息（官网一手）

| 项目 | 内容 |
|------|------|
| 机构 | 上海萝博派对科技有限公司 |
| 成立 | 2025-02-21 |
| 团队背景 | 哈尔滨工业大学智能机器人方向 |
| 理念 | 低成本、高性能、开源共享 |
| GitHub | [github.com/Roboparty](https://github.com/Roboparty) |

### 里程碑（官网关于页，节选）

| 时间 | 事件 |
|------|------|
| 2025-04 | 人形研发启动；萝博头关键硬件 |
| 2025-12 | Roboto Origin 进入 Prototype |
| 2026-01 | 全栈开源 Roboto Origin |
| 2026-04 | AGIBOT World Challenge Reasoning to Action **全球第三** |
| 2026-05 | 天使+轮（顺为领投、小米战投追加） |
| 2026-07 | RoboParty Lab 成立；Party OS 首批三项工具链开源（见公众号一手）；Lab 联署 [INTACT](./paper-intact.md)（arXiv:2607.26056） |

## 公司技术路线（2026-12-08 复核）

路线的工程主线是 **[Roboto Origin](./roboto-origin.md)整机基线 → [Party OS](./party-os.md)可复用研发底座 → 运控与世界模型研究**。动作准备之后，[MimicLite](./mimiclite.md)监督跟踪和 [UFO / TeCH](./roboparty-ufo.md)无监督运控是并行选择，不能画成必须逐级替换的版本链。

| 阶段 / 分支 | 已有入口 | 阅读重点与边界 |
| --- | --- | --- |
| 整机工程 | Roboto Origin、完整研发文档 | 结构/电气/固件/模型描述 → 训练 → Sim2Sim → ROS 2 部署；聚合仓用于导航 |
| 知识与数据 | 运动控制 Know-How、hhtools、[RoboHome](./paper-robohome.md) | Know-How 已核查目录与部分正文，最近新增章节未确认；重定向与数据处理已有实现，RoboHome 场景生成已发布，完整轨迹生成未核实开放 |
| 监督跟踪 | MimicLite | 当前 PPO / ROA 训练、评测与部署组件，性能口径按具体版本读取 |
| 无监督运控 | UFO、TeCH | FB 与时间距离表征的不同路径；追踪训练数据、隐条件和 G1 真机接口 |
| 世界模型 | [INTACT](./paper-intact.md) | Lab 联署项目；上游训练/评测/权重已有入口，RoboParty fork 仍为预览 |
| 上层扩展 | [Party OS 官方五方向](https://roboparty.com/documents/party-os?doc=introduction&lang=zh) | 交互感知、全身操作之外，Agentic Humanoid 编排可调用技能，Agentic RSI 延伸至验证、授权与监管；不等于完整系统交付 |

网站入口：[RoboParty 公司路线](../../docs/company.html?id=roboparty)；详细阅读坐标继续使用[现有技术地图](../overview/roboparty-lab-party-os-technology-map.md)。核查依据见 [Party OS 来源补核](../../sources/repos/party_os.md)。

## RP1 开源进度（截至 2026-10-15）

RoboParty 的 GitHub 组织入口为 [github.com/Roboparty](https://github.com/Roboparty)。当前应区分已公开的 **RPO（Roboto Origin）** 与后续 **RP1**：RPO 的完整项目已开放；RP1 的硬件文件、固件、仿真模型和训练工具按路线图分批发布。**RP1 不应记作已经全栈开源**，新仓库和模块以 [GitHub 组织页](https://github.com/Roboparty)及[公司官网](https://roboparty.com/)后续公告为准。记录依据与复核入口见 [RP1 开源进度来源归档](../../sources/sites/roboparty_rp1_opensource_status_2026-10-15.md)。

| 项目 | 当前开源状态 | 后续核查入口 |
|------|--------------|--------------|
| RPO / Roboto Origin | 完整项目已开放；详见 [Roboto Origin 来源归档](../../sources/repos/roboto_origin.md) | [代码组织](https://github.com/Roboparty) · [官方文档](https://roboparty.com/roboto_origin/doc) |
| RP1 | 硬件文件、固件、仿真模型、训练工具按路线图分批发布；各模块开放状态可能不同 | [GitHub 组织](https://github.com/Roboparty) · [RoboParty 官网](https://roboparty.com/) |

## 源码运行时序图

**不适用**。公司总览没有一条覆盖 RPO、RP1 及全部硬件和软件的可运行入口。核对 [roboparty_train](./roboparty-train.md) 对应训练聚合仓，其发布以 robolab 和 rsl_rl 子模块分别提供环境、脚本与算法。真机侧是独立的 [roboparty_deploy](./roboparty-deploy.md)。各子项目在自身页面核查与展示。

> 核对依据（2026-12-07，静态阅读）：[`Roboparty/roboparty_train@c18e152b`](https://github.com/Roboparty/roboparty_train/tree/c18e152b72a7e52f36522b24c49ff13fd9c76429) 的 [`README.md`](https://github.com/Roboparty/roboparty_train/blob/c18e152b72a7e52f36522b24c49ff13fd9c76429/README.md)。

## 工程实践

按 roboto_origin README 的子仓分工上手：`rpo_hardware` 取结构与 BOM，`rpo_description` 取 URDF / MJCF，`roboparty_train` 在 IsaacLab 训练并 Sim2Sim 到 MuJoCo，`roboparty_deploy` 经 ROS2 部署，`roboparty_firmware` 负责固件与 USB2CAN。README 标注的软件栈为 ROS2 Humble、Isaac Sim 4.5.0、Isaac Lab 2.1.1、Python 3.10。实体机运行的后果由操作者自负，需先做充分安全测试。

## 常见误区 / 局限

- **误区 1：把 RoboParty 等同于单一仓库。** 整机开发在 `rpo_*` / `roboparty_*` 子仓；Lab 工具在 MimicLite、UFO、hhtools 等独立仓；聚合仓仅作导航。
- **误区 2：认为开源即低成本量产。** 文档强调淘宝采购 + 嘉立创打样可复刻，但仍需较强 Linux/ROS2/硬件调试能力；工业级可靠性与认证不在当前公开范围。
- **局限：** 商业产品线（如 Roboto 01）与 RP1 发布节奏在公开资料中仍在演进，wiki 以已开源模块与 Lab 已发布工具为准。

## HMI 开源主表入口

[roboparty_train](https://github.com/Roboparty/roboparty_train) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)。

主表定位：以 Git 子模块组织训练生态，串起 GMR 动作准备、AMP/BeyondMimic、跑酷任务、ONNX 导出与 MuJoCo Sim2Sim。本库以 RoboParty 组织页承载该训练入口，不另建 `roboparty-train` 实体。

覆盖核对见 [HMI 开源项目主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)。

## 关联页面

- [Roboto Origin（开源人形基线）](./roboto-origin.md)
- [Party OS（研发底座）](./party-os.md)
- [RoboParty Lab / Party OS 技术地图](../overview/roboparty-lab-party-os-technology-map.md)
- [开源人形机器人硬件方案对比](./open-source-humanoid-hardware.md)
- [MimicLite](./mimiclite.md) · [UFO](./roboparty-ufo.md) · [human-humanoid-tools](./human-humanoid-tools.md)
- [TeCH 论文实体](./paper-tech-humanoid-control.md)
- [INTACT 论文实体](./paper-intact.md) — Lab 联署意图→动作无搜索 WM
- [RP1 硬件制造资料](./rp1-hardware.md) · [ROMOMO 关节模组](./romomo.md) · [RP Hand 灵巧手](./rp-hand.md) · [RP1 Test 可靠性平台](./rp1-test.md) · [Roboparty Joystick](./roboparty-joystick.md) — RP1 硬件与工具子项目
- [roboparty_deploy](./roboparty-deploy.md) · [roboparty_train](./roboparty-train.md) · [RP1_description](./rp1-description.md) · [RP1_firmware](./rp1-firmware.md) — RP1 软件与系统子项目
- [robolab · AMP](./roboparty-robolab-amp.md) · [robolab · BeyondMimic](./roboparty-robolab-beyondmimic.md) · [robolab · Parkour](./roboparty-robolab-parkour.md) — RP1 Demo 中基于 robolab 仓库的三个训练任务；[VIStream](./vistream.md) — RP1 README 相关论文中的视觉-惯性工作（非 Roboparty 仓库）
- [Robbyant（蚂蚁灵波）](./robbyant.md) — 国内另一类开源路线：不做整机开源，开源 LingBot 感知→世界模型→VLA 模型栈
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)：RoboParty 以全栈开源双足人形 Roboto Origin 与后续 RP1 为核心载体，持续推进人形机器人在行走与奔跑等移动任务上的工程落地。
- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：旗下 Party OS 与 MimicLite 等工具链重点支持从动作重定向到全身运动跟踪策略的训练、Sim2Sim 验证与真机部署。

## 推荐继续阅读

- [RoboParty 官网](https://roboparty.com)
- [Roboto Origin 文档站](https://roboparty.com/roboto_origin/doc)
- [RoboParty Lab](https://lab.roboparty.com)
- [Party OS GitHub](https://github.com/Roboparty/Party_OS)
- [INTACT 组织镜像](https://github.com/Roboparty/INTACT-JEPA)

## 参考来源

- [运动控制 Know-How 目录与部分正文核查](../../sources/sites/roboparty_motion_control_knowhow.md)

- [roboparty_deploy 源码归档](../../sources/repos/roboparty_deploy.md)（<https://github.com/Roboparty/roboparty_deploy>）

- [roboparty_train 源码归档](../../sources/repos/roboparty_train.md)（<https://github.com/Roboparty/roboparty_train>）

- [roboparty_com.md](../../sources/sites/roboparty_com.md)
- [lab_roboparty_com.md](../../sources/sites/lab_roboparty_com.md)
- [roboparty_com_roboto_origin_doc.md](../../sources/sites/roboparty_com_roboto_origin_doc.md)
- [roboto_origin.md](../../sources/repos/roboto_origin.md)
- [party_os.md](../../sources/repos/party_os.md)
- [roboparty-intact-jepa.md](../../sources/repos/roboparty-intact-jepa.md)
- [wechat_roboparty_lab_party_os_3_tools.md](../../sources/blogs/wechat_roboparty_lab_party_os_3_tools.md)

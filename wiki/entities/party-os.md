---
type: entity
tags: [humanoid, open-source, infrastructure, roboparty, motion-tracking, reinforcement-learning, motion-retargeting]
status: complete
updated: 2026-12-08
original:
  - ../../sources/repos/party_os.md
related:
  - ./paper-robohome.md
  - ./roboparty.md
  - ../overview/roboparty-lab-party-os-technology-map.md
  - ./mimiclite.md
  - ./roboparty-ufo.md
  - ./paper-tech-humanoid-control.md
  - ./human-humanoid-tools.md
  - ./roboto-origin.md
  - ../concepts/motion-retargeting.md
  - ./nvidia-sonic.md
  - ../entities/mjlab.md
  - ../entities/paper-bfm-zero.md
  - ./partymimic.md
  - ./paper-predactor.md
  - ./paper-intact.md
  - ./paper-p-bfm.md
  - ./paper-i-bfm.md
  - ./paper-sadl-2611-21596.md
sources:
  - ../../sources/sites/roboparty_motion_control_knowhow.md
  - ../../sources/repos/party_os.md
  - ../../sources/sites/lab_roboparty_com.md
  - ../../sources/sites/roboparty_com.md
  - ../../sources/blogs/wechat_roboparty_lab_party_os_3_tools.md
summary: "Party OS 是 RoboParty Lab 的人形机器人研发基础设施聚合层，连接本体、数据、训练、动作工具链、Sim2Real 与开源发布；首批开源 MimicLite、UFO、hhtools 三项工具链。"
---

# Party OS：RoboParty 人形研发底座 | RoboParty Humanoid R&D Stack

**Party OS** 是 [RoboParty](./roboparty.md) 旗下 [RoboParty Lab](https://lab.roboparty.com) 对外沉淀的 **开放研发基础设施**，目标是把人形机器人研发中最耗时、最分散、最难复现的底层能力做成可复用模块，让开发者把时间花在真正前沿的问题上，而非反复从零搭建基建。

## 一句话定义

Party OS 是 RoboParty Lab 的人形机器人研发项目聚合与路线图：以动作数据、重定向、监督/无监督运动控制为基础，逐层连接感知交互、全身操作与 Agent 能力；它不是一个可直接安装的通用操作系统。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Party OS | Party Operating System | RoboParty Lab 研发底座聚合层（非传统 OS） |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| BFM | Behavior Foundation Model | 可复用、可 prompt 的身体运控基座 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |

## 为什么重要

1. **显式解决「idea 输在基建」**：本体、数据、动作处理、训练框架、真机部署、复现与影响力往往消耗年轻研究者大部分时间。
2. **从单机到 infra 的演进**：在 [Roboto Origin](./roboto-origin.md)「开源一台人形」之后，RoboParty 进一步走向 **建设开源人形机器人基础设施**。
3. **首批三段工具链已落地**：动作准备（hhtools）→ 监督跟踪（MimicLite）或无监督控制（UFO），并预留跨 codebase 部署层。

## 核心原理与结构

Party OS 首批开源子模块可理解为「三段流水线 + 一个聚合入口」：

| 模块 | 职责 | 详情页 |
|------|------|--------|
| [human-humanoid-tools](./human-humanoid-tools.md) | Human→Humanoid / R2R 动作重定向、数据质检与可视化 | 约 30s 级 retarget；Any Motion / Any URDF |
| [MimicLite](./mimiclite.md) | 监督学习通用运动跟踪训练与部署 infra | any4hdmi + mjhub；跨 SONIC/BFM-Zero/TWIST2 等部署 |
| [UFO](./roboparty-ufo.md) | 无监督 RL 控制全栈框架 | MJLab backend；BFM-Zero / [TeCH](./paper-tech-humanoid-control.md)；真机遥操 |
| **Party_OS 仓库** | 聚合入口与路线图 | [GitHub](https://github.com/Roboparty/Party_OS) |

当前索引还包括 [PredActor](./paper-predactor.md)（动作级扩散控制）和 [SADL](./paper-sadl-2611-21596.md)（表征学习）。Party OS 聚合仓为 GPL-3.0；子仓各自许可，数据集只提供上游索引。

```mermaid
flowchart TB
  PO["Party OS 聚合入口"]
  HHT["hhtools\n动作重定向"]
  ML["MimicLite\n监督跟踪"]
  UFO["UFO\n无监督 RL"]
  PO --> HHT & ML & UFO
  HHT --> ML & UFO
```

上图只表示首批工具及可能的数据流，并不表示跟踪训练必须先于无监督控制。

## 官方五方向路线图

从关节模组、整机及 SDK 出发，官方路线图把研发拆成五个方向；下表是能力演进，不是量产交付顺序。参见[官方五方向说明](https://roboparty.com/documents/party-os?doc=introduction&lang=zh)与[固定版中文路线图](https://github.com/Roboparty/Party_OS/blob/9e92119597fa07a3a479781f5dc00ffc6a36e092/assets/party-os-roadmap-zh.svg)。

| 方向 | 图中能力 | 已核实入口与边界 |
| --- | --- | --- |
| 底层运控 | 数据生成、重定向、无本体采集；监督与无监督 BFM；Sim2Real / Real2Sim | [RoboHome](./paper-robohome.md)公开场景生成；[hhtools](./human-humanoid-tools.md)输出可作动作参考；[MimicLite](./mimiclite.md)与[PartyMimic](./partymimic.md)是两条运动跟踪方案，[UFO](./roboparty-ufo.md)是无监督控制框架，共享的数据管线不等于必须串行训练。 |
| 交互感知 | 稳定感控、地形与场景交互（HSI）、搬运和球类等不同动态的物体交互（HOI） | [P-BFM](./paper-p-bfm.md)与[I-BFM](./paper-i-bfm.md)提供实例；P-BFM 官方指南的推理路径需要自行训练权重，I-BFM 仓库不含实机部署程序。 |
| 全身操作 | VLA / WAM、Real2Sim2Real、机载推理 | [INTACT](./paper-intact.md)是意图到动作块的研究项目；视觉控制基准不等同于 RP1 通用全身操作。 |
| Agentic Humanoid | EQA、任务规划与轮询、场景语义与导航、时间同步和物理延迟；把运控与 VLA 作为可调用技能 | 官方索引指向 ALFRED、OpenEQA、VLN-CE 等外部资料，并非 Party OS 发布的端到端调度器。 |
| Agentic RSI System | 规划、执行、验证，以及授权、价值约束与监管 | 官方路线图的扩展方向；在聚合仓未核实可端到端运行、验证自我改进并对真机部署的完整系统。 |

## 源码运行时序图

**真机运行时序不适用**：`Roboparty/Party_OS`（`main` 分支）定位为聚合索引与路线图仓库，经核查仅包含 `README.md` / `README_zh.md`、`docs/mimiclite-vs-partymimic*.md`、`assets/` 图表资源以及维护路线图与 Star 徽章的辅助脚本（`scripts/build_roadmap.py`、`scripts/update_stars.py`），不含机器人数据生成、训练、推理或真机控制的可运行代码。实际可运行的训练、重定向与部署入口分别维护在独立子仓库与对应实体页中（如 [human-humanoid-tools](./human-humanoid-tools.md)、[MimicLite](./mimiclite.md)、[PartyMimic](./partymimic.md)、[UFO](./roboparty-ufo.md)、[I-BFM](./paper-i-bfm.md)、[P-BFM](./paper-p-bfm.md)）。

维护者运行路线图脚本的时序如下；这是文档生成，不是控制器运行时序。

```mermaid
sequenceDiagram
    participant D as 维护者
    participant B as build_roadmap.py
    participant F as 资源目录
    participant P as Playwright
    D->>B: 按统一布局生成中英文
    loop 每种语言
        B->>F: 读取标志图并写出 SVG
        opt 未指定 svg-only
            B->>P: 用浏览器渲染 SVG 并截图
            P->>F: 输出同名 PNG
        end
    end
```

## 工程实践

**2026-12-08 核对：** 可先从 [RoboHome](./paper-robohome.md)构建或导出一个场景，或从 [hhtools](./human-humanoid-tools.md)生成动作参考。两条是不同的数据入口；未验证它们可不经格式适配直接组成训练链。


- **入口：** [lab.roboparty.com](https://lab.roboparty.com) 与 [Party_OS](https://github.com/Roboparty/Party_OS) 仓库。
- **选型建议：**
  - 上游动作/数据准备优先 [hhtools](./human-humanoid-tools.md)；
  - 监督跟踪与 **外部策略统一部署** 优先 [MimicLite](./mimiclite.md)；
  - 无监督 RL / BFM-Zero 类研究优先 [UFO](./roboparty-ufo.md)。
- **与学术栈对照：** 跟踪能力对标 [SONIC](./nvidia-sonic.md) 生态；无监督线对标 [BFM-Zero](./paper-bfm-zero.md)；训练 backend 与 [mjlab](./mjlab.md) 同层。

## 局限与风险

- **快速演进：** 2026-07 首批发布，API 与文档可能频繁变更。
- **性能数字：** 文内 GPU-hours、训练时长为自述，须以仓库复现为准。
- **路线图不等于交付：** RoboHome 已开放场景生成代码，不等于论文的完整轨迹流水线开放；标准化技能编排、机载集成与 Agent RSI 不应由单项研究成果推定。
- **知识入口：** README 直接列出[运动控制 Know-How 飞书文档](https://roboparty.feishu.cn/wiki/GvUxwKVeNiGa7kku6vEcvqfKn87)，本次重试已读取目录与部分正文，未确认新增章节；见[来源归档](../../sources/sites/roboparty_motion_control_knowhow.md)；完整研发文档与阅读坐标见[现有技术地图](../overview/roboparty-lab-party-os-technology-map.md)。

## 关联页面

- [RoboHome](./paper-robohome.md)：官方项目表列为 Infra 数据生成模块；公开全屋场景代码，论文的长程专家轨迹流水线另有发布边界。

- [RoboParty Lab / Party OS 技术地图](../overview/roboparty-lab-party-os-technology-map.md)
- [MimicLite](./mimiclite.md)
- [UFO（Roboparty）](./roboparty-ufo.md)
- [human-humanoid-tools](./human-humanoid-tools.md)
- [I-BFM](./paper-i-bfm.md) / [P-BFM](./paper-p-bfm.md)
- [Roboto Origin](./roboto-origin.md)
- [Motion Retargeting](../concepts/motion-retargeting.md)

- [强化学习](../methods/reinforcement-learning.md)：用于理解基于奖励的策略学习。
- [GMR 动作重定向](../methods/motion-retargeting-gmr.md)：对照跨本体运动映射。

## 参考来源

- [运动控制 Know-How 目录与部分正文核查](../../sources/sites/roboparty_motion_control_knowhow.md)

- [party_os.md](../../sources/repos/party_os.md)
- [lab_roboparty_com.md](../../sources/sites/lab_roboparty_com.md)
- [roboparty_com.md](../../sources/sites/roboparty_com.md)
- [Roboparty/Party_OS README（2026-12-08 复核）](https://github.com/Roboparty/Party_OS)
- [wechat_roboparty_lab_party_os_3_tools.md](../../sources/blogs/wechat_roboparty_lab_party_os_3_tools.md)

## 推荐继续阅读

- [Party OS GitHub](https://github.com/Roboparty/Party_OS)
- [RoboParty Lab 官网](https://lab.roboparty.com)
- [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md)

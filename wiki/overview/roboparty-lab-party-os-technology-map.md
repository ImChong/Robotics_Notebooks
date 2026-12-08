---
type: overview
tags: [roboparty, humanoid, open-source, infrastructure, motion-tracking, unsupervised-rl, motion-retargeting, survey]
status: complete
updated: 2026-12-08
original:
  - ../../sources/repos/party_os.md
  - ../../sources/sites/lab_roboparty_com.md
  - ../../sources/repos/mimiclite.md
  - ../../sources/repos/roboparty_ufo.md
  - ../../sources/repos/human_humanoid_tools.md
  - ../../sources/sites/roboparty_lab_tech_humanoid_control.md
related:
  - ../entities/roboparty.md
  - ../entities/party-os.md
  - ../entities/mimiclite.md
  - ../entities/roboparty-ufo.md
  - ../entities/paper-tech-humanoid-control.md
  - ../entities/paper-intact.md
  - ../entities/human-humanoid-tools.md
  - ../entities/roboto-origin.md
  - ./bfm-41-papers-technology-map.md
  - ./robot-training-stack-layers-technology-map.md
  - ../entities/nvidia-sonic.md
  - ../concepts/motion-retargeting.md
  - ../entities/mjlab.md
  - ../entities/paper-bfm-zero.md
  - ../comparisons/fb-bfm-zero-intact-mimic-vla-task-space.md
  - ../entities/paper-robohome.md
  - ../entities/partymimic.md
  - ../entities/paper-p-bfm.md
  - ../entities/paper-i-bfm.md
sources:
  - ../../sources/sites/roboparty_motion_control_knowhow.md
  - ../../sources/blogs/wechat_roboparty_lab_party_os_3_tools.md
  - ../../sources/sites/roboparty_com.md
  - ../../sources/sites/lab_roboparty_com.md
  - ../../sources/repos/party_os.md
  - ../../sources/repos/mimiclite.md
  - ../../sources/repos/roboparty_ufo.md
  - ../../sources/repos/roboparty-intact-jepa.md
  - ../../sources/sites/roboparty_lab_tech_humanoid_control.md
  - ../../sources/repos/human_humanoid_tools.md
  - ../../sources/blogs/zhihu_jagger_task_space_fb_bfm_intact_mimic_vla.md
summary: "依据 RoboParty 2026-07 Lab 成立公众号，把 Party OS 首批三项开源工具整理为「数据/重定向 → 监督跟踪 → 无监督控制 → 跨 codebase 部署」技术地图；并挂接 Lab 联署的 INTACT 无搜索世界模型；核心判断：从 ROBOTO Origin 单机开源走向可复用人形研发基础设施。"
---

# RoboParty Lab / Party OS 技术地图 | Technology Map

> **本页定位**：为 [RoboParty Lab 成立 · 三项工具链开源](https://mp.weixin.qq.com/s/DL-ypgpyLVnypxMwA5d5pw) 提供 **按研发链路组织的阅读坐标**；不复述各仓库安装细节，只保留 **Lab 定位、Party OS 底座分工、三项工具挂接、与 BFM/训练栈的交叉引用**。概念与工程细节见子实体页（均为 **complete**，非 stub）。

## 一句话定义

RoboParty Lab 把「好 idea 输在基建」的问题显式产品化：**Party OS** 作为研发底座，首批开源 **hhtools（动作重定向）、MimicLite（监督跟踪）与 UFO（无监督控制）** 三项工具，并预留跨 codebase 评测与 sim2real 部署层——方向是从 [Roboto Origin](../entities/roboto-origin.md) 的「开源一台人形」演进到「开源人形机器人基础设施」。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Party OS | Party Operating System | RoboParty Lab 人形研发基础设施聚合层 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| BFM | Behavior Foundation Model | 可复用、可 prompt 的身体运控基座 |
| R2R | Robot to Robot | 机器人到机器人动作互转通道 |
| HSI | Human Scene Interaction | 人–场景交互 |
| HOI | Human Object Interaction | 人–物体交互 |

## 为什么重要

- [Roboto Origin](../entities/roboto-origin.md) 已覆盖 **单机 DIY 五段流水线**（hardware → description → train → deploy → firmware）；本页补 **2026-07 起 Lab 级 infra 叙事**。
- [BFM 41 篇地图](./bfm-41-papers-technology-map.md) 回答学术 **运控基座** 脉络；MimicLite / UFO 提供 **RoboParty 工程化落点**（跟踪 infra + 无监督 RL 框架）。
- [训练栈分层](./robot-training-stack-layers-technology-map.md) 强调 mjlab 等 **time-to-robot**；UFO 明确以 [mjlab](../entities/mjlab.md) 为 backend。

## 流程总览：Party OS 首批三段工具链

```mermaid
flowchart LR
  subgraph DATA["数据与动作准备"]
    HHT["hhtools\nHuman→Humanoid / R2R\n30s retarget · Any URDF"]
  end
  subgraph SUP["监督跟踪层"]
    ML["MimicLite\nany4hdmi + mjhub\n小时级 tracking 训练"]
  end
  subgraph UNSUP["无监督控制层"]
    UFO["UFO\nMJLab backend\nBFM-Zero / TeCH 表征"]
  end
  subgraph DEPLOY["部署与互操作"]
    XCB["跨 codebase 评测层\nSONIC · BFM-Zero · TWIST2 …"]
    REAL["真机 · Pico/XR 遥操 · sim2real"]
  end
  HHT --> ML & UFO
  ML --> XCB --> REAL
  UFO --> REAL
```

## 父节点与子节点分工

| 层级 | 页面 | 角色 |
|------|------|------|
| **父 overview** | 本页 | 技术地图与链路坐标 |
| **父实体** | [Party OS](../entities/party-os.md) | 研发底座聚合入口 |
| **子实体** | [MimicLite](../entities/mimiclite.md) | 监督运动跟踪训练 + 跨 codebase 部署 infra |
| **子实体** | [UFO（Roboparty）](../entities/roboparty-ufo.md) | 无监督 RL 控制全栈框架 |
| **子实体** | [human-humanoid-tools](../entities/human-humanoid-tools.md) | 动作重定向与数据工作台 |

## Know-How 与完整研发文档入口

[Party OS 官方 README](https://github.com/Roboparty/Party_OS)将[《人形机器人运动控制 Know-How》](https://roboparty.feishu.cn/wiki/GvUxwKVeNiGa7kku6vEcvqfKn87)列为技术知识库；[Roboto Origin 完整研发文档](https://roboparty.com/roboto_origin/doc)对应整机工程与训练部署路径，见[文档归档](../../sources/sites/roboparty_com_roboto_origin_doc.md)。本地图作为网站公司路线的文档阅读坐标，不另建重复总节点。

**核查边界（2026-10-06）：** 按 Agent Reach 的 Jina Reader 路径重试已读开篇与学习路线部分正文，浏览器已核查目录；目录覆盖 OCP、LIP/ZMP、SLIP/VMC、WBC/TSID、MPC/NMPC、状态估计，以及 RL、Teacher–Student/DAgger、DreamWaq、PIE、重定向与 DeepMimic。示例偏伪代码，完整复现转各项目仓；未逐章深读或确认新增章节，见[来源归档](../../sources/sites/roboparty_motion_control_knowhow.md)。Party OS 的数据生成模块仍标「即将开源」，VLA / Agentic Humanoid 属演进规划。MimicLite 当前 README 已切到 PPO / ROA 策略及组件仓，下方首批工具描述中的耗时为历史发布口径，复现需按当前版本核对。

## 三项工具速查

| # | 工具 | 回答的问题 | Wiki |
|---|------|------------|------|
| 01 | **hhtools** | 人类/机器人动作如何 **快速、通用地** 变成目标 URDF 可执行参考？ | [human-humanoid-tools](../entities/human-humanoid-tools.md) |
| 02 | **MimicLite** | 跟踪策略如何 **小时级迭代**，并作为 **外部策略的统一部署层**？ | [mimiclite](../entities/mimiclite.md) |
| 03 | **UFO** | 无监督 RL 控制如何 **低门槛复现 SOTA** 并 **真机遥操部署**？ | [roboparty-ufo](../entities/roboparty-ufo.md) |

## Party OS 五方向：从本体到 Agentic RSI

[官方文档](https://roboparty.com/documents/party-os?doc=introduction&lang=zh)与[仓库固定版路线图](https://github.com/Roboparty/Party_OS/blob/9e92119597fa07a3a479781f5dc00ffc6a36e092/assets/party-os-roadmap-zh.svg)均列出底层运控、交互感知、全身操作、Agentic Humanoid 和 Agentic RSI System。分层证据与复现入口统一见 [Party OS 主节点](../entities/party-os.md#官方五方向路线图)。

- **能单独开始复现：** [RoboHome](../entities/paper-robohome.md)场景生成、[hhtools](../entities/human-humanoid-tools.md)重定向、[MimicLite](../entities/mimiclite.md) / [PartyMimic](../entities/partymimic.md) 跟踪、[UFO](../entities/roboparty-ufo.md) 无监督运控。先锁定机器人、控制接口及验证范围，再组合模块。
- **研究组件，不是整套交付：** [P-BFM](../entities/paper-p-bfm.md)、[I-BFM](../entities/paper-i-bfm.md)与[INTACT](../entities/paper-intact.md)分别提供感知运控、物体交互及世界模型入口。
- **路线规划：** EQA / VLN 与任务规划接到可调用的运控和 VLA 技能；RSI 层再扩展到效果验证、授权与监管。不能把第三方数据集索引当作 RoboParty 已有的 Agent 或 RSI 控制器。

## Lab 联署：意图→动作世界模型

| 工作 | 一句话 | Wiki |
|------|--------|------|
| **INTACT**（arXiv:2607.26056） | LeWM 学「动作→效果」；INTACT 补「意图→动作」同构读出，Direct **2.9–5.5 ms**、四任务宏 SR ~**95%**（相对宽搜约 **300×**） | [paper-intact](../entities/paper-intact.md) |

开源边界（2026-10-06）：规范仓 [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)已有训练、评测与权重入口；组织镜像 [Roboparty/INTACT-JEPA](https://github.com/Roboparty/INTACT-JEPA)仍是研究预览，不能用 fork 的状态代替上游。复现与版本边界见 [INTACT 实体](../entities/paper-intact.md)及[规范仓归档](../../sources/repos/intact-jepa.md)。

## 文内收束判断（策展）

| 判断 | 含义 |
|------|------|
| 基建 > 单点 demo | 三项工具覆盖 **数据准备 → 训练 → 部署** 中最耗时的重复建设 |
| MimicLite 双重角色 | 既是 **自有跟踪训练器**，也是 **跨 codebase 统一评测/部署 runtime** |
| UFO 补无监督线 | 与 MimicLite 监督跟踪形成 **互补**；集成 BFM-Zero 与 [TeCH](../entities/paper-tech-humanoid-control.md)（TLDR 时间距离表征） |
| hhtools 降上游摩擦 | Any Motion / Any URDF / R2R 把 retarget 从「每机型定制脚本」推向 **工作台** |
| 演进叙事 | ROBOTO Origin → RoboParty Lab：从单机开源到 **持续生长的开放技术系统** |
| WM 接口 | [INTACT](../entities/paper-intact.md) 把 Manipulation 方向的 World Model 从「预测+搜索」推进到 **无搜索意图读出**（上游已发布实现，组织 fork 仍为预览） |
| 任务坐标对照 | [FB / BFM-Zero / INTACT / Mimic / VLA](../comparisons/fb-bfm-zero-intact-mimic-vla-task-space.md) 把 MimicLite、UFO/BFM-Zero、INTACT 读成三种 latent 几何赌注，而非三条无关 demo |

## 工程实践

| 工具 / 模块 | 当前可运行入口与使用边界（2026-11-21 复核官方 README） |
|-------------|--------------------------------------------------------|
| **hhtools** | 桌面端 0.1.6（Win/Linux/macOS）或源码 `uv sync --locked --extra all && uv run hhtools web`，支持 CLI 与 MCP Agent 驱动；SMPL/SMPL-H/SMPL-X 与 GVHMR 权重需用户向原授权方自行获取 |
| **MimicLite** | 子模块已拆为 `EGalahad/mimic-lite`、`active-adaptation`、`sim2real` 与 `any4hdmi`；`scripts/train.py` 训练、`play.py` 导出 ONNX+YAML、`sim2real` 统一直连部署；已发布的 G1 PPO（92.3 GPU-h）与 ROA（173.2 GPU-h）模型训练条件不同于早期发布口径 |
| **UFO** | 基于 MJLab backend，`uv sync --locked` 后通过 `scripts/download_data.sh` 拉取数据，`run_train.sh --robot g1|rp1 --agent fb|tech` 训练，`run_inference.sh tracking|reward|goal` 推理（`reward` 模式仅支持 FB） |
| **Party OS 聚合仓** | `Roboparty/Party_OS` 为 GPL-3.0 聚合索引（2026-11 新增 PartyMimic、I-BFM、P-BFM、SADL）；不直接再分发数据集，各子仓与数据集保留各自独立许可证 |

## 局限与风险

- **路线规划与已发布代码的边界：** RoboHome 已发布场景生成代码；完整专家程序、轨迹库及统一 Agent / RSI 真机栈未在本次来源中确认。
- **混合许可不可混用：** `hhtools` 为 Apache-2.0、`MimicLite` 与 `Party_OS` 为 GPL-3.0、`UFO` 为 **CC BY-NC 4.0（非商业研究）**；商业项目选型须按子仓库单独合规审查。
- **平台与真机验证范围：** `UFO` 官方明确 **RP1 上的 TeCH 策略尚未真机测试**；`MimicLite` `docs/checkpoints.md` 显示 A3 原生集成 ONNX/sim2real 仍待验证；跨机器人直接套用权重易受关节限位与观测契约差异影响。
- **文档与报告口径差异：** 早期发布宣传中的训练耗时与当前多 GPU 实测配置存在口径变化；`MimicLite` 仓库内 `mimic-lite.pdf` 与 `TeCH` 成果页外链独立 PDF 本次均未通读，技术细节以各子仓库公开 README 与代码为准。

## 关联页面

- [Motion Retargeting](../concepts/motion-retargeting.md)
- [SONIC（规模化运动跟踪）](../entities/nvidia-sonic.md)
- [mjlab](../entities/mjlab.md)
- [BFM-Zero（论文实体）](../entities/paper-bfm-zero.md)
- [INTACT（意图→动作无搜索 WM）](../entities/paper-intact.md)
- [行为基础模型](../concepts/behavior-foundation-model.md)
- [Newton Physics](../entities/newton-physics.md)
- [Teleoperation](../tasks/teleoperation.md)
- [FB / BFM-Zero / INTACT / Mimic / VLA 任务空间表征对比](../comparisons/fb-bfm-zero-intact-mimic-vla-task-space.md)

## 参考来源

- [运动控制 Know-How 目录与部分正文核查](../../sources/sites/roboparty_motion_control_knowhow.md)

- [INTACT 规范仓与当前运行入口](../../sources/repos/intact-jepa.md)
- [Roboto Origin 完整研发文档](../../sources/sites/roboparty_com_roboto_origin_doc.md)

- [wechat_roboparty_lab_party_os_3_tools.md](../../sources/blogs/wechat_roboparty_lab_party_os_3_tools.md)
- [zhihu_jagger_task_space_fb_bfm_intact_mimic_vla.md](../../sources/blogs/zhihu_jagger_task_space_fb_bfm_intact_mimic_vla.md)
- [roboparty_com.md](../../sources/sites/roboparty_com.md)
- [lab_roboparty_com.md](../../sources/sites/lab_roboparty_com.md)
- [party_os.md](../../sources/repos/party_os.md)
- [mimiclite.md](../../sources/repos/mimiclite.md)
- [roboparty_ufo.md](../../sources/repos/roboparty_ufo.md)
- [roboparty-intact-jepa.md](../../sources/repos/roboparty-intact-jepa.md)
- [roboparty_lab_tech_humanoid_control.md](../../sources/sites/roboparty_lab_tech_humanoid_control.md)
- [human_humanoid_tools.md](../../sources/repos/human_humanoid_tools.md)

## 推荐继续阅读

- [RoboParty Lab 官网](https://lab.roboparty.com)
- [TeCH 成果页（RoboParty Lab）](https://lab.roboparty.com/outputs/tech)
- [INTACT 项目页](https://zju3dv.github.io/INTACT-JEPA/)
- [Party OS GitHub](https://github.com/Roboparty/Party_OS)
- [Roboto Origin 实体页](../entities/roboto-origin.md)
- [RoboParty 公司实体页](../entities/roboparty.md)

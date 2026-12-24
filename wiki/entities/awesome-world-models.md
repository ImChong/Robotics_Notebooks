---
type: entity
tags: [curated-list, world-models, wam, vla, model-based-rl, embodied-ai, autonomous-driving]
status: complete
updated: 2026-12-23
related:
  - ../overview/vla-wm-reading-roadmap-14-papers-technology-map.md
  - ./paper-sa-2607-07534-infinite-worlds-with-versatile-interactions-ling.md
  - ./paper-sa-2505-11528-ladi-wm-a-latent-diffusion-based-world-model-for.md
  - ./paper-sa-2602-11075-rise-self-improving-robot-policy-with-compositio.md
  - ./paper-sa-2601-03782-pointworld.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../methods/vla.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../overview/robot-world-models-action-consequence-technology-map.md
  - ./awesome-egocentric-vision.md
  - ./awesome-touch.md
  - ./awesome-real2sim2real.md
original:
  - ../../sources/repos/awesome-world-models-readme-reading.md
sources:
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
summary: "sun254667 维护的 Awesome World Models：覆盖范式分册、WAM/VLA、Model-Based RL、具身/驾驶/GUI 应用与仿真平台的学习友好型 World Model 策展清单；清单里的论文已拆成站内可点开的一页，并有按分组浏览的技术地图。"
---

# Awesome World Models（sun254667 精选集）

**Awesome World Models**（GitHub：[`sun254667/awesome-world-models`](https://github.com/sun254667/awesome-world-models)）是一份 **World Model 研究资源** 的 curated 列表：按 **范式 → 交互/WAM → MBRL → 应用域 → 数据/仿真** 组织论文、教程、数据集与平台入口，并提供中英双语 README。

## 一句话定义

面向 **研究入门与工业部署** 的 World Model **全谱索引入口**（从 Language/Video/3D·4D 范式到机器人与驾驶应用）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型（观测/状态演化） |
| WAM | World Action Model | 世界预测与动作生成联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略范式 |
| MBRL | Model-Based Reinforcement Learning | 用学得模型做规划/策略优化的 RL |
| 3D/4D | 3D / 4D World Modeling | 几何与时空占用/场景生成路线 |

## 为什么重要

- **降低检索成本**：把「什么叫 World Model」「怎么接到 VLA/WAM」「机器人 vs 驾驶」拆成可浏览分册，避免只盯单篇综述。
- **与站内 taxonomy 对齐**：§6 WAM & VLA、§7 MBRL、§8.1 Robotics 可直接挂到 [WAM](../concepts/world-action-models.md)、[生成式 WM](../methods/generative-world-models.md)、[机器人 WM 训练闭环](../overview/robot-world-models-training-loop-taxonomy.md)。
- **姊妹清单互补**：同维护者的 [Egocentric](./awesome-egocentric-vision.md) / [Touch](./awesome-touch.md) / [Real2Sim2Real](./awesome-real2sim2real.md) 分别补第一人称、触觉与迁移闭环横切面。

## 站内怎么读

清单里的论文已拆成站内可点开的一页，入口：

- **技术地图（全部分组表）：** [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- **清单目录：** [sun_awesome_wm_catalog.md](../../sources/papers/sun_awesome_wm_catalog.md)
- 清单里的论文若站内已有深读页，会直接指向那一页。

## 核心结构（怎么读）

| 区块 | 内容侧重 |
|------|----------|
| Surveys / Tutorials / Foundation | 定义、多轴 taxonomy、起步实现（如 minWM、StableWM） |
| Core Paradigms | Language / Video / 3D·4D / Latent / Object-Centric / Neuro-Symbolic / Foundation |
| Interactive + WAM & VLA | Cascaded vs Joint；WM 用于 VLA 训练与评测 |
| MBRL + Applications | 经典 Dreamer 系 → 具身操作/导航/loco-manip、驾驶、GUI Agents |
| Data / Techniques / Sim | 基准、记忆与推理加速、物理引擎与可微仿真 |

## 方法栈（清单的组织逻辑）

通读 README 全文（见 [通读归档](../../sources/repos/awesome-world-models-readme-reading.md)）后，清单可看成一条从「世界怎么表示」到「怎么用于决策」的栈：

1. **表示层（§4）**：语言 / 视频 / 3D·4D / 潜空间（JEPA、DINO-WM 一类）/ 物体中心 / 符号·神经符号 / 通用基础模型（Cosmos、Genie 等）七类范式。
2. **交互层（§5）**：把视频生成改造为可按动作交互、带长程记忆的模型（含游戏与开放世界）。
3. **决策接口层（§6–§7）**：WAM / VLA 分级联、联合统一、「WM 用于 VLA 训练与评测」三类；MBRL 分经典系列（Dreamer、TD-MPC2）、连续控制、离线与泛化。
4. **应用与支撑层（§8–§12）**：机器人六个子类（基础 / 操作 / 导航 / 足式 / 与策略学习 / 策略评测）、驾驶、GUI、科学、社会仿真；数据集与基准、记忆 / 后训练 / 高效推理、仿真平台、理论与立场。
5. **收尾（§13–§14）**：相关清单与「关键研究挑战」——持久状态核心、物理落地、指令泄漏、反事实可控性、模型失配下的重规划、反应能力评估、模态感知蒸馏、可验证性。

清单收录标准偏好顶会顶刊；许可 CC0 1.0。

## 源码运行时序图

**不适用**。这是世界模型论文、数据、仿真平台和评测的策展索引，README 的实现链接指向各作者仓库。清单本身没有世界模型训练或推理入口。

> 核对依据（2026-12-07，静态阅读）：[`sun254667/awesome-world-models@863e9720`](https://github.com/sun254667/awesome-world-models/tree/863e9720da6a760bf2f8a1b5bc69cd5cb2f672fa) 的 [`README.md`](https://github.com/sun254667/awesome-world-models/blob/863e9720da6a760bf2f8a1b5bc69cd5cb2f672fa/README.md)。

## 工程实践（怎么用这份清单）

- **按任务选入口**：做操作选 §8.1.2 与 §6；做评测选 §8.1.6、§9 与 §11.5（清单中 WorldArena、World-in-World、WorldEval 等并列）；做上手实现看 §2（Nano World Models、minWM、StableWM）。
- **先看综述再下钻**：§1 含 World Action Models 综述、机器人学习综述、WM 评测立场文章（L0–L7 阶梯）等，可先定术语边界。
- **每条只给一句话亮点**：选型后须回到论文 / 项目页核对结论与开源状态（推断：清单本身不做复现或质量筛查）。
- **跟踪热点**：带 🆕 标记的条目为近期新增，适合追新；与站内 [技术地图](../overview/sun-awesome-wm-technology-map.md) 对照可看已深读的部分。

## 机制与架构图

```mermaid
flowchart TD
  Intro["§1-§3 Surveys / Tutorials / Foundation（定义、评测阶梯与 minWM / StableWM 起步）"] --> Rep["§4 表示层（语言 / 视频 / 3D-4D / 潜空间 JEPA·DINO-WM / 物体中心 / 神经符号 / Cosmos·Genie）"]
  Rep --> Inter["§5 交互层（动作交互与长程记忆）"]
  Inter --> Dec["§6-§7 决策接口层（WAM / VLA 级联与联合；MBRL：Dreamer / TD-MPC2）"]
  Dec --> App["§8-§12 应用与支撑层（机器人操作/导航/足式、驾驶、GUI + 数据集基准与物理/可微仿真）"]
```

## 局限与使用注意

- **清单滞后**：awesome 依赖 PR 维护；关键论文以 arXiv / 官方仓为准。
- **非可运行栈**：无训练代码；条目开源状态需逐条核项目页。
- **与 Awesome-WAM 分工**：OpenMOSS [Awesome-WAM](../../sources/repos/awesome-wam-openmoss.md) 深耕 WAM 两条架构线；本清单覆盖更广的 WM 全谱。

## 关联页面

- [VLA / 世界模型 14 篇阅读路线](../overview/vla-wm-reading-roadmap-14-papers-technology-map.md) — LaDi-WM / RISE / PointWorld 已从清单索引升级为独立深读页
- [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) — 清单论文逐条可点开
- [Learning to Drive from a World Model](./paper-sa-2504-19077-learning-to-drive-from-a-world-model.md) — 自动驾驶分组中，用学习式仿真器闭环生成策略训练状态的案例。
- [World Action Models（WAM）](../concepts/world-action-models.md) — 联合世界–动作范式
- [Generative World Models](../methods/generative-world-models.md) — 生成式 / 视频世界模型方法页
- [Model-Based RL](../methods/model-based-rl.md) — 清单 §7 经典与连续控制对照
- [VLA](../methods/vla.md) — 与 WAM/WM-for-VLA 评测交叉
- [机器人世界模型训练闭环](../overview/robot-world-models-training-loop-taxonomy.md)
- [动作后果技术地图](../overview/robot-world-models-action-consequence-technology-map.md)
- [Awesome Egocentric Vision](./awesome-egocentric-vision.md) / [Awesome Touch](./awesome-touch.md) / [Awesome-Real2Sim2Real](./awesome-real2sim2real.md) — 同系列姊妹清单
- [DINO-WM](./paper-sa-2411-04983-dino-wm-world-models-on-pre-trained-visual-featu.md) — 清单收录：在预训练视觉特征上学世界模型并做零样本规划

## 参考来源

- [sources/repos/awesome-world-models.md](../../sources/repos/awesome-world-models.md)
- [sources/papers/sun_awesome_wm_catalog.md](../../sources/papers/sun_awesome_wm_catalog.md)

## 推荐继续阅读

- [GitHub 仓库 README（英文全文）](https://github.com/sun254667/awesome-world-models)
- [中文 README](https://github.com/sun254667/awesome-world-models/blob/main/README.zh-CN.md)
- [OpenMOSS Awesome-WAM](https://github.com/OpenMOSS/Awesome-WAM) — WAM 专题策展对照

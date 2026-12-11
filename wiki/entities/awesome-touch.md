---
type: entity
tags: [curated-list, tactile, visuo-tactile, vla, world-models, wam, contact-rich, sim2real]
status: complete
updated: 2026-12-11
related:
  - ../overview/sun-awesome-touch-technology-map.md
  - ../overview/hub-tactile.md
  - ../concepts/tactile-sensing.md
  - ../concepts/visuo-tactile-fusion.md
  - ../concepts/contact-rich-manipulation.md
  - ../queries/tactile-feedback-in-rl.md
  - ./paper-touchworld-tactile-foundation-dexterous-manipulation.md
  - ./paper-vitacworld.md
  - ./paper-vt-wam-visuotactile-contact-rich.md
  - ./paper-taco-tactile-sensor-benchmark.md
  - ./awesome-world-models.md
  - ./awesome-real2sim2real.md
original:
  - ../../sources/repos/awesome_touch_readme_reading_at3.md
sources:
  - ../../sources/repos/awesome-touch.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
summary: "sun254667 维护的 Awesome Touch：2025–2026 触觉操作精选集；清单里的论文已拆成站内可点开的一页，并有按分组浏览的技术地图。"
---

# Awesome Touch（sun254667 精选集）

**Awesome Touch**（GitHub：[`sun254667/awesome-touch`](https://github.com/sun254667/awesome-touch)）是一份面向 **接触丰富操作** 的触觉研究 curated 列表：时间窗锁定 **2025.01–2026.07**，强调触觉与 **VLA / World Models / WAM** 的融合，而非泛泛的传感器硬件汇编。

## 一句话定义

**触觉 × 语言–动作模型** 的近期文献索引入口（VTLA、视触觉 WM、Tactile WAM、策略与 Sim2Real）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作统一策略 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| WM | World Model | 视触觉前向预测 / foresight |
| Sim2Real | Simulation to Real | 触觉仿真到真机迁移 |
| HOI | Hand–Object Interaction | 接触丰富手物交互场景 |

## 为什么重要

- **视觉有盲区**：插入、滑移、软体接触下触觉是「接触真相」；清单把 2025–2026 的 VLA/WM 融合工作集中可见。
- **与站内触觉链对齐**：可挂到 [触觉知识链](../overview/hub-tactile.md)、[Tactile Sensing](../concepts/tactile-sensing.md)、[Visuo-Tactile Fusion](../concepts/visuo-tactile-fusion.md)。
- **挑战表述可操作**：README 归纳 Tactile Pollution、Modality Collapse、数据稀缺等，适合作为选型时的风险清单。

## 站内怎么读

- **技术地图：** [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- **清单目录：** [sun_awesome_touch_catalog.md](../../sources/papers/sun_awesome_touch_catalog.md)
- 清单里的论文若站内已有深读页，会直接指向那一页。

## 核心结构（怎么读）

| 区块 | 内容侧重 |
|------|----------|
| Surveys | 多模态传感 taxonomy、人形 loco-manip 中的全身触觉角色 |
| Tactile VLA | UniTacVLA / OmniVTLA / TacMamba 等统一与异步融合 |
| Visuo-Tactile WM | OmniVTA、ViTacWorld、TouchWorld、ContactWorld |
| Tactile WAM | 接触丰富场景下的世界–动作联合 |
| Policy / Sim2Real / Hardware / Data | IL·RL·Diffusion；触觉仿真迁移；传感器与基准 |

## 核心原理（清单的组织逻辑）

> 依据 upstream README 通读（[归档](../../sources/repos/awesome_touch_readme_reading_at3.md)）。

- **按"触觉如何进入决策"分层**：VLA 直接融合（TacFiLM、AT-VLA 的自适应注入）→ 视触觉 WM 先预测后决策 → WAM 联合预测与动作 → 策略学习 / 仿真 / 硬件 / 数据作支撑。
- **快慢分工是反复出现的模式**：如 TacMamba 的 100Hz 触觉编码器（System 1）+ 按需查询压缩触觉历史的 VLA（System 2）；OmniVTA 的 60Hz 反射控制器。
- **README 自述的关键挑战**：Tactile Pollution、Modality Collapse、数据稀缺、预测与执行的时序错位、传感器泛化（推断：选型时可逐条对照论文是否处理）。

## 源码运行时序图

**不适用**。清单按触觉硬件、数据和感知方法分组。与传感器驱动、记录、推理相关的链接都需要回到具体项目核查，清单自身没有对应入口。

> 核对依据（2026-12-07，静态阅读）：[`sun254667/awesome-touch@ac4c3312`](https://github.com/sun254667/awesome-touch/tree/ac4c33125477fff9c531249d034a5dbd75aef87c) 的 [`README.md`](https://github.com/sun254667/awesome-touch/blob/ac4c33125477fff9c531249d034a5dbd75aef87c/README.md)。

## 工程实践

- **选型路径**：先看数据集表（OmniViTac、ObjTac、ContactWorld 等）判断是否有可用数据，再按任务选 VLA / WM / WAM 分区。
- **仿真起步**：Sim2Real 区有 TacSL、Taccel、UniVTAC 等触觉仿真平台，可先在仿真中验证触觉表征（推断：真机迁移效果需看各论文原文）。
- **许可**：README 末尾声明 CC0 1.0；引用论文仍以各自许可为准。

## 机制与架构图

```mermaid
flowchart TD
  Base["基础支撑（Data：OmniViTac / ObjTac + Hardware 传感器 + Sim2Real：TacSL / Taccel + Policy）"] --> VLA["Tactile VLA（直接/自适应融合，如 TacFiLM / AT-VLA / TacMamba）"]
  Base --> WM["Visuo-Tactile WM（先预测后决策，如 OmniVTA / ViTacWorld / TouchWorld）"]
  VLA --> WAM["Tactile WAM（接触丰富场景世界预测与动作联合建模）"]
  WM --> WAM
  FastSlow["快慢分工模式（高频触觉编码/反射控制 System 1 + 按需 VLA 查询 System 2）"] --> VLA
  FastSlow --> WM
```

## 局限与使用注意

- **时间窗窄**：刻意聚焦 2025–2026；经典 GelSight 系硬件综述需另查站内概念页与更早文献。
- **清单 ≠ 可复现**：多数条目需单独核代码/数据集是否开放。
- **模态塌缩风险**：高带宽视觉易淹没稀疏触觉——工程上优先看「融合时机 / 残差表征 / 异步反射」类设计。

## 关联页面

- [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) — 清单论文逐条可点开
- [触觉与力觉（知识链汇总）](../overview/hub-tactile.md)
- [Tactile Sensing](../concepts/tactile-sensing.md) / [Visuo-Tactile Fusion](../concepts/visuo-tactile-fusion.md)
- [Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md)
- [Tactile Feedback in RL（Query）](../queries/tactile-feedback-in-rl.md)
- [TouchWorld](./paper-touchworld-tactile-foundation-dexterous-manipulation.md) / [ViTacWorld](./paper-vitacworld.md) / [VT-WAM](./paper-vt-wam-visuotactile-contact-rich.md)
- [TacO 触觉传感器基准](./paper-taco-tactile-sensor-benchmark.md)
- [Awesome World Models](./awesome-world-models.md) / [Awesome-Real2Sim2Real](./awesome-real2sim2real.md)
- [TF-ART 触觉/力觉综述](./paper-tf-art-tactile-force-survey.md) — 管线轴 taxonomy，时间窗更宽；不是本清单镜像
- [Tactile Impedance Control（基于触觉反馈的阻抗控制）](../methods/tactile-impedance-control.md)：衔接清单收录的视触觉策略与基于指尖触觉反馈的自适应阻抗控制方法。
- [Manipulation](../tasks/manipulation.md)：聚焦插孔、防滑移与软体接触等高度依赖触觉传感消除视觉盲区的机器人操作任务。

## 参考来源

- [sources/repos/awesome-touch.md](../../sources/repos/awesome-touch.md)
- [sources/papers/sun_awesome_touch_catalog.md](../../sources/papers/sun_awesome_touch_catalog.md)

## 推荐继续阅读

- [GitHub 仓库 README](https://github.com/sun254667/awesome-touch)
- [ViTacWorld（arXiv:2607.22530）](https://arxiv.org/abs/2607.22530) — 清单内视触觉 WM 代表
- [TouchWorld（arXiv:2607.07287）](https://arxiv.org/abs/2607.07287) — 预测–反应触觉 foundation

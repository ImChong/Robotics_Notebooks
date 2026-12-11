---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2026-10-06
arxiv: "2508.01361"
venue: "arXiv 2025"
summary: "Unifies perception, language, and tactile feedback in aerial robotics and VR; processes visual inputs and language instructions via fine-tuned OpenVLA backbone; achieves 56.7% success for target acquisition and 100% accu"
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
original:
  - ../../sources/papers/sun_awesome_touch_2508_01361_vlh-vision-language-haptics-foundation-m.md
sources:
  - ../../sources/papers/sun_awesome_touch_2508_01361_vlh-vision-language-haptics-foundation-m.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
---

# VLH

**VLH: Vision-Language-Haptics Foundation Model** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 019/065** 篇，分组 **22 Tactile-Enhanced VLA with Foundation Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Unifies perception, language, and tactile feedback in aerial robotics and VR; processes visual inputs and language instructions via fine-tuned OpenVLA backbone; achieves 56.7% success for target acquisition and 100% accuracy in texture discrimination.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Unifies perception, language, and tactile feedback in aerial robotics and VR; processes visual inputs and language instructions via fine-tuned OpenVLA backbone; achieves 56.7% success for target acquisition and 100% accuracy in texture discrimination.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["自我中心相机：VR 中用户第一视角（VR 帧）"] --> D["两帧 640×320 俯视图（真实飞行 + VR，位置姿态对齐）"]
    B["外部相机：真实场景俯视图"] --> D
    C["自然语言指令"] --> E["VLH 模型：LoRA 微调的 OpenVLA-7b（INT8 量化，HPC 服务器经 Flask API 提供）"]
    D --> E
    E --> F["7 维动作向量 (Vx, Vy, Vz, Hx, Hy, Hz, Hv)"]
    F --> G["速度 Vx, Vy, Vz：经 ROS / MAVROS 控制无人机飞控（ArduPilot）"]
    F --> H["触觉 Hx, Hy, Hz, Hv：OrangePi 5B 经 I2C PCA9685 驱动舵机，带动两组倒置五连杆阵列输出力与振动"]
    G --> I["新一帧画面，逐帧闭环（约 4–5 Hz）"]
    H --> I
    I --> D
```

图依据：论文 §3.1 系统架构、§3.2 VLH 模型 / Fig.1、Fig.2；闭环箭头依据“逐帧控制循环”的文字描述。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 019/065 |
| 分组 | 22 Tactile-Enhanced VLA with Foundation Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2508.01361> |

## 核心机制（归纳）

### 策展导读要点

Unifies perception, language, and tactile feedback in aerial robotics and VR; processes visual inputs and language instructions via fine-tuned OpenVLA backbone; achieves 56.7% success for target acquisition and 100% accuracy in texture discrimination.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2508.01361) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **22 Tactile-Enhanced VLA with Foundation Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「VLH」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **22 Tactile-Enhanced VLA with Foundation Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2508.01361 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_touch_2508_01361_vlh-vision-language-haptics-foundation-m.md`](../../sources/papers/sun_awesome_touch_2508_01361_vlh-vision-language-haptics-foundation-m.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2508.01361>
- [arXiv PDF](https://arxiv.org/pdf/2508.01361)：已通读方法部分（实验与附录以略读为准）：§3 System Overview（3.1–3.2）与 §4 数据集与训练流程；§5 仅略读

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2508.01361)

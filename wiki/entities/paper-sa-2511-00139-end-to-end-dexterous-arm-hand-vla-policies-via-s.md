---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2026-10-06
arxiv: "2511.00139"
venue: "arXiv 2025"
summary: "Shared Autonomy framework where human guides arm pose via VR teleoperation while autonomous DexGrasp-VLA policy handles hand control using real-time tactile and visual feedback."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
  - ../entities/paper-nestdex.md
original:
  - ../../sources/papers/sun_awesome_touch_2511_00139_end-to-end-dexterous-arm-hand-vla-polici.md
sources:
  - ../../sources/papers/sun_awesome_touch_2511_00139_end-to-end-dexterous-arm-hand-vla-polici.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
---

# End-to-End Dexterous Arm-Hand VLA Policies via Shared Autonomy

**End-to-End Dexterous Arm-Hand VLA Policies via Shared Autonomy** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 002/065** 篇，分组 **21 Unified Vision-Tactile-Language-Action Frameworks**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Shared Autonomy framework where human guides arm pose via VR teleoperation while autonomous DexGrasp-VLA policy handles hand control using real-time tactile and visual feedback.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Shared Autonomy framework where human guides arm pose via VR teleoperation while autonomous DexGrasp-VLA policy handles hand control using real-time tactile and visual feedback.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["(a) 触觉 DexGrasp-VLA 手部策略"]
        A1["参数化力控（68 条）+ 遥操作重定向（150 条）混合数据"] --> A2["仅用本体 + 触觉的“盲”LSTM 策略，行为克隆"]
        A2 --> A3["自主采集抓取数据"]
        A3 --> A4["触觉特征：指尖合力 + 卷积自编码器潜变量，经 MLP 嵌入"]
        A4 --> A5["融合手眼相机、语言、手部关节状态，训练 DexGrasp-VLA（π0 微调）"]
    end
    subgraph S2["(b) 共享自主数据采集"]
        B1["人通过 VR 遥操作机械臂末端（相对运动映射 + QP 逆运动学）"]
        B2["DexGrasp-VLA 作为 Copilot 自主控制灵巧手"]
        B1 --> B3["同步的臂-手示教数据集 Duni"]
        B2 --> B3
    end
    subgraph S3["(c) 端到端臂-手 VLA"]
        C1["π0 编码得到共享表征 z_share"] --> C2["两个 MLP 得到 臂特征 与 手特征"]
        C2 --> C3["拼接 z_share、臂特征、手特征，主动作头输出统一动作"]
        C2 --> C4["臂/手辅助预测头提供辅助损失"]
    end
    subgraph S4["(d) 纠正式人在回路遥操作"]
        D1["部署 πuni；成功轨迹记为正样本"] --> D2["失败时切换共享自主，人工介入恢复"]
        D2 --> D3["失败与恢复轨迹组成纠正数据，与成功数据一起增量 SFT"]
    end
    A5 --> B2
    B3 --> C1
    C3 --> D1
    D3 -->|"迭代更新策略"| D1
```

图依据：论文 Fig. 2（四阶段流程）、Fig. 6（Arm-Hand Feature Enhancement）、Fig. 7，及 §3 Methods and Training Recipe。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 002/065 |
| 分组 | 21 Unified Vision-Tactile-Language-Action Frameworks |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2511.00139> |

## 核心机制（归纳）

### 策展导读要点

Shared Autonomy framework where human guides arm pose via VR teleoperation while autonomous DexGrasp-VLA policy handles hand control using real-time tactile and visual feedback.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2511.00139) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **21 Unified Vision-Tactile-Language-Action Frameworks** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「End-to-End Dexterous Arm-Hand VLA Policies via Shared Autonomy」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **21 Unified Vision-Tactile-Language-Action Frameworks**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2511.00139 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)
- 深度对照：[NestDex](./paper-nestdex.md) — 同样「人控臂、机器控手」采数，但 NestDex 部署时卸掉内层手策略

## 参考来源

- [`sources/papers/sun_awesome_touch_2511_00139_end-to-end-dexterous-arm-hand-vla-polici.md`](../../sources/papers/sun_awesome_touch_2511_00139_end-to-end-dexterous-arm-hand-vla-polici.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2511.00139>
- [arXiv PDF](https://arxiv.org/pdf/2511.00139)：已通读方法部分（实验与附录以略读为准）：§3 Methods and Training Recipe（DexGrasp-VLA、共享自主数据采集、Arm-Hand Feature Enhancement、纠正式遥操作）、Fig. 2–7

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2511.00139)

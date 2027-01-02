---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2603.24581"
venue: "arXiv 2026"
summary: "Latent world action modeling for trajectory planning via spatial-aware and dynamic-aware latent representations."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - ../entities/paper-rise-adaptive-imagination-wam.md
sources:
  - ../../sources/papers/sun_awesome_wm_2603_24581_latent-wam-latent-world-action-modeling.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/yukki555-latent-wam.md
original:
  - ../../sources/papers/sun_awesome_wm_2603_24581_latent-wam-latent-world-action-modeling.md
authors:
  - "Linbo Wang"
  - "Yupeng Zheng"
  - "Qiang Chen"
  - "Shiwei Li"
  - "Yichen Zhang"
  - "Zebin Xing"
  - "Qichao Zhang"
  - "Xiang Li"
  - "Deheng Qian"
  - "Pengxuan Yang"
  - "Yihang Dong"
  - "Ce Hao"
  - "Xiaoqing Ye"
  - "Junyu Han"
  - "Yifeng Pan"
  - "Dongbin Zhao"
institutions: [zhongguancun-academy, casia, tsinghua]
---

# Latent-WAM

**Latent-WAM: Latent World Action Modeling for End-to-End Autonomous Driving** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 452/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2603.24581v2 作者元数据](https://arxiv.org/abs/2603.24581v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2603.24581v2) 中明确匹配的已注册机构：Zhongguancun Academy、CASIA、Tsinghua University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Latent world action modeling for trajectory planning via spatial-aware and dynamic-aware latent representations.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Latent world action modeling for trajectory planning via spatial-aware and dynamic-aware latent representations.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  IMG["多视角连续帧 I"] --> SCWE["SCWE：DINOv2 编码器\n+ N=16 个可学习 scene queries\n压缩为紧凑 scene tokens"]
  GEO["几何基础模型 WorldMirror\n（冻结，特征离线缓存）"] -.->|"余弦对齐损失 L_align，仅训练"| SCWE
  EGO["自车状态\n指令 / 速度 / 加速度"] --> EE["Ego 状态编码器 MLP"]
  SCWE --> SW["Scene-Ego 世界状态 S_world"]
  EE --> SW
  SW --> TD["轨迹解码器\n可学习轨迹查询 + 指令选择候选轨迹"]
  TD --> TRAJ["4 秒轨迹"]
  SW -.->|"仅训练"| DLWM["DLWM：因果 Transformer\n预测未来世界状态，推理时丢弃"]
  TGT["目标编码器\nSCWE 的 EMA 冻结副本"] -.-> DLWM
  DLWM --> LOSS["L_wm（MSE）+ 自车状态监督 L_ego"]
```

图依据：论文 §3.1–3.5 / Fig.2、Fig.3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 452/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2603.24581> |

## 核心机制（归纳）

### 策展导读要点

Latent world action modeling for trajectory planning via spatial-aware and dynamic-aware latent representations.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.24581) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Latent-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 实验调用者
  participant S as 评测启动脚本
  participant P as evaluate_latent_wam_epdms_parallel.py
  U->>S: 提供 checkpoint 与 NAVSIM 数据根目录
  S->>S: 解析缓存、设备和 worker 参数
  S->>P: exec 启动并行 EPDMS 评测并指定输出 CSV
```

图覆盖官方 NAVSIM 并行评测的 Shell 启动器，默认输出 navtest 分数 CSV。

> 核对依据（2026-12-07）：[`yukki555/Latent-WAM@504508a7`](https://github.com/yukki555/Latent-WAM/tree/504508a73e92f846a099fae11bcfd97d41278d55) 的 [`scripts/evaluation/run_latent_wam_epdms_parallel.sh`](https://github.com/yukki555/Latent-WAM/blob/504508a73e92f846a099fae11bcfd97d41278d55/scripts/evaluation/run_latent_wam_epdms_parallel.sh)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

NAVSIM v2 为 89.3 EPDMS，零样本 HUGSIM 为 45.9 RC 和 28.9 HD-Score。完整模型 104M，在 A100 单样本三次预热后十次前向平均 107 ms。

几何特征直接拼接为 88.0，蒸馏为 89.3。HUGSIM 的 HD-Score 含路线完成度，和 NAVSIM v2 EPDMS 的子项与聚合方式不同；均是基准结果。

## 工程实践

NAVSIM 评估需要兼容 checkpoint、传感器数据与指标缓存，保留 EPDMS 输出用于复核。

## 局限

压缩未来表征时应分别评估空间信息损失和动作性能，同时对照不同场景的推理时延。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)
- 深度对照：[RISE（酷哇 · 驾驶自适应想象）](./paper-rise-adaptive-imagination-wam.md) — NAVSIM v2 表中的后继工作，把本页这类固定想象改成逐步停
- 深度对照：[MM-Future](./paper-mm-future.md) — 同为驾驶 WAM；强调 **多假设 scene–action 对** 与配对未来打分（HUGSIM 表直接对比 Latent-WAM）

## 参考来源

- [可核查的官方代码归档](../../sources/repos/yukki555-latent-wam.md)

- [`sources/papers/sun_awesome_wm_2603_24581_latent-wam-latent-world-action-modeling.md`](../../sources/papers/sun_awesome_wm_2603_24581_latent-wam-latent-world-action-modeling.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2603.24581>
- [arXiv PDF](https://arxiv.org/pdf/2603.24581)：已通读方法部分（实验与附录以略读为准）：Abstract、§3 方法（3.1–3.5）、§4.1 实现细节

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2603.24581)

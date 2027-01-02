---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2507.00603"
venue: "arXiv 2025"
code: https://github.com/ucaszyp/World4Drive
summary: "End-to-end autonomous driving via intention-aware physical latent world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2507_00603_world4drive-end-to-end-autonomous-drivin.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2507_00603_world4drive-end-to-end-autonomous-drivin.md
authors:
  - "Yupeng Zheng"
  - "Pengxuan Yang"
  - "Zebin Xing"
  - "Qichao Zhang"
  - "Yuhang Zheng"
  - "Yinfeng Gao"
  - "Pengfei Li"
  - "Teng Zhang"
  - "Zhongpu Xia"
  - "Peng Jia"
  - "Dongbin Zhao"
---

# World4Drive

**World4Drive: End-to-End Autonomous Driving via Intention-aware Physical Latent World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 496/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2507.00603v1 作者元数据](https://arxiv.org/abs/2507.00603v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

End-to-end autonomous driving via intention-aware physical latent world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- End-to-end autonomous driving via intention-aware physical latent world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    V["轨迹词表 V<br/>k-means 取终点得意图点 P_I"] --> IE["Intention Encoder<br/>Q_ego + Q_I → Self-Attention<br/>得 Q_plan"]
    IMG["多视角图像 I_t"] --> BB["Image Backbone → 视觉特征 F_t"]
    DEP["度量深度模型 → 深度 D_t<br/>前向投影得 3D 位置图 P_t"] --> PE["正弦编码 + MLP → 位置嵌入 E_t"]
    BB --> ADD["F̂_t = F_t + E_t"]
    PE --> ADD
    BB --> SEM["语义头<br/>Grounded-SAM 伪语义标签 → L_sem"]
    ADD --> TA["Temporal Aggregation<br/>Cross-Attn(F̂_t, F̂_t-1) → 世界 latent L_t"]
    TA --> AE["Action Encoding<br/>Cross-Attn(Q_plan, L_t) + MLP → K 条多模态轨迹 T<br/>MLP 动作编码 → 动作 token A"]
    IE --> AE
    AE --> WMP["Intention-aware World Model<br/>Cross-Attn(Q_future, Concat(A, L)) → 预测未来 latent L_t+n"]
    TA --> WMP
    WMP --> SEL["World Model Selector<br/>预测 latent 与真实未来 latent 比距离，取最近的模态 j<br/>L_recon；ScoreNet 打分 + focal loss"]
    SEL --> OUT["推理：取最高得分模态对应的轨迹"]
    SEL --> TL["训练：L1 轨迹损失 L_traj<br/>总损失 = αL_sem + βL_recon + γL_score + ηL_traj"]
```

图依据：论文 §3.1–3.4 / Fig.2（整体流程）、Fig.3（Context Encoder）、Fig.4（World Model Selector）、Eq.1–8。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 496/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2507.00603> |
| 代码/项目 | <https://github.com/ucaszyp/World4Drive> |

## 核心机制（归纳）

### 策展导读要点

End-to-end autonomous driving via intention-aware physical latent world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2507.00603) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「World4Drive」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **意图引导潜世界模型免昂贵感知标注**：官方仓（`ucaszyp/World4Drive @ cffb51a`）基于 `custom_mmdet3d` 与 `projects/configs/w4d/default.py`，通过 `train.sh` / `train.py` 训练以自车多模态驾驶意图先验条件化的物理潜世界模型，并由 `test.py` 评估 L2 轨迹误差与碰撞率。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as train.py / test.py (train.sh)
    participant Cfg as projects/configs/w4d/default.py
    participant Data as custom_mmdet3d.datasets (build_dataset)
    participant Model as projects/mmdet3d_plugin (build_model + VAD/W4D)

    Note over CLI,Model: 依据 ucaszyp/World4Drive @ cffb51a
    CLI->>Cfg: 读取 w4d/default.py 配置与分布式 DDP 参数
    CLI->>Data: build_dataset 加载无高阶感知框/地图标注的多视角驾驶视频序列
    Data-->>Model: 输入图像特征并生成意图锚定候选动作集合
    Model->>Model: 在物理潜世界模型中想象未来潜表征演化并打分规划最优轨迹
    CLI->>Model: test.py 评测开环规划 L2 与碰撞率指标
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2507_00603_world4drive-end-to-end-autonomous-drivin.md`](../../sources/papers/sun_awesome_wm_2507_00603_world4drive-end-to-end-autonomous-drivin.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2507.00603>
- [arXiv PDF](https://arxiv.org/pdf/2507.00603)：已通读方法部分（实验与附录以略读为准）：§3 Method（§3.1–3.4）、§4.1–4.2 设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2507.00603)

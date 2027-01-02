---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2412.03572"
venue: "arXiv 2024"
summary: "Navigation world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2412_03572_nwm-navigation-world-models.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/facebookresearch-nwm.md
  - ../../sources/papers/sa-2412-03572-nwm-navigation-world-models_arxiv_2412_03572.md
  - ../../sources/sites/sa-2412-03572-nwm-navigation-world-models-project.md
original:
  - ../../sources/papers/sa-2412-03572-nwm-navigation-world-models_arxiv_2412_03572.md
authors:
  - "Amir Bar"
  - "Gaoyue Zhou"
  - "Danny Tran"
  - "Trevor Darrell"
  - "Yann LeCun"
institutions: [meta, nyu]
---

# NWM

**NWM: Navigation World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 351/571** 篇，分组 **813 Navigation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2412.03572v2 作者元数据](https://arxiv.org/abs/2412.03572v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2412.03572v2) 中明确匹配的已注册机构：Meta、New York University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Navigation world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Navigation world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    D["egocentric 视频 + 导航动作 a=(u, φ)<br/>(可含无标注视频)"] --> T["训练：采样目标帧 s_τ+1 与时间偏移 k<br/>前向加噪，同一状态采样多个目标"]
    T --> C["CDiT 块 ×N<br/>目标帧 self-attn + 对过去帧 cross-attn"]
    A["条件 ξ = ψa + ψk + ψt<br/>经 AdaLN 调制"] --> C
    C --> L["去噪训练目标 L_simple + L_vlb"]
    C --> R["自回归 rollout：预测下一状态 s"]
    R --> P["规划：能量 E = -相似度 + 动作/状态约束"]
    P --> M["MPC，用 Cross-Entropy Method 优化动作序列"]
    G["目标图像 s*"] --> P
    N["已有策略 NoMaD 采样轨迹"] --> K["用 NWM 能量排序，选能量最低者"]
    R --> K
```

图依据：论文 §3.1 Formulation / §3.2 CDiT 与 Fig.2 / §3.3 Navigation Planning（含 Ranking Navigation Trajectories）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 351/571 |
| 分组 | 813 Navigation |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2412.03572> |
| 项目页 | <https://www.amirbar.net/nwm/> |

## 核心机制（归纳）

### 策展导读要点

Navigation world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2412.03572) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **813 Navigation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「NWM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **813 Navigation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

RECON 的两秒轨迹评测中，独立规划 ATE/RPE 为 1.13/0.35，重排 32 条 NoMaD 候选为 1.78/0.48。加入 Ego4D 后 Go Stanford 的四秒预测 LPIPS 从 0.658 降到 0.652，同期 RECON 从 0.295 升到 0.368。表 8 的 4-bit 加速属于估算。

[2412.03572v2 PDF](https://arxiv.org/pdf/2412.03572v2) 的§§3–6，表 1–3 与长程失效图。NWM 的 CDiT 以历史帧、相对位移和动作作为生成条件，规划时用候选生成结果与视觉目标对照。长 rollout 可逐渐回落到训练分布，动态行人也较难。详见[原文归档](../../sources/papers/sa-2412-03572-nwm-navigation-world-models_arxiv_2412_03572.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as isolated_nwm_infer.py
  participant D as EvalDataset
  participant M as CDiT
  participant V as VAE 与输出
  U->>D: 读取配置和时间段
  D->>U: 返回历史帧与相对动作
  U->>M: 采样下一帧潜变量
  M->>V: 交给图像解码
  V->>U: 返回图像供保存或下一步预测
```

图覆盖作者开放的离线视频 rollout，候选路径搜索和碰撞约束位于规划评估。

> 核对依据（2026-12-08）：[`facebookresearch/nwm@3f6cd8e7`](https://github.com/facebookresearch/nwm/tree/3f6cd8e70d6f2d1e2b9684acff510710135f0f41) 的 [`isolated_nwm_infer.py`](https://github.com/facebookresearch/nwm/blob/3f6cd8e70d6f2d1e2b9684acff510710135f0f41/isolated_nwm_infer.py)、[`models.py`](https://github.com/facebookresearch/nwm/blob/3f6cd8e70d6f2d1e2b9684acff510710135f0f41/models.py)。

## 工程实践

同时报告视频预测、轨迹 ATE/RPE 和带约束导航，记录采样预算与滚动预测长度。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/sa-2412-03572-nwm-navigation-world-models-project.md)
- [原文归档](../../sources/papers/sa-2412-03572-nwm-navigation-world-models_arxiv_2412_03572.md)
- [官方实现及版本](../../sources/repos/facebookresearch-nwm.md)
- [`sources/papers/sun_awesome_wm_2412_03572_nwm-navigation-world-models.md`](../../sources/papers/sun_awesome_wm_2412_03572_nwm-navigation-world-models.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2412.03572>
- [arXiv PDF](https://arxiv.org/pdf/2412.03572)：已通读方法部分（实验与附录以略读为准）：§3 Navigation World Models（3.1 至 3.3）、§4 实验设置与基线

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2412.03572)

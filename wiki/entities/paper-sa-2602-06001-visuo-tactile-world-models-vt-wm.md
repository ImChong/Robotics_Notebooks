---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2027-01-02
arxiv: "2602.06001"
venue: "arXiv 2026"
summary: "First multi-task visuo-tactile world model capturing physics of contact through touch reasoning; 33% better object permanence, 29% better compliance with laws of motion; zero-shot real-robot experiments achieve up to 35%"
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/papers/sun_awesome_touch_2602_06001_visuo-tactile-world-models-vt-wm.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
original:
  - ../../sources/papers/sun_awesome_touch_2602_06001_visuo-tactile-world-models-vt-wm.md
authors:
  - "Carolina Higuera"
  - "Sergio Arnaud"
  - "Byron Boots"
  - "Mustafa Mukadam"
  - "Francois Robert Hogan"
  - "Franziska Meier"
institutions: [uw, meta]
---

# Visuo-Tactile World Models (VT-WM)

**Visuo-Tactile World Models (VT-WM)** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 065/065** 篇，分组 **Visuo-Tactile World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2602.06001v1 作者元数据](https://arxiv.org/abs/2602.06001v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2602.06001v1) 中明确匹配的已注册机构：University of Washington、Meta。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

First multi-task visuo-tactile world model capturing physics of contact through touch reasoning; 33% better object permanence, 29% better compliance with laws of motion; zero-shot real-robot experiments achieve up to 35% higher success.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- First multi-task visuo-tactile world model capturing physics of contact through touch reasoning; 33% better object permanence, 29% better compliance with laws of motion; zero-shot real-robot experiments achieve up to 35% higher success.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  V["外部视角视频（9 帧 @ 6 fps）"] --> VE["Cosmos tokenizer → 视觉 latent s_k"]
  T["Digit 360 触觉（4 个传感器，约 0.16 s 窗口）"] --> TE["Sparsh 编码 → 触觉 latent t_k"]
  VE --> PJ["投影 + 正弦位置嵌入；视觉/触觉 token 沿空间维拼接"]
  TE --> PJ
  AC["动作：本体状态变化（平移、四元数）+ 手开合，30 Hz 按 5 个分块"] --> AT["动作 token"]
  PJ --> TR["12 层 Transformer 预测器：空间/时间分解自注意力 ⇄ 对动作 token 的交叉注意力（RoPE）"]
  AT --> TR
  TR --> OUT["模态专属输出头 → 下一步 s_k+1、t_k+1"]
  OUT --> LOSS["训练：teacher forcing 损失 + 自回归采样损失（L1，等权）"]
  OUT --> CEM["规划：CEM 采样动作序列 → 预测 latent → 与目标图像 latent 的 ℓ2 代价 → 迭代选优 → 真机开环执行"]
```

图依据：论文 §3.2.1–§3.2.3 / Fig. 3（模型结构）；规划流程为 §3.2.3 文字描述。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 065/065 |
| 分组 | Visuo-Tactile World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2602.06001> |

## 核心机制（归纳）

### 策展导读要点

First multi-task visuo-tactile world model capturing physics of contact through touch reasoning; 33% better object permanence, 29% better compliance with laws of motion; zero-shot real-robot experiments achieve up to 35% higher success.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2602.06001) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **Visuo-Tactile World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Visuo-Tactile World Models (VT-WM)」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Visuo-Tactile World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**待核对**。已定位模型论文，本次未能验证作者提供的视触 rollout 或策略训练代码。

> 核对依据（2026-12-07）：<https://arxiv.org/abs/2602.06001>。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

附录 C 的按钮和记号笔是留出轨迹，形变可显示接触事件，精确接触位置仍有偏差。推果、擦布与堆叠的真机案例显示视触模型可减轻纯视觉 rollout 的接触遗漏。

CEM 通常预测两秒，计算开销使控制采用分块开环。物体和场景固定，试验仅扰动初始机器人状态，尚无新材质物体和不同传感器泛化证据。

## 工程实践

对齐接触前后图像与触觉时间戳，分别评估各模态预测误差和下游任务表现。

## 局限

接触状态覆盖与标定影响跨设备迁移，清晰的预测图像不足以表征触觉准确率。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_touch_2602_06001_visuo-tactile-world-models-vt-wm.md`](../../sources/papers/sun_awesome_touch_2602_06001_visuo-tactile-world-models-vt-wm.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2602.06001>
- [arXiv PDF](https://arxiv.org/pdf/2602.06001)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1–3.2，含 Fig. 3）、§4 开头的评测问题设定

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2602.06001)

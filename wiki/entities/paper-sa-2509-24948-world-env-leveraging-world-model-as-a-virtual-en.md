---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2509.24948"
venue: "arXiv 2025"
summary: "Leveraging world models as virtual environments for VLA post-training."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2509_24948_world-env-leveraging-world-model-as-a-vi.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2509_24948_world-env-leveraging-world-model-as-a-vi.md
authors:
  - "Junjin Xiao"
  - "Yandan Yang"
  - "Xinyuan Chang"
  - "Ronghan Chen"
  - "Feng Xiong"
  - "Mu Xu"
  - "Wei-Shi Zheng"
  - "Qing Zhang"
---

# World-Env

**World-Env: Leveraging World Model as a Virtual Environment for VLA Post-Training** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 232/571** 篇，分组 **63 World Models for VLA Training & Evaluation Combining Paradigms**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2509.24948v6 作者元数据](https://arxiv.org/abs/2509.24948v6)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Leveraging world models as virtual environments for VLA post-training.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Leveraging world models as virtual environments for VLA post-training.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    INIT["初始观测 o1、状态 s1、语言指令 g"] --> POL["VLA 策略 πθ<br/>预测基础动作 μt"]
    POL --> SCALE["尺度头输出 log-scale βt"]
    SCALE --> SAMP["Laplace(μt, βt) 采样动作 at"]
    SAMP --> FK["正运动学 → 下一本体状态 s(t+1)"]
    FK --> MAP["投影到图像平面得到 action map"]
    MAP --> SIM["物理一致世界模拟器（U-Net 去噪扩散）<br/>输入 action map + 记忆库历史观测<br/>VGGT 与 CLIP 特征经 cross-attention 注入"]
    SIM --> OBS["想象的下一观测 o(t+1)"]
    OBS --> REF["VLM 引导 Instant Reflector<br/>逐步奖励 R(o1:t, g) ∈ [0,1]"]
    REF -->|"R > η=0.5 或达到最大步数 T"| TERM["终止 rollout"]
    REF -->|"未终止"| POL
    OBS -.->|"o(t+1)、s(t+1) 回灌策略"| POL
    TERM --> ROLL["每个初始状态采 N 条 rollout<br/>轨迹奖励 Rn = R(o1:t_end, g)"]
    ROLL --> ADV["RLOO 留一基线<br/>An = Rn − bn"]
    ADV --> PPO["LOOP（RLOO + PPO）更新 πθ"]
    PPO --> POL
```

图依据：论文 §4 总述、§4.1 世界模拟器（Fig.4）、§4.2 Instant Reflector、§4.3 RLOO/LOOP 后训练（式 4–5）、Fig.3 总览。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 232/571 |
| 分组 | 63 World Models for VLA Training & Evaluation Combining Paradigms |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2509.24948> |

## 核心机制（归纳）

### 策展导读要点

Leveraging world models as virtual environments for VLA post-training.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2509.24948) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **63 World Models for VLA Training & Evaluation Combining Paradigms** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「World-Env」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **63 World Models for VLA Training & Evaluation Combining Paradigms**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **高危工业场景 VLA 虚拟交互后训练**：依据 `arXiv:2509.24948`，World-Env 用可动作控制的视频世界模型替代真实不可逆高危环境执行 VLA 的闭环后训练与偏好反馈，应用时需独立校准奖励判别器防止虚假视觉奖励利用（清单未挂载源码仓）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2509.24948` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2509_24948_world-env-leveraging-world-model-as-a-vi.md`](../../sources/papers/sun_awesome_wm_2509_24948_world-env-leveraging-world-model-as-a-vi.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2509.24948>
- [arXiv PDF](https://arxiv.org/pdf/2509.24948)：已通读方法部分（实验与附录以略读为准）：§4.1–§4.3 方法

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2509.24948)

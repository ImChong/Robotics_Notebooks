---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.08555"
venue: "2026"
code: "https://github.com/HaotianHehaha/FAWAM"
summary: "In this paper, we propose FAWAM, a force-aware world action model that incorporates force information at three levels: perception, prediction, and closed-loop execution."
original: ../../sources/papers/rcl_awesome_wam_2606_08555_fawam-force-aware-world-action-models-fo.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_08555_fawam-force-aware-world-action-models-fo.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Haotian He"
  - "Zeyu Yan"
  - "Qipeng Liu"
  - "Ning Guo"
  - "Wenzhao Lian"
institutions: [pku, sjtu]
---

# FAWAM

**FAWAM: Force-Aware World Action Models for Closed-Loop Contact-Rich Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 347/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.08555v3 作者元数据](https://arxiv.org/abs/2606.08555v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2606.08555v3 同版本原文署名区](https://arxiv.org/html/2606.08555v3)，核对论文标题；明确匹配的已注册机构：Peking University、Shanghai Jiao Tong University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

In this paper, we propose FAWAM, a force-aware world action model that incorporates force information at three levels: perception, prediction, and closed-loop execution.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- In this paper, we propose FAWAM, a force-aware world action model that incorporates force information at three levels: perception, prediction, and closed-loop execution.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph A["Force-Envisioned Action Model（1 Hz）"]
        F1["近期 6 轴力/力矩历史 w"] --> F2["力编码器 Enc_f（MLP）→ 接触特征 c_t"]
        V1["多视角视觉历史 + 语言指令"] --> V2["视频世界模型（基于 GE-Base 微调）<br/>→ 视觉特征"]
        F2 --> M["force-conditioned AdaLN-Zero 调制<br/>为各 action DiT 块的参数加偏移"]
        V2 --> D["action DiT 解码器（基于 GE-Act）"]
        Q["本体感觉 q_t"] --> D
        M --> D
        D --> O["联合输出：动作块 A + 未来 wrench 轨迹 W"]
    end
    subgraph B["Force-Guided Residual Corrector（10 Hz）"]
        O -->|"基础动作块 a_base 与预测 wrench w_pred"| R["三层 MLP Res_φ"]
        MEAS["实时 wrench 反馈 w_meas"] --> E["wrench 预测偏差 e_w = w_pred - w_meas"]
        O -->|"w_pred"| E
        E --> R
        F2 -.->|"同一冻结力编码器的 c_t"| R
        R --> RES["残差动作 Δa + 残差门 g_res"]
        RES --> G{"g_res > τ = 0.8 ?"}
        G -- "是" --> COR["a_cor = a_base + Δa"]
        G -- "否" --> BASE["保持 a_base"]
    end
    COR --> EXE["执行"]
    BASE --> EXE
    TRN["训练：Stage1 微调视频世界模型 → Stage2 冻结视频模型、训练动作+力联合流匹配；<br/>残差模块用 FACTR 遥操作人工干预数据训练"] -.-> A
```

图依据：论文 §3 Method / Fig.2

## 核心机制（归纳）

### 策展导读要点

In this paper, we propose FAWAM, a force-aware world action model that incorporates force information at three levels: perception, prediction, and closed-loop execution.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `HaotianHehaha/FAWAM` 提供模型推理/评测/部署入口 `web_infer_utils/openpi_client/runtime/agents/policy_agent.py`、`web_infer_utils/openpi_client/runtime/agent.py` 与 `web_infer_utils/openpi_client/runtime/environment.py`（代码检出 `PolicyAgent, Agent, Environment`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as web_infer_utils/openpi_client/runtime/agents/pol
    participant SRV as web_infer_utils/openpi_client/runtime/agent.py
    participant MOD as web_infer_utils/openpi_client/runtime/environmen
    participant ROB as typing_extensions
    CLI->>SRV: Start policy runner via main
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model PolicyAgent
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 347/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2606.08555> |
| 代码/项目 | <https://github.com/HaotianHehaha/FAWAM> |
| 子类 / 象限 | 多模态触觉音频 · 联合视频动作建模 · Q3 · Dual-system × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.08555) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「FAWAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2606_08555_fawam-force-aware-world-action-models-fo.md`](../../sources/papers/rcl_awesome_wam_2606_08555_fawam-force-aware-world-action-models-fo.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.08555>
- [arXiv PDF](https://arxiv.org/pdf/2606.08555)：已通读方法部分（实验与附录以略读为准）：摘要、§3 Method（3.1-3.3，Fig.2）；§4 实验略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.08555)

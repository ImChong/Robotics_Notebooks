---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.09811"
code: "https://github.com/serene-sivy/AHA-WAM"
summary: "Therefore, we propose AHA-WAM, an Asynchronous Horizon-Adaptive World-Action Model built on a dual Diffusion Transformer (DiT) architecture that reorganizes world-action modeling around this temporal asymmetry. To suppor"
original: ../../sources/papers/rcl_awesome_wam_2606_09811_aha-wam-asynchronous-horizon-adaptive-wo.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_09811_aha-wam-asynchronous-horizon-adaptive-wo.md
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
  - "Jisong Cai"
  - "Long Ling"
  - "Shiwei Chu"
  - "Zhongshan Liu"
  - "Jiayue Kang"
  - "Zhixuan Liang"
  - "Wenjie Xu"
  - "Yinan Mao"
  - "Weinan Zhang"
  - "Xiaokang Yang"
  - "Ru Ying"
  - "Ran Zheng"
  - "Yao Mu"
---

# AHA-WAM

**AHA-WAM:Asynchronous Horizon-Adaptive World-Action Modeling with Observation-Guided Context Routing** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 276/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.09811v2 作者元数据](https://arxiv.org/abs/2606.09811v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Therefore, we propose AHA-WAM, an Asynchronous Horizon-Adaptive World-Action Model built on a dual Diffusion Transformer (DiT) architecture that reorganizes world-action modeling around this temporal asymmetry. To support asynchronous execution, we introduce horizon-adaptive offset training and Observation-Guided Vi...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Therefore, we propose AHA-WAM, an Asynchronous Horizon-Adaptive World-Action Model built on a dual Diffusion Transformer (DiT) architecture that reorganizes world-action modeling around this temporal asymmetry. To support asynchronous execution, we introduce horizon-adaptive offset training and Observation-Guided Vi...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["视觉观测 + 语言指令 + 本体感觉"] --> VAE["预训练 VAE 编码视觉 latent"]
    subgraph PL["低频：视频 DiT（world planner）"]
        VAE --> V1["视频 DiT 前向（planner refresh）"]
        MEM[("滚动 K/V 记忆<br/>FIFO，逐层保存历史 planner 状态")] --> V1
        V1 --> MEM
        V1 --> CTX["逐层 planner 视频上下文 C_p = (K, V)"]
    end
    subgraph EX["高频：动作 DiT（executor，闭环）"]
        OBS["最新视觉 token"] --> OV["OVCR：注意力池化得到路由查询<br/>读取 planner 上下文并预测残差 K/V 更新<br/>门控残差得到 chunk 专用上下文"]
        CTX --> OV
        ST["本体感觉 → 状态 token"] --> AD
        OV --> AD["动作 DiT：逐层联合注意力<br/>对噪声动作去噪"]
        AD --> ACT["动作块 A_t"]
    end
    TR["训练：联合 flow matching（动作 + 未来视频 latent）<br/>horizon-adaptive 偏移训练：动作块网格随机平移 δ"] -.-> PL
    TR -.-> EX
    CTX -.->|"一次 planner 上下文被多个动作块复用"| OBS
```

图依据：论文 §3 / Fig.2、Fig.3

## 核心机制（归纳）

### 策展导读要点

Therefore, we propose AHA-WAM, an Asynchronous Horizon-Adaptive World-Action Model built on a dual Diffusion Transformer (DiT) architecture that reorganizes world-action modeling around this temporal asymmetry. To support asynchronous execution, we introduce horizon-adaptive offset training and Observation-Guided Vi...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `serene-sivy/AHA-WAM` 提供模型推理/评测/部署入口 `deploy/client/wam_remote_client_node.py`、`deploy/client/wam_policy_dummy_client.py` 与 `deploy/client/wam_policy_async_dummy_client.py`（代码检出 `StopController, PolicyClient, ActionRequest`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as deploy/client/wam_remote_client_node.py
    participant SRV as deploy/client/wam_policy_dummy_client.py
    participant MOD as deploy/client/wam_policy_async_dummy_client.py
    participant ROB as numpy
    CLI->>SRV: Start policy runner via recv_message
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model StopController
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 276/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2606.09811> |
| 代码/项目 | <https://github.com/serene-sivy/AHA-WAM> |
| 子类 / 象限 | 记忆与长时序 · 高效推理与实时控制 · 联合视频动作建模 · Q3 · Dual-system × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.09811) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「AHA-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2606_09811_aha-wam-asynchronous-horizon-adaptive-wo.md`](../../sources/papers/rcl_awesome_wam_2606_09811_aha-wam-asynchronous-horizon-adaptive-wo.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.09811>
- [arXiv PDF](https://arxiv.org/pdf/2606.09811)：已通读方法部分（实验与附录以略读为准）：摘要、§3 Asynchronous Horizon-Adaptive World-Action Modeling（3.1-3.5）；§4 实验略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.09811)

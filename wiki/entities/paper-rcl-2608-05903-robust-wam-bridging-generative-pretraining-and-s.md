---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.05903"
code: "https://github.com/Haodong-Yan/Robust-WAM-release"
summary: "To overcome this dilemma, we propose Robust-WAM, a general post-training method for video-generation-based WAMs that preserves the VAE-based generative path and adds a lightweight semantic foresight alignment objective o"
original: ../../sources/papers/rcl_awesome_wam_2608_05903_robust-wam-bridging-generative-pretraini.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_05903_robust-wam-bridging-generative-pretraini.md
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
  - "Haodong Yan"
  - "Junfeng Li"
  - "Junjie He"
  - "Zhide Zhong"
  - "MingMing Yu"
  - "Wenxuan Song"
  - "Jiaguan Zhu"
  - "Yangyang Zheng"
  - "Yuqiao Du"
  - "Jiadi You"
  - "Yingjie Cai"
  - "Xu Yan"
  - "Guanyi Zhao"
  - "Bingbing Liu"
  - "Haoang Li"
---

# Robust-WAM

**Robust-WAM: Bridging Generative Pretraining and Semantic Foresight in World-Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 469/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.05903v2 作者元数据](https://arxiv.org/abs/2608.05903v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

To overcome this dilemma, we propose Robust-WAM, a general post-training method for video-generation-based WAMs that preserves the VAE-based generative path and adds a lightweight semantic foresight alignment objective on the action stream.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- To overcome this dilemma, we propose Robust-WAM, a general post-training method for video-generation-based WAMs that preserves the VAE-based generative path and adds a lightweight semantic foresight alignment objective on the action stream.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["当前观测 o_t + 语言指令 ℓ"] --> VGM["预训练视频生成模型 VGM（VAE 潜空间）<br/>去噪未来 T_f 帧的 VAE 潜变量 → 视频隐状态 H_v"]
    VGM -->|"action blocks 通过注意力读取 H_v"| ACT
    Q["K 个可学习 query token（每个未来帧 × 相机视角一个）"] --> POS["借用对应动作步的位置编码 Φ(q, τ_j)"]
    AT["带噪动作 token h_a（L 个，每个控制步一个）"] --> ACT
    POS --> ACT["动作流（原 action blocks 不改）：query 与动作 token 同序列拼接，互相注意力"]
    ACT --> AH["动作 token 输出 → 原动作头 → 动作 chunk"]
    ACT --> QO["query 输出 → 线性头 g"]
    GT["训练时：未来真值帧 → 冻结 DINOv3 取 CLS 嵌入 z*"] --> AL["逐 query 余弦对齐损失 L_align"]
    QO --> AL
    AL --> LOSS["总损失：L = L_WAM(L_video + λ_a·L_act) + λ_align·L_align"]
    AH --> LOSS
    LOSS --> INF["推理：丢弃 DINOv3 教师与头 g，仅保留 K 个 query token 留在动作流中"]
```

图依据：论文 §3.1–§3.3（语义前瞻对齐）。

## 核心机制（归纳）

### 策展导读要点

To overcome this dilemma, we propose Robust-WAM, a general post-training method for video-generation-based WAMs that preserves the VAE-based generative path and adds a lightweight semantic foresight alignment objective on the action stream.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `Haodong-Yan/Robust-WAM-release` 提供模型推理/评测/部署入口 `geact-RW/web_infer_utils/openpi_client/runtime/agents/policy_agent.py`、`geact-RW/web_infer_utils/openpi_client/runtime/agent.py` 与 `geact-RW/web_infer_utils/openpi_client/runtime/environment.py`（代码检出 `PolicyAgent, Agent, Environment`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as geact-RW/web_infer_utils/openpi_client/runtime/a
    participant SRV as geact-RW/web_infer_utils/openpi_client/runtime/a
    participant MOD as geact-RW/web_infer_utils/openpi_client/runtime/e
    participant ROB as typing_extensions
    CLI->>SRV: Start policy runner via main
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model PolicyAgent
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 469/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.05903> |
| 代码/项目 | <https://github.com/Haodong-Yan/Robust-WAM-release> |
| 子类 / 象限 | 潜空间预测与JEPA · 泛化与动作对齐 · 四象限外 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.05903) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Robust-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2608_05903_robust-wam-bridging-generative-pretraini.md`](../../sources/papers/rcl_awesome_wam_2608_05903_robust-wam-bridging-generative-pretraini.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.05903>
- [arXiv PDF](https://arxiv.org/pdf/2608.05903)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 方法（3.1–3.3）、§4.1 实验设定

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.05903)

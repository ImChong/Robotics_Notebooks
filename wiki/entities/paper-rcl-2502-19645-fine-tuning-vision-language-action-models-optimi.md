---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2502.19645"
venue: "2025"
code: https://github.com/moojink/openvla-oft
summary: "RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2502_19645_fine-tuning-vision-language-action-model.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/repos/moojink-openvla-oft.md
original:
  - ../../sources/papers/rcl_awesome_wam_2502_19645_fine-tuning-vision-language-action-model.md
authors:
  - "Moo Jin Kim"
  - "Chelsea Finn"
  - "Percy Liang"
---

# Fine-Tuning Vision-Language-Action Models

**Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 233/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2502.19645v2 作者元数据](https://arxiv.org/abs/2502.19645v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
    IMG["多视角图像"] --> VE["OpenVLA 双视觉编码器：每视角 256 个 patch embedding"]
    VE --> PJ["共享投影器，映射到语言嵌入空间"]
    ST["机器人状态（关节角、夹爪）"] --> SP["独立投影网络：1 个输入嵌入"]
    LG["语言指令 tokens"] --> CAT
    LG -. OFT+ 专用 .-> FL["FiLM：语言嵌入均值生成 γ、β，调制视觉特征"]
    FL -.-> VE
    PJ --> CAT["沿序列维度拼接所有输入嵌入"]
    SP --> CAT
    EMP["空的动作嵌入 K×D 个"] --> DEC
    CAT --> DEC["LLM 解码器（LoRA 微调）：双向注意力，单次前向并行解码"]
    DEC --> HEAD["MLP 动作头：连续动作"]
    HEAD --> OUT["K 步动作块，L1 回归训练"]
```

图依据：论文 §IV-A（设计选择）、§IV-B（并行解码、动作分块、连续动作与 L1 回归、额外输入）、§IV-C（FiLM，Fig. 1/2/8）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 233/564 |
| 分组 | VLA |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2502.19645> |
| 代码/项目 | <https://github.com/moojink/openvla-oft> |
| 子类 / 象限 | VLA后训练与数据增强 · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（VLA）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2502.19645) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Fine-Tuning Vision-Language-Action Models」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **VLA**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 评测调用者
  participant E as run_libero_eval.py
  participant M as OpenVLA-OFT
  participant L as LIBERO 环境
  U->>E: 给定 checkpoint 与任务套件
  E->>M: 初始化模型与动作头
  E->>L: 载入任务初始状态
  L->>E: 返回当前观测
  E->>M: 请求动作块
  E->>L: 执行动作并累计结果
```

图覆盖 OpenVLA-OFT 的 LIBERO 策略回放。需匹配 suite 的初始状态、动作归一化与子任务设置。

> 核对依据（2026-12-07）：[`moojink/openvla-oft@e4287e94`](https://github.com/moojink/openvla-oft/tree/e4287e94541f459edc4feabc4e181f537cd569a8) 的 [`experiments/robot/libero/run_libero_eval.py`](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/experiments/robot/libero/run_libero_eval.py)。

## 常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

LIBERO 单套独立策略平均 97.1%，四套合训 96.8%，合训加 FiLM 为 97.0%。ALOHA 舀取任务的阶段得分从无 FiLM 的 35.00 升到 100.00。BridgeData V2 子集的平均分为 69.2 对 65.8。

真机阶段均分与 LIBERO 二值成功率采用不同口径。BridgeData V2 在 OpenVLA 预训练中出现过，且真机复测选的是原评测任务子集。

## 工程实践

固定 LIBERO suite、checkpoint、初始状态、动作块大小和归一化键，逐项比较微调设置。

## 局限

配方依赖原 VLA、任务和动作接口。不同机器人应重新核对控制频率和本体感知。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/moojink-openvla-oft.md)

- [`sources/papers/rcl_awesome_wam_2502_19645_fine-tuning-vision-language-action-model.md`](../../sources/papers/rcl_awesome_wam_2502_19645_fine-tuning-vision-language-action-model.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2502.19645>
- [arXiv PDF](https://arxiv.org/pdf/2502.19645)：已通读方法部分（实验与附录以略读为准）：§IV（A–C，含 Fig. 1/2/8）；§V–§VI 实验以略读为准

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2502.19645)

---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2412.19505"
venue: "arXiv 2024"
code: https://github.com/YvanYin/DrivingWorld
summary: "Constructs world models for autonomous driving via Video GPT."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2412_19505_drivingworld-constructing-world-model-fo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2412_19505_drivingworld-constructing-world-model-fo.md
authors:
  - "Xiaotao Hu"
  - "Mingkai Jia"
  - "Xiaoyang Guo"
  - "Qian Zhang"
  - "Xiao-xiao Long"
  - "Wei Yin"
---

# DrivingWorld

**DrivingWorld: Constructing World Model for Autonomous Driving via Video GPT** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 425/571** 篇，分组 **82 Autonomous Driving**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2412.19505v3 作者元数据](https://arxiv.org/abs/2412.19505v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Constructs world models for autonomous driving via Video GPT.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Constructs world models for autonomous driving via Video GPT.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["历史 T 个状态：车辆位姿 θ,x,y + 帧 I"] --> PT["位姿 tokenizer：相对位姿离散化为 φ 与 v"]
    IN --> VT["视频 tokenizer：VQGAN 量化 + 前后因果时间注意力层，得到 q"]
    PT --> WM
    VT --> WM
    subgraph WM["世界模型（Transformer）"]
        NF["Next-frame AR module：causal temporal layer + multi-modal fusion layer"] --> IF["Internal-frame AR module：帧内逐 token 自回归，含 balanced attention"]
    end
    RMS["Random masking strategy：训练时随机替换部分真值 token，缓解漂移"] -.-> NF
    IF --> NX["预测下一状态 token：φ、v、q"]
    NX --> PD["位姿解码器：由 Eq.1 反算 Δθ、Δx、Δy"]
    NX --> VD["视频解码器：码本特征 + 因果注意力 + 卷积，得到下一帧"]
```

图依据：论文 §3 Method（3.1 Tokenizer、3.3 World Model、3.4 Decoder）/ Fig.2、Fig.4、Fig.5。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 425/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2412.19505> |
| 代码/项目 | <https://github.com/YvanYin/DrivingWorld> |

## 核心机制（归纳）

### 策展导读要点

Constructs world models for autonomous driving via Video GPT.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2412.19505) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **82 Autonomous Driving** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DrivingWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **82 Autonomous Driving**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **空间—时间融合注意力与位姿/图像离散编码**：官方仓（`YvanYin/DrivingWorld @ faceb98`）通过 `datasets/create_dataset.py` 与 `datasets/dataset_nuplan.py` 准备 nuPlan 视频与位姿序列，使用 `modules/tokenizers/vq_model.py` 与 `pose_tokenizer.py`（`poses_to_indices`、`yaws_to_indices`）编码状态词元，最终通过 `models/model.py` 中的 `TrainTransformers` 推理长时程驾驶视频（如 `tools/test_long_term_demo.py`）。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as tools/test_long_term_demo.py / test_change_road_demo.py
    participant Data as datasets/create_dataset.py (dataset_nuplan)
    participant Tok as modules/tokenizers (vq_model + pose_tokenizer)
    participant AR as models/model.py (TrainTransformers / ar.py)

    Note over CLI,AR: 依据 YvanYin/DrivingWorld @ faceb98
    CLI->>Data: 解析 Config 并构建 nuPlan 条件帧与历史位姿流
    Data->>Tok: 将历史图像编码为 VQ tokens，(pose, yaw) 离散化为动作 tokens
    Tok-->>AR: 拼接多帧 [pose_tokens, yaw_token, img_tokens] 交错序列
    AR->>AR: 内部时空注意力自回归预测下一帧图像与位姿 tokens 并 pk_sampling
    AR-->>Tok: VQ 解码还原未来场景帧序列并写出演示 MP4
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2412_19505_drivingworld-constructing-world-model-fo.md`](../../sources/papers/sun_awesome_wm_2412_19505_drivingworld-constructing-world-model-fo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2412.19505>
- [arXiv PDF](https://arxiv.org/pdf/2412.19505)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3（3.1–3.4）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2412.19505)

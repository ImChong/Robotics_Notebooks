---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2601.05230"
venue: "arXiv 2026"
summary: "Learns latent action world models in the wild."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2601_05230_learning-latent-action-world-models-in-t.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2601-05230-learning-latent-action-world-models-in-the-wild_arxiv_2601_05230.md
original:
  - ../../sources/papers/sa-2601-05230-learning-latent-action-world-models-in-the-wild_arxiv_2601_05230.md
authors:
  - "Quentin Garrido"
  - "Tushar Nagarajan"
  - "Basile Terver"
  - "Nicolas Ballas"
  - "Yann LeCun"
  - "Michael Rabbat"
institutions: [meta, nyu]
---

# Learning Latent Action World Models In The Wild

**Learning Latent Action World Models In The Wild** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 200/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。

> 署名核对（2027-01-02）：[arXiv:2601.05230v2 作者元数据](https://arxiv.org/abs/2601.05230v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2601.05230v2) 中明确匹配的已注册机构：Meta、NYU。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Learns latent action world models in the wild.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Learns latent action world models in the wild.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph TRAIN["阶段一：自然视频上联合训练"]
        direction TB
        VID["野外视频 YoutubeTemporal1B：16 帧 / 4 fps"] --> ENC["冻结的帧因果编码器 V-JEPA 2-L → 表征 s_t, s_t+1"]
        ENC --> IDM["逆动力学模型 IDM g_φ：由 s_t, s_t+1 推出潜动作 z_t"]
        IDM --> REG["信息正则：稀疏 / 加噪 / 离散化"]
        REG --> WM["世界模型 p_ψ（ViT-L，AdaLN-zero 以 z_t 条件）预测 s_t+1"]
        ENC --> WM
        WM --> LOSS["L1 预测损失，与 IDM 联合训练"]
    end
    subgraph CTRL["阶段二：潜动作作为通用动作接口"]
        direction TB
        ACTS["已知动作（可选加入过去表征）"] --> CTRLM["控制器：MLP / cross-attention adapter"]
        CTRLM -->|"L2 回归到 IDM 给出的潜动作"| LA["潜动作 z"]
    end
    TRAIN --> CTRL
    LA --> PLAN["世界模型 rollout + CEM 规划：距离目标表征最小"]
```

图依据：论文 §3–§4（Fig.2 潜动作世界模型、式 L_t 与三类正则）、§5 实现细节、§7（Fig.9 控制器训练、CEM 规划）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 200/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2601.05230> |

## 核心机制（归纳）

该方法用同一冻结 V-JEPA 2 编码器训练正逆动力学，以约束潜动作容量并在新领域训练动作适配器。

## 评测与指标

冻结 V-JEPA 2-L，联合训练逆动力学与前向模型，比较稀疏、加噪和量化三类瓶颈。表 1 在剪接帧处的 LPIPS 均增至 2 倍以上。附录 C 中高容量加噪的 DROID 位移误差 0.10 m，V-JEPA 2-AC 为 0.15 m。RECON RPE 为 0.40，NWM 为 0.35。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

连续潜动作能表达更丰富的变化，控制规划还依赖适配器及其相机上下文。

- 用剪接视频探测未来泄漏，并用循环迁移测泛化。
- 将已知动作与前一帧表示共同输入控制器。
- 以 DROID 位移误差和 RECON 位姿误差分别验收。

## 原文核对

通读第 1–11 节、图 1–12 与附录 A–H，涵盖容量、泄漏、跨视频迁移及 DROID 和 RECON 规划。

[论文 PDF](https://arxiv.org/pdf/2601.05230v2) · [原文归档](../../sources/papers/sa-2601-05230-learning-latent-action-world-models-in-the-wild_arxiv_2601_05230.md)

## 源码运行时序图

**待核对**。论文和附录给出三类潜动作正则、控制器与规划协议。已检查原论文和引用入口，未定位作者实现的训练、控制或评测脚本。

> 核对依据（2026-12-09）：<https://arxiv.org/abs/2601.05230v2>。

## 工程实践

动作与相机视角相关，控制器需要前一帧表示。附录 H 显示机械臂离开视野时可能停滞。区分使用未来的 IDM 上界、控制器生成与候选规划三种结果。

## 常见误区与局限

冻结的视觉特征与静态正则强度共同约束容量。高容量潜动作的随机采样与推断分布可能偏离。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2601-05230-learning-latent-action-world-models-in-the-wild_arxiv_2601_05230.md)
- [`sources/papers/sun_awesome_wm_2601_05230_learning-latent-action-world-models-in-t.md`](../../sources/papers/sun_awesome_wm_2601_05230_learning-latent-action-world-models-in-t.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2601.05230>
- [arXiv PDF](https://arxiv.org/pdf/2601.05230)：已通读方法部分（实验与附录以略读为准）：§1–§4（问题设定、三类信息正则、实现细节）与 §7（控制器训练与规划）；§5–§6 与附录略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2601.05230)

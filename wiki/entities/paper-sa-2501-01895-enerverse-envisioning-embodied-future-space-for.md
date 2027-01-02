---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2501.01895"
venue: "arXiv 2025"
summary: "Envisions embodied future space for robotics manipulation."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2501_01895_enerverse-envisioning-embodied-future-sp.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/enerverse-ac.md
original:
  - ../../sources/papers/sun_awesome_wm_2501_01895_enerverse-envisioning-embodied-future-sp.md
authors:
  - "Siyuan Huang"
  - "Liliang Chen"
  - "Pengfei Zhou"
  - "Shengcong Chen"
  - "Zhengkai Jiang"
  - "Yue Hu"
  - "Yue Liao"
  - "Peng Gao"
  - "Hongsheng Li"
  - "Maoqing Yao"
  - "Guanghui Ren"
institutions: [shanghai-ai-lab, agibot, sjtu, cuhk, nus]
---

# EnerVerse

**EnerVerse: Envisioning Embodied Future Space for Robotics Manipulation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 292/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2501.01895v3 作者元数据](https://arxiv.org/abs/2501.01895v3)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2501.01895v3) 中明确匹配的已注册机构：Shanghai AI Lab、AgiBot、SJTU、CUHK、NUS。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Envisions embodied future space for robotics manipulation.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Envisions embodied future space for robotics manipulation.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["输入：多视角观测帧 + 相机内外参 + 任务文本 c（T5 编码）"] --> VAE["VAE 编码为图像 latent，拼接逐视角 ray-direction map"]
    VAE --> GEN["Multi-view diffusion generator：2D/3D Conv + Spatial / Temporal Attention"]
    MEM["Sparse memory：稀疏采样的 clean 帧作上下文（约 80% 帧可丢弃）"] --> GEN
    GEN --> CHUNK["Next chunk diffusion：去噪得到未来 chunk 的 latent"]
    CHUNK -->|"新 chunk 作为下一轮 clean 输入"| GEN
    CHUNK -->|"帧与 EoS 的 L1 距离低于阈值则停止"| FUT["解码得到 embodied future space（逐视角、逐帧）"]
    GEN -->|"首个去噪步 UNet middle block 特征 E"| ACT["EnerVerse-A：DiT 动作头（Diffusion Policy）去噪出动作块，d=7"]
    FUT --> GS["EnerVerse-D：生成多视角视频 + 位姿 → 4DGS 重建并渲染"]
    GS -->|"加噪后回灌，迭代优化"| GEN
```

图依据：论文 §2.1 Next Chunk Diffusion、§2.2 4D Embodied Space Generation、§2.3 From 4D Embodied Space to Physical Action / Fig.2、Fig.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 292/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2501.01895> |
| 项目页 | <https://sites.google.com/view/enerverse> |

## 核心机制（归纳）

### 策展导读要点

Envisions embodied future space for robotics manipulation.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2501.01895) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EnerVerse」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 实验调用者
  participant I as infer_all.py
  participant D as 观测动作与相机输入
  participant M as 动作条件模型
  participant O as 输出目录
  U->>I: 提供配置与生成目标
  I->>D: 载入图像、动作和相机参数
  I->>M: 载入权重并提交条件
  M->>I: 返回生成序列
  I->>O: 保存结果
```

图覆盖后续公开实现 EnerVerse-AC。此路径对应动作条件版本，原始 EnerVerse 的其余实验见论文。

> 核对依据（2026-12-07）：[`AgibotTech/EnerVerse-AC@fffbdc36`](https://github.com/AgibotTech/EnerVerse-AC/tree/fffbdc364009ba30080c837b79f125e8c7d2d2d1) 的 [`main/infer_all.py`](https://github.com/AgibotTech/EnerVerse-AC/blob/fffbdc364009ba30080c837b79f125e8c7d2d2d1/main/infer_all.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

LIBERO-Object 先适配视频生成再训练策略为 93.2%，省略该适配为 85.0%。真机格位放置乘积得分为 0.67；动作单视角约 300 ms/块，单视角视频生成约 20 s/块。

附录 G 正文写策略头 18 个 DiT 块，Fig. 12 标 14 块。真机最远两格抓取与放置分数均为一，但位置指令分数为零，需保留分项区别。

## 工程实践

逐段核对相机标定、多视图生成、动作条件和策略。区分原论文各模块与 EnerVerse-AC 公开配置。

## 局限

论文指出快速运动及复杂交互会产生视频伪影，生成数据用于策略前需校验动作与几何。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [EnerVerse-AC 源码归档](../../sources/repos/enerverse-ac.md)（<https://github.com/AgibotTech/EnerVerse-AC>）

- [`sources/papers/sun_awesome_wm_2501_01895_enerverse-envisioning-embodied-future-sp.md`](../../sources/papers/sun_awesome_wm_2501_01895_enerverse-envisioning-embodied-future-sp.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2501.01895>
- [arXiv PDF](https://arxiv.org/pdf/2501.01895)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2（2.1–2.3）、§3.1 实验设定（模型细节）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2501.01895)

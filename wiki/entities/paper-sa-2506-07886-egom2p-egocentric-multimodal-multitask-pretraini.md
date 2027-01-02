---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2027-01-02
arxiv: "2506.07886"
venue: "ICCV 2025"
summary: "A unified design supporting multitasking across diverse egocentric perception and synthesis tasks, including gaze prediction, egocentric camera tracking, and monocular depth estimation, and also serves as a generative mo"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../entities/paper-reviv4d.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2506_07886_egom2p-egocentric-multimodal-multitask-p.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
original: ../../sources/papers/sun_awesome_ego_2506_07886_egom2p-egocentric-multimodal-multitask-p.md
authors:
  - "Gen Li"
  - "Yutong Chen"
  - "Yiqian Wu"
  - "Kaifeng Zhao"
  - "Marc Pollefeys"
  - "Siyu Tang"
institutions: [eth, zju, microsoft]
---

# EgoM2P

**EgoM2P: Egocentric Multimodal Multitask Pretraining** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 234/249** 篇，分组 **Pre-trained Foundation Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2506.07886v4 作者元数据](https://arxiv.org/abs/2506.07886v4)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2506.07886v4) 中明确匹配的已注册机构：ETH Zürich、Zhejiang University、Microsoft。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

A unified design supporting multitasking across diverse egocentric perception and synthesis tasks, including gaze prediction, egocentric camera tracking, and monocular depth estimation, and also serves as a generative model for conditional egocentric video synthesis

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- A unified design supporting multitasking across diverse egocentric perception and synthesis tasks, including gaze prediction, egocentric camera tracking, and monocular depth estimation, and also serves as a generative model for conditional egocentric video synthesis
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["8 个第一人称数据集<br/>RGB / 深度 / 视线 gaze / 相机轨迹"] --> B["数据整理: 切分为 clip → 标注 (RollingDepth 伪深度, EgoGen 合成数据) → 标准化"]
    B --> C["分词器: Cosmos 编码 RGB 与深度<br/>Transformer VQ-VAE 编码 gaze 与相机轨迹"]
    C --> D["多模态 token 库 (约 40 亿 token)<br/>缺失模态记为占位并遮蔽"]
    D --> E["按数据集再按模态采样<br/>互斥的可见输入 token 与目标 token"]
    E --> F["模态专属 Embedding + 位置编码"]
    F --> G["T5-Base 风格编码器-解码器<br/>多模态掩码预训练, 交叉熵损失"]
    G --> H["推理: 多步并行解码<br/>classifier-free guidance + nucleus 采样"]
    H --> I["任意模态到任意模态: 相机跟踪 / gaze 估计 / 单目深度 / 条件视频生成"]
```

图依据：论文 §3.1-3.4 / Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 234/249 |
| 分组 | Pre-trained Foundation Models |
| 出处 | ICCV 2025 |
| 论文 | <https://arxiv.org/abs/2506.07886> |

## 核心机制（归纳）

### 策展导读要点

A unified design supporting multitasking across diverse egocentric perception and synthesis tasks, including gaze prediction, egocentric camera tracking, and monocular depth estimation, and also serves as a generative model for conditional egocentric video synthesis

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.07886) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Pre-trained Foundation Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「EgoM2P」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Pre-trained Foundation Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **第一视角多模态屏蔽预训练配比**：依据 `arXiv:2506.07886`，EgoM2P 联合建模第一视角 RGB、深度、凝视点与相机轨迹等模态，下游微调时需根据可用传感器组合调整交叉模态掩码率（清单未附带公开源码）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2506.07886` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 后续统一 4D 重建：[ReViV](../entities/paper-reviv4d.md) — 在 EgoM2P scene-centric 多任务上扩展全身/双手联合分布
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2506_07886_egom2p-egocentric-multimodal-multitask-p.md`](../../sources/papers/sun_awesome_ego_2506_07886_egom2p-egocentric-multimodal-multitask-p.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2506.07886>
- [arXiv PDF](https://arxiv.org/pdf/2506.07886)：已通读方法部分（实验与附录以略读为准）：§1 Introduction、§3 Method（3.1-3.5）

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2506.07886)

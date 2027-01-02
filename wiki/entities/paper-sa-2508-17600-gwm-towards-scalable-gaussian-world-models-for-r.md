---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2508.17600"
venue: "arXiv 2025"
summary: "A 3D Gaussian Splatting‑based world model that enhances visual representation learning and serves as a robust neural simulator for model‑based reinforcement learning."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2508_17600_gwm-towards-scalable-gaussian-world-mode.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2508_17600_gwm-towards-scalable-gaussian-world-mode.md
authors:
  - "Guanxing Lu"
  - "Baoxiong Jia"
  - "Puhao Li"
  - "Yixin Chen"
  - "Ziwei Wang"
  - "Yansong Tang"
  - "Siyuan Huang"
---

# GWM

**GWM: Towards Scalable Gaussian World Models for Robotic Manipulation** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 025/571** 篇，分组 **112 Differentiable Physics Engines & Neural Simulators**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2508.17600v2 作者元数据](https://arxiv.org/abs/2508.17600v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

A 3D Gaussian Splatting‑based world model that enhances visual representation learning and serves as a robust neural simulator for model‑based reinforcement learning.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- A 3D Gaussian Splatting‑based world model that enhances visual representation learning and serves as a robust neural simulator for model‑based reinforcement learning.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["单/双视角图像 I"] --> B["Splatt3R 前馈 3D-GS<br/>(Mast3R 点图 + 参数预测头)"]
    B --> C["3D Gaussian 世界状态 G"]
    C --> D["FPS 下采样为 G_N<br/>作 query 交叉注意力聚合 G"]
    D --> E["3D Gaussian VAE 编码器<br/>定长隐变量 x (N×D)"]
    E --> F["Latent Diffusion Transformer<br/>条件: 历史状态 + 动作 a_t + 噪声步 τ (AdaLN)"]
    F --> G["预测未来隐状态 x_t+1"]
    G --> H["VAE 解码器重建未来 Gaussians"]
    H --> I["渲染出未来图像"]
    F -. "首个去噪步特征" .-> J["模仿学习: BC-transformer / Diffusion Policy"]
    G --> K["MBRL: 加奖励预测头, MBPO 式策略优化"]
```

图依据：论文 §3.1 World State Encoding、§3.2 Diffusion-based Dynamics Modeling、§3.3 GWM for Policy Learning / Fig.2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 025/571 |
| 分组 | 112 Differentiable Physics Engines & Neural Simulators |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2508.17600> |

## 核心机制（归纳）

### 策展导读要点

A 3D Gaussian Splatting‑based world model that enhances visual representation learning and serves as a robust neural simulator for model‑based reinforcement learning.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2508.17600) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **112 Differentiable Physics Engines & Neural Simulators** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「GWM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **112 Differentiable Physics Engines & Neural Simulators**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **3D 高斯神经模拟器兼作视觉 RL 环境**：依据 `arXiv:2508.17600`，GWM 基于 3D Gaussian Splatting 联合预测动作后场景几何与外观演化，可同时为模仿学习提供几何表征并为视觉 RL 提供高吞吐神经仿真 rollout（清单未绑定源码仓库）。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2508.17600` 的论文实体节点，清单元数据未绑定可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2508_17600_gwm-towards-scalable-gaussian-world-mode.md`](../../sources/papers/sun_awesome_wm_2508_17600_gwm-towards-scalable-gaussian-world-mode.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2508.17600>
- [arXiv PDF](https://arxiv.org/pdf/2508.17600)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1–3.3）、§4 实验设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2508.17600)

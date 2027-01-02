---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2408.06072"
venue: "ICLR 2025"
summary: "RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2408_06072_cogvideox-text-to-video-diffusion-models.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2408_06072_cogvideox-text-to-video-diffusion-models.md
authors:
  - "Zhuoyi Yang"
  - "Jiayan Teng"
  - "Wendi Zheng"
  - "Ming Ding"
  - "Shiyu Huang"
  - "Jiazheng Xu"
  - "Yuanming Yang"
  - "Wenyi Hong"
  - "Xiaohan Zhang"
  - "Guanyu Feng"
  - "Da Yin"
  - "Yuxuan Zhang"
  - "Weihan Wang"
  - "Yean Cheng"
  - "Bin Xu"
  - "Xiaotao Gu"
  - "Yuxiao Dong"
  - "Jie Tang"
---

# CogVideoX

**CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 067/564** 篇，分组 **Components of WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2408.06072v3 作者元数据](https://arxiv.org/abs/2408.06072v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    VID["视频"] --> VAE["3D causal VAE 编码器：8×8×4 压缩到潜空间"]
    VAE --> PATCH["patchify 展开为 z_vision 序列"]
    TXT["文本"] --> T5["T5 编码为 z_text"]
    PATCH --> CAT["沿序列维拼接 z_text 与 z_vision"]
    T5 --> CAT
    TS["扩散时间步 t"] --> ADALN["Expert AdaLN：Vision / Text 两路分别调制"]
    CAT --> BLK["Expert Transformer 块堆叠：3D-RoPE + 3D Full Attention"]
    ADALN --> BLK
    BLK --> UNP["unpatchify 还原潜空间形状"]
    UNP --> DEC["3D causal VAE 解码器"]
    DEC --> OUT["生成视频"]
    subgraph TRAINING["训练策略"]
        FP["Multi-Resolution Frame Pack：混合时长/分辨率同批"] --> PT["渐进式分辨率训练 256px → 512px → 768px，再高质量微调"]
        PT --> EUS["Explicit Uniform Sampling：按 rank 分区间采样扩散时间步"]
    end
    EUS -.-> BLK
```

图依据：论文 §2 架构（Fig.3、§2.1 3D VAE、§2.2 Expert Transformer）与 §3 训练（§3.1 Frame Pack、§3.2 渐进训练、§3.3 Explicit Uniform Sampling）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 067/564 |
| 分组 | Components of WAMs |
| 出处 | ICLR 2025 |
| 论文 | <https://openreview.net/forum?id=LQzN6TRFg9> |
| 子类 / 象限 | Video & world prediction backbones · 视频生成Backbone · 不适用 |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://openreview.net/forum?id=LQzN6TRFg9) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Components of WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「CogVideoX」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Components of WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **3D 全注意力视频生成：** 将 CogVideoX 作为具身视频先验或视觉生成骨干时，需对照 `arXiv:2408.06072` 评估 3D causal VAE 压缩损失与推理显存带宽预算。

## 源码运行时序图

不适用：本页为 RCL Awesome World-Action Models 清单论文索引节点（清单未直接绑定官方训练仓）；具体实验设置详见 `arXiv:2408.06072` 原文。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2408_06072_cogvideox-text-to-video-diffusion-models.md`](../../sources/papers/rcl_awesome_wam_2408_06072_cogvideox-text-to-video-diffusion-models.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://openreview.net/forum?id=LQzN6TRFg9>
- [arXiv PDF](https://arxiv.org/pdf/2408.06072)：已通读方法部分（实验与附录以略读为准）：§2 架构（3D VAE、Expert Transformer）、§3 训练（Frame Pack、渐进训练、Explicit Uniform Sampling、数据）；§4 实验略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://openreview.net/forum?id=LQzN6TRFg9)

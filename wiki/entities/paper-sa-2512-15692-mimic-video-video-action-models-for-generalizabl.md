---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-09
arxiv: "2512.15692"
venue: "arXiv 2025"
summary: "Video-action models for generalizable robot control beyond VLAs."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2512_15692_mimic-video-video-action-models-for-gene.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/mimic_video_reading_arxiv_2512_15692_mv3.md
  - ../../sources/repos/mimic-video-mimic-video.md
  - ../../sources/sites/mimic-video-github-io.md
original:
  - ../../sources/papers/mimic_video_reading_arxiv_2512_15692_mv3.md
---

# mimic-video

**mimic-video: Video-Action Models for Generalizable Robot Control Beyond VLAs** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 218/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。

## 一句话定义

Video-action models for generalizable robot control beyond VLAs.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Video-action models for generalizable robot control beyond VLAs.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  IN["输入: 过去帧上下文 (5 帧) + 语言指令 l + 本体状态 q"] --> VM["视频模型 Cosmos-Predict2 (2B latent DiT)\n3D tokenizer 编码, T5 语言 cross-attention"]
  VM --> PART["部分去噪: 从噪声积分到中间流时间 τv\n(默认 τv = 1, 仅需一次前向)"]
  PART --> HID["取前 k 层隐藏状态 h(τv)\n作为潜在视频计划"]
  HID --> AD["动作解码器 (DiT, 充当逆动力学模型 IDM)\ncross-attend 视频表示, 并编码本体状态 + 带噪动作"]
  AD --> DEN["以独立动作流时间 τa 完整去噪"]
  DEN --> ACT["动作块 A_t"]
  S1["训练阶段 1: LoRA 微调视频骨干\n(机器人视频数据)"] -.-> VM
  S2["训练阶段 2: 冻结骨干, 从零训练动作解码器\n(flow matching, 独立采样 τv 与 τa)"] -.-> AD
```

图依据：论文 §IV（架构：视频模型 / 动作解码器 / 动作采样 / 训练）、Fig.3、Algorithm 1–2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 218/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2512.15692> |
| 项目页 | <https://mimic-video.github.io> |

## 核心机制（归纳）

MimicVideo 用部分去噪的潜视频计划条件化动作解码器，可独立更换两个检查点。

## 评测与指标

表 II 的 LIBERO 三组平均为 93.9%，同数据量 π0.5 风格基线 85.9%，微调的 OpenVLA-OFT 96.9%。表 I 的 SIMPLER 平均 46.9%，逐任务调视频噪声截止点后 56.3%。图 5 的十倍数据效率针对冻结视频骨干后训练动作解码器。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

冻结视频主干的设置在 LIBERO 与 SIMPLER 展示了不同的数据效率和成功率。

- 每组任务分别记录视频噪声截止点。
- 区分固定配置与逐任务搜索配置的 SIMPLER 结果。
- 闭环评测时记录动作缓存何时重新生成。

## 原文核对

通读正文第 I–VI 节、算法 1–2、表 I–IV 和附录 A–E。

[论文 PDF](https://arxiv.org/pdf/2512.15692v2) · [原文归档](../../sources/papers/mimic_video_reading_arxiv_2512_15692_mv3.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as eval.sh
  participant E as LIBERO OffScreenRenderEnv
  participant R as run.py
  participant P as VAMInference
  participant M as Video2World2Action
  S->>R: 传入任务组、两个检查点和统计文件
  R->>E: 重置任务并取图像与机器人状态
  R->>P: step 更新图像和低维状态历史
  P->>M: 动作缓冲为空时根据语言和历史采样
  M->>P: 返回一段动作并写入缓存
  P->>R: 返回本步转换后的动作
  R->>E: step 执行动作并取得新观测
```

图覆盖 LIBERO 公开评测。video backbone 与 action decoder 分别加载，动作缓存执行到设定步数后重新推理。

> 核对依据（2026-12-09）：[`mimic-video/mimic-video@a38dbfee`](https://github.com/mimic-video/mimic-video/tree/a38dbfeee312d50d42e001d2539282ab72b69c24) · [`README.md`](https://github.com/mimic-video/mimic-video/blob/a38dbfeee312d50d42e001d2539282ab72b69c24/README.md)、[`eval/libero/eval.sh`](https://github.com/mimic-video/mimic-video/blob/a38dbfeee312d50d42e001d2539282ab72b69c24/eval/libero/eval.sh)、[`eval/libero/run.py`](https://github.com/mimic-video/mimic-video/blob/a38dbfeee312d50d42e001d2539282ab72b69c24/eval/libero/run.py)。

## 工程实践

分开记录视频主干微调数据和动作标注量。默认视频噪声时刻为 1，仅用一次骨干前向，逐任务调整会增加计算。

## 常见误区与局限

部分去噪依赖选定的截止点。逐任务调节所得分数对应有任务级调参的评测设置。

## 关联页面

- [世界动作模型纵深路线](../../roadmap/depth-wam.md) · 对应 Stage 2。
- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/mimic_video_reading_arxiv_2512_15692_mv3.md)
- [官方源码及版本](../../sources/repos/mimic-video-mimic-video.md)
- [官方项目页核对](../../sources/sites/mimic-video-github-io.md)
- [`sources/papers/sun_awesome_wm_2512_15692_mimic-video-video-action-models-for-gene.md`](../../sources/papers/sun_awesome_wm_2512_15692_mimic-video-video-action-models-for-gene.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2512.15692>
- [arXiv PDF](https://arxiv.org/pdf/2512.15692)：已通读方法部分（实验与附录以略读为准）：摘要、§I–§II 略读、§IV（Preliminaries、视频模型、动作解码器、动作采样、训练）、§V 实验设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2512.15692)

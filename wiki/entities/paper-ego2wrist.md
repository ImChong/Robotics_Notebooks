---
type: entity
title: "Ego2Wrist：从第一视角视频合成双腕视角"
project_id: ego2wrist
arxiv: "2611.29850"
project: https://adonis-galaxy.github.io/Ego2Wrist/
code: https://github.com/Adonis-galaxy/Ego2Wrist
tags: [paper, egocentric-vision, video-generation, synthetic-data, yale, google-deepmind, brown, nvidia]
status: complete
updated: 2026-12-02
summary: "Ego2Wrist 把头部视频和语言作为条件，用共享潜变量面板生成同步双腕视角，再以手中心跨视角一致性筛选头部单视角视频的合成标签，迭代训练生成器。"
original:
  - ../../sources/papers/ego2wrist_arxiv_2611_29850.md
sources:
  - ../../sources/papers/ego2wrist_arxiv_2611_29850.md
  - ../../sources/sites/ego2wrist-project.md
  - ../../sources/repos/ego2wrist.md
related:
  - ../methods/generative-data-augmentation.md
  - ../methods/robot-learning-data-pipelines.md
  - ../tasks/manipulation.md
  - ../../roadmap/depth-embodied-data.md
---

# Ego2Wrist：从第一视角视频合成双腕视角

*Ego2Wrist: Bootstrapping Wrist-View Synthesis from Egocentric Video*

## 一句话定义

用头戴视频和任务描述生成与输入时序对齐的左右腕部视频，并以手附近的跨视角内容一致性筛选合成训练数据；输出是视频，不是机器人策略、动作或触觉。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HCC | Hand-Centric Cross-View Consistency | 不使用真实腕图的内容一致性指标 |
| LPIPS | Learned Perceptual Image Patch Similarity | 对真实目标腕图的感知距离，越低越好 |
| LoRA | Low-Rank Adaptation | 在视频 Transformer 线性层上训练低秩增量 |
| CFG | Classifier-Free Guidance | 论文通过有头图和灰色头图两支引导，保持文本相同 |
| EMA | Exponential Moving Average | 主表权重采用参数滑动平均 |

## 为什么重要

真实腕部相机能提供动作近景，但大量人类第一视角素材只有头部相机。此工作给出了将头戴视频补成腕部视角的可检验数据扩增方案，也展示为什么视觉相似性不能替代接触、几何或下游操作验证。

## 核心原理与流程总览

- **面板视频扩散。** 用 Wan2.2-Fun-5B-InP，将头、左腕、右腕的潜变量沿宽度拼接；头部已知区域冻结，双腕区域加噪并只在腕列计算流匹配损失。文本经跨注意力参与生成。49 帧、每视角 384×512，推理无需输入每帧腕相机位姿。
- **相机条件分支。** 以观看射线、有效像素与安装编码表达镜头，训练用虚拟重渲染做相机增强。这是另行评测的分支；主表和发布的 M0 不是相机条件版。
- **HCC 拒绝采样。** 对 13 个时间位置检测头视角的同侧手，在手周围区域与生成腕图之间对 DINOv3 patch 特征双向匹配。每段只采一次，在不同片段之间保留前 30%，和真实配对数据混入下一轮；HCC 不作训练奖励。

```mermaid
flowchart LR
  P["同步头部与双腕视频"] --> T["共享潜变量面板训练"]
  T --> G["固定头图、文本条件下生成双腕"]
  H["头戴视频片段与任务描述"] --> G
  G --> Q["同侧手区域与生成腕图做 HCC 内容匹配"]
  Q --> S["跨窗口保留前 30%"]
  S --> R["和真配对数据混合续训"]
  P --> R
  R --> G
```

## 源码运行时序图

固定提交的配对评测入口 `e2w.sample`；头部单视角循环是另一路 `rsi/generate.py` → `rsi/score.py` → `rsi/build_round.py`。

```mermaid
sequenceDiagram
  autonumber
  participant U as 使用者
  participant E as e2w.sample
  participant D as MultiEvalWindows
  participant V as Wan VAE
  participant F as Transformer 加 M0 LoRA
  participant O as JSONL / 可选 MP4
  U->>E: 提供索引、文本向量和 LoRA
  E->>D: 按评测拆分取同步窗口
  D-->>E: 头与双腕帧、文本键
  E->>V: encode_views 编码各视角
  E->>F: generate 固定头条件、迭代双腕噪声
  F-->>E: 去噪面板
  E->>V: decode_views 解码三视角
  V-->>E: 生成帧
  E->>E: 用真实腕帧计算成对评测指标
  E->>O: 记录分片指标与选定可视化
```

真实腕图只在该配对评测路径用于对照，生成阶段仅将头列作为已知视频条件。详见[源码归档](../../sources/repos/ego2wrist.md)。

## 实验结果与对比

| 设置 | 作者报告 | 边界 |
|---|---|---|
| 4 套数据，主测试 375 段 | LPIPS 0.365 对微调 WorldWander 0.510；人工比较中 76% 回答偏好 Ego2Wrist | 两者训练窗口约 201.7 万对 12.8 万，非等算力；未被监测的 257 段为 0.351 对 0.504 |
| Egocentric-10K 伪标签首轮 | 38,657 段生成、11,597 段被保留，标准集较随机选样 LPIPS 降 0.0020 | 首轮扩展 EgoPro 集未见显著差异；77% 是人对保留/未保留片段的选择，不是逐段生成成功率 |
| 三轮相对 M0 | 标准集 LPIPS −0.0068；600 段扩展 EgoPro 集 −0.0035 | 绝对收益小；多轮有输出趋同风险，未验证真实操作策略 |
| 接触探针（附录 E） | EgoTouch 真腕对生成腕 AUROC 差 +0.138，HumanTouch 差 +0.041、区间跨零 | 生成腕图在两集均弱于头视角手区裁切；不等同于真实接触观测 |

## 结论

Ego2Wrist 支持生成与输入内容对应的双腕视频，HCC 可在特定设置筛数据，但证据还不足以把合成腕图当作真实腕部监督的替代。

- 复用 M0 主表时区分 EMA 与 raw LoRA，并固定数据拆分、CFG 和种子。
- 把 HCC、几何布局、接触时序和下游任务效果作为不同验收轴。
- 对自训练至少保留固定真实流、随机选样对照和未参与判定的测试集；记录扩展域的变化和生成多样性。

## 工程实践

- 若只验证推理链，先从有许可且有真腕参照的一小段配对数据开始，再比较 LPIPS、布局与左右腕对应；训练与 HCC 不必强行共用 Python 环境。
- 公开的 Apache-2.0 代码不等于可商用权重：M0 LoRA 是 **CC BY-NC 4.0**，另需基础模型、切分与文本缓存；HCC 检测器、DINOv3 和各数据集各有条款。
- 进入机器人学习前应补时间同步、后续动作标签、相机实际几何和目标平台的闭环对照；本次为源码核对，未跑 GPU 或下载受限资产。

## 局限与风险

- HCC 判断“有什么”，不保证“在哪里”。裁切复制头图的分数可超过真腕图，不应用作跨方法排名、直接奖励，或同输入多次采样的可靠排序器。
- 部分测试片段参与训练日程选择，人类偏好为特定研究设置。模型未训练或验证基于合成腕视角的下游机器人策略，未公开 M1–M3 权重。
- 单目头戴输入无法确定完整被遮挡内容、真实接触时刻或力大小；不将生成视觉用作动作监督真值。

## 关联页面

- [生成式数据扩增](../methods/generative-data-augmentation.md)：区分新视角生成与可用动作标签。
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：记录真实流、合成流和筛选溯源。
- [操作任务](../tasks/manipulation.md)：将视频质量和真正操作成功率分开验收。
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)：Stage 4 合成与扩增案例。

## 参考来源

- [论文 v1 归档](../../sources/papers/ego2wrist_arxiv_2611_29850.md)
- [官方项目核验](../../sources/sites/ego2wrist-project.md)
- [源码与权重核验](../../sources/repos/ego2wrist.md)

## 推荐继续阅读

- [官方项目页：可视化与 HCC 试验](https://adonis-galaxy.github.io/Ego2Wrist/)
- [作者发布的 M0 LoRA 模型卡](https://huggingface.co/adonis126/Ego2Wrist)

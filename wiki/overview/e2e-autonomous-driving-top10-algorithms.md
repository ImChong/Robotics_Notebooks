---
type: overview
tags: [autonomous-driving, end-to-end, planning, vlm, world-models, diffusion, shenlan]
status: complete
updated: 2026-12-10
summary: "深蓝AI《端到端自动驾驶：十大前沿算法盘点》技术地图：UniAD→VAD→DriveVLM→EMMA→GAIA-1→SparseDrive→Senna→MomAD→DriveTransformer→DiffusionDrive；每篇独立完整实体页。"
original: ../../sources/papers/mm_future_arxiv_2609_20377.md
sources:
  - ../../sources/blogs/wechat_shenlan_ai_ad_e2e_top10.md
  - ../../sources/papers/mm_future_arxiv_2609_20377.md
  - ../../sources/papers/qwen_drive_1_0_arxiv_2609_00111.md
related:
  - ./autonomous-driving-core-algorithms-series.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../entities/paper-s-squared-vla.md
  - ../entities/paper-m4world.md
  - ../entities/paper-mmhu.md
  - ../entities/paper-uniad.md
  - ../entities/paper-diffusiondrive.md
  - ../entities/paper-birdriver.md
  - ../entities/paper-mm-future.md
  - ../entities/paper-qwen-drive-1-0.md
  - ../entities/paper-rise-adaptive-imagination-wam.md
---

# 端到端自动驾驶：十大前沿算法技术地图

> **本页定位**：深蓝AI 微信公众号 [**《端到端自动驾驶：十大前沿算法盘点》**](https://mp.weixin.qq.com/s/kb4aNFyCLWMKEVgjiX6F_g)（2026-07-23）的 **父节点阅读坐标**；按演进线索挂接十篇 **完整论文实体**（非 stub）。姊妹篇见模块化栈专辑 [《自动驾驶核心算法盘点》技术地图](./autonomous-driving-core-algorithms-series.md)。

## 一句话定义

**端到端自动驾驶：十大前沿算法技术地图**：深蓝AI《端到端自动驾驶：十大前沿算法盘点》技术地图：UniAD→VAD→DriveVLM→EMMA→GAIA-1→SparseDrive→Senna→MomAD→DriveTransformer→DiffusionDrive；每篇独立完整实体页。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| E2E | End-to-End | 传感器到轨迹的联合学习 |
| BEV | Bird's-Eye View | 鸟瞰特征；稠密 vs 稀疏争论焦点 |
| VLM | Vision-Language Model | 开放世界常识与语言决策 |
| WM | World Model | 预测未来观测的生成式模型 |
| PDMS | Predictive Driver Model Score | NAVSIM 综合规划分 |
| TPC | Trajectory Prediction Consistency | 帧间轨迹一致性指标 |

## 为什么重要

- **研究与工程定位：** 深蓝AI《端到端自动驾驶：十大前沿算法盘点》技术地图：UniAD→VAD→DriveVLM→EMMA→GAIA-1→SparseDrive→Senna→MomAD→DriveTransformer→DiffusionDrive；每篇独立完整实体页。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 流程总览：十条线索

```mermaid
flowchart TB
  A[模块化栈瓶颈<br/>累积误差 / 目标不对齐] --> U[01 UniAD<br/>规划导向]
  U --> V[02 VAD<br/>全向量化]
  V --> S[06 SparseDrive<br/>稀疏中心]
  U --> P[09 DriveTransformer<br/>任务并行]
  U --> D[10 DiffusionDrive<br/>截断扩散]
  A --> L[03 DriveVLM<br/>VLM CoT]
  L --> E[04 EMMA<br/>一切皆语言]
  L --> N[07 Senna<br/>决策/控制解耦]
  A --> G[05 GAIA-1<br/>世界模型]
  V --> M[08 MomAD<br/>动量一致性]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 一句话观点

端到端自动驾驶正从「规划导向的可解释联合优化」分化为 **向量化/稀疏化算力路线、VLM 常识路线、生成式世界模型路线、帧间一致性量产路线、并行 Transformer 与截断扩散规划路线**；选型时应同时看开环指标、闭环仿真、延迟与可审计中间量。

## 子节点索引（十篇均已独立成页）

| 序 | 线索 | 实体页 | Venue | 开源 | 一句话 |
|----|------|--------|-------|------|--------|
| 01 | 规划导向 | [UniAD](../entities/paper-uniad.md) | CVPR 2023 Best Paper | 已开源 | 以规划为优化中心，把多视角相机 BEV 上的 Track/Map/Motion/… |
| 02 | 全向量化 | [VAD](../entities/paper-vad-vectorized-scene.md) | ICCV 2023 | 已开源 | 把驾驶场景压成边界/车道/运动/自车四类向量，在向量空间做交互与规划，摆脱密集栅… |
| 03 | VLM 链式思考 | [DriveVLM](../entities/paper-drivevlm.md) | CoRL 2025 | 部分开放（项目页） | 用 VLM 做场景描述→分析→层次化规划的类人 Chain-of-Thought… |
| 04 | 一切皆语言 | [EMMA（Waymo）](../entities/paper-emma-waymo-e2e.md) | TMLR | 未开源 | 在 Gemini 多模态大模型上，把导航/状态等非传感器输入与轨迹/检测/路网输… |
| 05 | 生成式世界模型 | [GAIA-1](../entities/paper-gaia1.md) | Technical Report | 未开源 | 约 90 亿参数的驾驶世界模型：把历史视频、文本指令与自车动作编成离散 toke… |
| 06 | 稀疏中心 | [SparseDrive](../entities/paper-sparsedrive.md) | arXiv 2024 | 已开源 | 把动态参与者与静态车道全部表示为稀疏实例，前向过程不再构建稠密 BEV 特征图，… |
| 07 | 决策与控制解耦 | [Senna](../entities/paper-senna.md) | arXiv 2024 | 已开源 | Senna-VLM 输出自然语言高层决策，Senna-E2E 在该条件下做精确数… |
| 08 | 动量感知 / 帧间一致 | [MomAD](../entities/paper-momad.md) | CVPR 2025 | 已开源 | 用轨迹动量与感知动量抑制单帧 E2E「左右横跳」，面向量产乘坐舒适与控制稳定。… |
| 09 | 任务并行 Transformer | [DriveTransformer](../entities/paper-drivetransformer.md) | ICLR 2025 | 已开源 | 检测/预测/建图/规划 Query 在同一 Transformer 块内并行交互… |
| 10 | 截断扩散实时规划 | [DiffusionDrive](../entities/paper-diffusiondrive.md) | CVPR 2025 Highlight | 已开源 | 先预测多模态锚点轨迹再截断扩散去噪，把去噪步数压到约 2 步，在 NAVSIM … |

## NAVSIM 时代 WAM 延伸（非公众号 Top10 原文）

公众号成文时 NAVSIM 尚未成为统一标尺；下列 **World–Action** 路线与上表 **DiffusionDrive / SparseDrive** 等 E2E 规划可在 **同一 PDMS/EPDMS 口径** 下对照（详见各深读页，勿跨协议硬比）：

| 线索 | 实体页 | NAVSIM headline（论文自报） | 开源 |
|------|--------|---------------------------|------|
| 潜空间联合 WAM | [Latent-WAM](../entities/paper-sa-2603-24581-latent-wam-latent-world-action-modeling-for-end.md) | 清单索引；深读见 arXiv:2603.24581 | 见项目页 |
| 自适应想象调度 | [RISE（酷哇）](../entities/paper-rise-adaptive-imagination-wam.md) | v1 **91.5 PDMS** / v2 **90.8 EPDMS** | 部分开源 |
| 多模态 joint WAM | [MM-Future](../entities/paper-mm-future.md) | v1 **94.0 PDMS** / v2 **91.5 EPDMS** | **待发布** |

## 共享驾驶 VLM 延伸（论文与代码已公开）

[Qwen-Drive-1.0](../entities/paper-qwen-drive-1-0.md) 把 Qwen3.5-4B 的共享视觉语言表征接到 BEV 3D 感知和 flow-matching 轨迹规划，覆盖驾驶问答、感知与运动规划。它与上表按单一路线归类的 Top 10 并不完全同轴，可作为后续“统一驾驶 VLM”节点；推理 / 评测实现与权重可获取，训练代码未随官方仓库发布。NAVSIM、Waymo 与 PhysicalAI 分属不同协议，数值应按各指标单独解读。

## 与模块化专辑的关系

| 专辑 | 焦点 | 入口 |
|------|------|------|
| 核心算法盘点 | 检测 / SLAM / 跟踪预测 / 规控经典模块 | [autonomous-driving-core-algorithms-series](./autonomous-driving-core-algorithms-series.md) |
| 端到端十大 | 传感器→决策统一优化及分化路线 | **本页** |

## 工程选型速记

1. **要可解释中间量 + 联合优化基线** → [UniAD](../entities/paper-uniad.md)
2. **要车端算力** → [VAD](../entities/paper-vad-vectorized-scene.md) / [SparseDrive](../entities/paper-sparsedrive.md)
3. **要长尾常识** → [DriveVLM](../entities/paper-drivevlm.md) / [Senna](../entities/paper-senna.md) / [EMMA](../entities/paper-emma-waymo-e2e.md) / [BIRDriver](../entities/paper-birdriver.md)（单帧 BEV key points + PLUTO；InterPlan 长尾；代码待发布）
4. **要仿真想象** → [GAIA-1](../entities/paper-gaia1.md)（对照 [M⁴World](../entities/paper-m4world.md)）
5. **要量产轨迹平滑** → [MomAD](../entities/paper-momad.md)
6. **要并行扩展** → [DriveTransformer](../entities/paper-drivetransformer.md)
7. **要多模态实时生成规划** → [DiffusionDrive](../entities/paper-diffusiondrive.md)
8. **要 joint WAM + 多假设 scene–action 对（NAVSIM）** → [MM-Future](../entities/paper-mm-future.md)（对照 [RISE](../entities/paper-rise-adaptive-imagination-wam.md) 的想象调度）
9. **要共享 VLM + 显式 BEV 感知 + 轨迹生成** → [Qwen-Drive-1.0](../entities/paper-qwen-drive-1-0.md)（权重、推理 / 评测代码已公开；训练代码未随仓库发布）

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [UniAD](../entities/paper-uniad.md) — 规划导向
- [VAD](../entities/paper-vad-vectorized-scene.md) — 全向量化
- [DriveVLM](../entities/paper-drivevlm.md) — VLM 链式思考
- [EMMA（Waymo）](../entities/paper-emma-waymo-e2e.md) — 一切皆语言
- [GAIA-1](../entities/paper-gaia1.md) — 生成式世界模型
- [SparseDrive](../entities/paper-sparsedrive.md) — 稀疏中心
- [Senna](../entities/paper-senna.md) — 决策与控制解耦
- [MomAD](../entities/paper-momad.md) — 动量感知 / 帧间一致
- [DriveTransformer](../entities/paper-drivetransformer.md) — 任务并行 Transformer
- [DiffusionDrive](../entities/paper-diffusiondrive.md) — 截断扩散实时规划
- [自动驾驶核心算法盘点](./autonomous-driving-core-algorithms-series.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [VLA](../methods/vla.md)
- [S²-VLA](../entities/paper-s-squared-vla.md)
- [M⁴World](../entities/paper-m4world.md)
- [MMHU](../entities/paper-mmhu.md) — 驾驶人本 Behavior VQA / 运动基准（VLM 零样本仍难）
- [Qwen-Drive-1.0](../entities/paper-qwen-drive-1-0.md) — 共享 VLM、BEV 感知与规划专家

## 参考来源

- [wechat_shenlan_ai_ad_e2e_top10.md](../../sources/blogs/wechat_shenlan_ai_ad_e2e_top10.md)
- 原始抓取：[sources/raw/wechat_shenlan_ai_ad_e2e_top10_2026-07-23/](../../sources/raw/wechat_shenlan_ai_ad_e2e_top10_2026-07-23/)
- [mm_future_arxiv_2609_20377](../../sources/papers/mm_future_arxiv_2609_20377.md)
- [qwen_drive_1_0_arxiv_2609_00111](../../sources/papers/qwen_drive_1_0_arxiv_2609_00111.md)

## 推荐继续阅读

- 原文：<https://mp.weixin.qq.com/s/kb4aNFyCLWMKEVgjiX6F_g>
- 模块化姊妹专辑：<https://mp.weixin.qq.com/mp/appmsgalbum?__biz=MzY4NjA5NTgyMQ==&action=getalbum&album_id=4596755873481310212>

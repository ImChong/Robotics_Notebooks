---
type: entity
tags: [paper, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-12-15
project_id: ego-pmove
doi: "10.1609/aaai.v40i10.37808"
venue: "AAAI 2026"
summary: "Ego-PMOVE 通过提示解耦、三路视角专家和视角查询解码预测第一视角注视热图，覆盖配对和单视角基准。"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_noarxiv_054_ego-pmove-prompt-aware-mixture-of-view-e.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
original:
  - ../../sources/papers/sun_awesome_ego_noarxiv_054_ego-pmove-prompt-aware-mixture-of-view-e.md
---

# Ego-PMOVE

**Ego-PMOVE** 由电子科技大学团队发表在 AAAI 2026，论文研究如何用外视角视频补足第一视角注视预测。

## 一句话定义

用可学习提示分离两种视角的共享与独有信息，将三支专家的输出融合为第一视角注视热图。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- 用可学习提示分离两种视角的共享与独有信息，将三支专家的输出融合为第一视角注视热图。
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 054/249 |
| 分组 | 25 Gaze Attention & Intention Prediction |
| 出处 | AAAI 2026 |
| 论文 | <https://ojs.aaai.org/index.php/AAAI/article/view/37808> |

## 核心机制（归纳）

共享权重的 CLIP-ViT 从第一视角与外视角片段提取特征。PDM 按提示分离共享和各视角独有信息。MOVE 的共享专家关联语义，差异专家处理大小和位置偏移，第一视角补偿专家在外视角缺失时提供独立特征。软路由按输入加权聚合，再由 VQGD 逐级解码热图。

```mermaid
flowchart LR
    Inputs["第一视角与外视角视频"] --> Encoder["共享 CLIP-ViT"]
    Encoder --> PDM["提示解耦 PDM"]
    PDM --> Shared["视角共享专家"]
    PDM --> Diff["视角差异专家"]
    PDM --> Ego["第一视角补偿专家"]
    Shared --> Router["软路由"]
    Diff --> Router
    Ego --> Router
    Router --> Decoder["视角查询解码 VQGD"]
    Decoder --> Heatmap["第一视角注视热图"]
```

训练用注视热图的 KL 散度和跨视角对比损失。后者拉近共享特征，并区分两类视角独有特征。

## 评测与指标

| 设置 | 指标 |
|---|---|
| EgoMe 完整模型 | 验证 F1 53.44，测试 F1 53.98 |
| EgoMe 验证消融 | 同设置纯第一视角 CLIP-ViT 的 F1 为 49.84，完整模型提升 3.60 个百分点 |
| EgoMe 验证，移除全部外视角片段 | F1 52.61 |
| 单视角基准 | Ego4D F1 46.52，EGTEA Gaze++ F1 48.39 |

表 5 的丢弃实验与表 7 的单视角基准是不同实验。

## 与其他工作对比

同一 EgoMe 验证协议下，单纯混合两种视角训练的 F1 为 50.06。表 2 中去掉共享、差异或补偿专家都会降低 F1，其中去掉差异专家后的降幅最大。

## 结论

跨视角收益来自按视角分工的特征处理；补偿分支使模型在缺失外视角时仍能预测。

1. 对比外视角可用和完全缺失两种设置，随 F1 一起记录召回率和精确率。
2. 检查训练配对是否对应同一子动作，避免把时序错配当成视角差异。
3. 将差异专家和软路由作为单独消融项，观察画面位置和尺度变化下的表现。

## 工程实践

复现实验时，从论文给出的 8 帧和 224 × 224 输入配置起步，分别保留 EgoMe 配对片段和单视角基准的官方划分。

### 源码运行时序图

**不适用**。AAAI 论文发布页与论文正文未列可独立运行的官方代码入口。

## 常见误区与局限

实验验证的是注视预测，抓取或交互任务需要另外评估。EgoMe 的第三人称观察者和第一人称模仿者执行相同子动作，训练对实际场景的迁移仍取决于动作匹配和摄像机差异。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_noarxiv_054_ego-pmove-prompt-aware-mixture-of-view-e.md`](../../sources/papers/sun_awesome_ego_noarxiv_054_ego-pmove-prompt-aware-mixture-of-view-e.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://ojs.aaai.org/index.php/AAAI/article/view/37808>

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://ojs.aaai.org/index.php/AAAI/article/view/37808)

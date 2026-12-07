---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-07
arxiv: "2603.14482"
venue: "arXiv 2026"
code: https://github.com/facebookresearch/vjepa2
summary: "Unlocks dense features in video self-supervised learning."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2603_14482_v-jepa-2-1-unlocking-dense-features-in-v.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original:
  - ../../sources/papers/sun_awesome_wm_2603_14482_v-jepa-2-1-unlocking-dense-features-in-v.md
---

# V-JEPA 2.1

**V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 121/571** 篇，分组 **44 Latent Space World Models**。下文补充作者原文的机制、实验和复现边界。

## 一句话定义

Unlocks dense features in video self-supervised learning.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Unlocks dense features in video self-supervised learning.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["图像 / 视频<br/>2D 或 3D 卷积 patch 嵌入 + 3D RoPE + 可学习 modality 嵌入"] --> X["x 视图：随机遮挡 patch"]
    IN --> Y["y 视图：完整输入"]
    X --> XE["x-encoder 处理可见 token<br/>拼接中间块归一化输出，得多层嵌入"]
    XE --> FUSE["MLP 融合多层表征并降维<br/>得到 context tokens"]
    FUSE --> CAT["与带时空位置信息的可学习 mask tokens 拼接"]
    CAT --> PRED["Predictor<br/>对 masked token 输出多层预测"]
    Y --> YE["y-encoder（EMA，stop-gradient）<br/>输出多层目标"]
    PRED --> L1["L1 损失：masked token 预测（原 V-JEPA 目标）"]
    PRED --> L2["距离加权 L1 损失：附近 context token（Dense Predictive Loss）"]
    YE --> L1
    YE --> L2
```

图依据：论文 §2.1-2.3 / Fig.4（V-JEPA 2.1 Detailed Architecture）、公式 (1)(2)。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 121/571 |
| 分组 | 44 Latent Space World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2603.14482> |
| 代码/项目 | <https://github.com/facebookresearch/vjepa2> |

## 核心机制（归纳）

### 策展导读要点

Unlocks dense features in video self-supervised learning.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 关键实验和局限见下文「原文复核」。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.14482) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **44 Latent Space World Models** 分组逐条展开。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

下文「原文复核」保留 V-JEPA 2.1 的关键结果及其测试口径；完整实验表与补充材料以论文为准。

- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as app.main
  participant B as vjepa_2_1.train
  participant C as encoder 和 predictor
  participant D as target_encoder
  participant E as 优化器
  A->>B: 读取配置并分派 2.1 训练
  B->>C: 从被遮挡的上下文计算表示与预测
  B->>D: 用目标编码器提取监督特征
  B->>E: 对预测目标计算损失并更新
  B->>D: 更新目标编码器参数
```

以 V-JEPA 2.1 的视频表征预训练为例。

> 核对依据（2026-12-07）：[`facebookresearch/vjepa2@204698b4`](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812) 的 [`README.md`](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/README.md)、[`app/main.py`](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/app/main.py)、[`app/vjepa_2_1/train.py`](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/app/vjepa_2_1/train.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 不要将指定评测设置下的结论外推至未验证场景。

## 工程实践

区分预训练和冻结特征评估脚本。比较密集视觉任务时固定视频采样及输入分辨率。

## 局限

表征评估反映论文覆盖的检测、跟踪和预测协议。部署中的控制表现需在对应任务验证。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)
- [LeVJEPA](./paper-levjepa.md) — 只监督 `[cls]` 时声称可涌现 dense patch 结构，对照本页的显式 dense loss

## 原文复核

- §2：上下文 token 同时有预测目标，并在编码器多个深度层级施加自监督；附录 A–B 分开记录预训练与蒸馏，蒸馏用冻结教师且仅以最后层监督，不是原样重复深层损失。
- §3.3 表 6：Franka 杯子任务一阶规划在相同 CEM 配置下，V-JEPA 2→2.1 抓取 60%→70%，到达和拿放仍为 100%／80%；改为 8 步规划后 2.1 抓取为 80%，但报告时间从 3 秒增至 14 秒，不能归因于模型更换本身。

详见[作者原文归档](../../sources/papers/sun_awesome_wm_2603_14482_v-jepa-2-1-unlocking-dense-features-in-v.md)。

## 参考来源

- [`sources/papers/sun_awesome_wm_2603_14482_v-jepa-2-1-unlocking-dense-features-in-v.md`](../../sources/papers/sun_awesome_wm_2603_14482_v-jepa-2-1-unlocking-dense-features-in-v.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2603.14482>
- [arXiv PDF](https://arxiv.org/pdf/2603.14482)：已通读方法部分（实验与附录以略读为准）：§2.1 Preliminaries、§2.2 Analysis、§2.3 开头及 Fig.4 图注（§2.3.1-2.3.5 细节仅略读）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2603.14482)

---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-12-07
arxiv: "2601.20540"
venue: "arXiv 2026"
summary: "Open-sourced world simulator stemming from video generation with high fidelity and robust dynamics."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2601_20540_advancing-open-source-world-models-lingb.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/repos/lingbot-world.md
original:
  - ../../sources/papers/sun_awesome_wm_2601_20540_advancing-open-source-world-models-lingb.md
---

# Advancing Open-source World Models (LingBot-World)

**Advancing Open-source World Models (LingBot-World)** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 071/571** 篇，分组 **42 Visual / Video World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Open-sourced world simulator stemming from video generation with high fidelity and robust dynamics.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Open-sourced world simulator stemming from video generation with high fidelity and robust dynamics.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph DE["数据引擎（§2）"]
        ACQ["数据获取：通用视频 + 游戏数据（画面与 WASD 键位/相机配对）<br/>+ Unreal Engine 合成渲染（真值相机位姿）"] --> PRO["数据画像：分辨率/时长过滤、切片<br/>VLM 语义分析、缺位姿者用位姿估计补伪标签"]
        PRO --> CAP["分层标注（VLM）：叙事 caption /<br/>静态场景 caption / 稠密时序 caption"]
    end
    CAP --> S1["Stage I 预训练：Wan2.2 14B 图生视频扩散模型<br/>通用视频先验"]
    S1 --> S2A["Stage II 中期训练：基础世界模型<br/>MoE 高噪/低噪双专家（共 28B），5 秒→60 秒课程训练<br/>图生视频 + 视频续写多任务"]
    S2A --> S2B["动作条件化：相机旋转 Plücker 嵌入 + 键盘多热向量<br/>经 AdaLN 注入 DiT 块；冻结主干，只训动作适配层"]
    S2B --> S3A["Stage III 后训练：因果架构适配<br/>由高噪专家初始化，块因果注意力 + KV cache<br/>diffusion forcing 训练"]
    S3A --> S3B["少步蒸馏：DMD + 对抗优化 + self-rollout 长程训练<br/>中期训练 MoE 作 real score"]
    S3B --> OUT["实时自回归交互世界模型<br/>（摘要：16 fps、延迟 < 1 秒）"]
```

图依据：论文 §2（Data Engine）、§3.1-3.4（三阶段训练流程）、Fig.4、Fig.5、Fig.6。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 071/571 |
| 分组 | 42 Visual / Video World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2601.20540> |

## 核心机制（归纳）

### 策展导读要点

Open-sourced world simulator stemming from video generation with high fidelity and robust dynamics.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2601.20540) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **42 Visual / Video World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Advancing Open-source World Models (LingBot-World)」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **42 Visual / Video World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 推理调用者
  participant G as generate_fast.py
  participant W as Wan 管线
  participant V as 视频输出
  U->>G: 提供权重目录、图像和提示
  G->>W: 初始化并请求生成
  W->>G: 返回视频张量
  G->>V: 保存生成片段
```

图覆盖 LingBot-World 快速生成分支。权重、采样参数和条件输入须对应所选模型。

> 核对依据（2026-12-07）：[`robbyant/lingbot-world@a43bec7f`](https://github.com/robbyant/lingbot-world/tree/a43bec7f8091c83e9b30b16b912f6fc906236fa6) 的 [`generate_fast.py`](https://github.com/robbyant/lingbot-world/blob/a43bec7f8091c83e9b30b16b912f6fc906236fa6/generate_fast.py)、[`generate.py`](https://github.com/robbyant/lingbot-world/blob/a43bec7f8091c83e9b30b16b912f6fc906236fa6/generate.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

### 原文核对

VBench 用 100 条超过 30 秒的生成片段；动态程度 0.8857、总一致性 0.2178。Fast 的 480p 16 FPS 在一个 GPU 节点测得，十分钟序列和目标离开视野 60 秒后重现为论文定性示例。

记忆来自上下文窗口，长序列会漂移。动作主要覆盖导航及基本移动，细粒度物体交互与多主体视角未验证。

## 工程实践

保存权重版本、条件输入和采样配置，分开测量相机控制、长片段一致性与延迟。

## 局限

视频在视觉上连贯和动力学足够可靠属于不同的评估目标。

## 关联页面

- 发布方：[Robbyant（蚂蚁灵波）](./robbyant.md) — LingBot 全栈与 World 1.0 / 2.0 对照
- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [可核查的官方代码归档](../../sources/repos/lingbot-world.md)

- [`sources/papers/sun_awesome_wm_2601_20540_advancing-open-source-world-models-lingb.md`](../../sources/papers/sun_awesome_wm_2601_20540_advancing-open-source-world-models-lingb.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2601.20540>
- [arXiv PDF](https://arxiv.org/pdf/2601.20540)：已通读方法部分（实验与附录以略读为准）：摘要、§1 引言、§2 Data Engine、§3 训练流程（3.1-3.4）。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2601.20540)

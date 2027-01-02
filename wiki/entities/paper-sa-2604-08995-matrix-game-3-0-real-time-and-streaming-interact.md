---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2604.08995"
venue: "arXiv 2026"
code: https://github.com/SkyworkAI/Matrix-Game/tree/main/Matrix-Game-3
summary: "Real-time and streaming interactive world model with long-horizon memory."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/repos/matrix-game-3-skywork.md
  - ../../sources/papers/sun_awesome_wm_2604_08995_matrix-game-3-0-real-time-and-streaming.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original:
  - ../../sources/papers/sun_awesome_wm_2604_08995_matrix-game-3-0-real-time-and-streaming.md
authors:
  - "Zile Wang"
  - "Zexiang Liu"
  - "Jiaxing Li"
  - "Kaichen Huang"
  - "Baixin Xu"
  - "Fei Kang"
  - "Mengyin An"
  - "Peiyu Wang"
  - "Biao Jiang"
  - "Yichen Wei"
  - "Yidan Xietian"
  - "Jiangbo Pei"
  - "Liang Hu"
  - "Boyi Jiang"
  - "Hua Xue"
  - "Zidong Wang"
  - "Haofeng Sun"
  - "Wei Li"
  - "Wanli Ouyang"
  - "Xianglong He"
  - "Yang Liu"
  - "Yangguang Li"
  - "Yahui Zhou"
---

# Matrix-Game 3.0

**Matrix-Game 3.0: Real-Time and Streaming Interactive World Model with Long-Horizon Memory** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 178/571** 篇，分组 **52 Game & Open-World Exploration Application**。下文补充作者原文的机制、实验和复现边界。

> 署名核对（2027-01-02）：[arXiv:2604.08995v3 作者元数据](https://arxiv.org/abs/2604.08995v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Real-time and streaming interactive world model with long-horizon memory.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Real-time and streaming interactive world model with long-horizon memory.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["鼠标/键盘动作 + 当前 prediction 噪声 latent"] --> D
    M["相机感知记忆检索<br/>(相机位姿 + 视野重叠, 相对 Plücker 编码)"] --> D
    H["近期历史帧 latent"] --> D
    D["统一 DiT: memory / history / 当前目标<br/>联合 self-attention"]
    D --> O["预测当前帧"]
    D -.->|"残差收集"| E["Error Buffer"]
    E -.->|"训练时误差注入 条件"| D
    O --> S["训练-推理对齐的少步蒸馏<br/>(多段自生成 rollout + DMD)"]
    S --> R["实时推理加速<br/>INT8 量化 / VAE 剪枝 / GPU 记忆检索"]
    R --> V["5B 模型 720p 最高 40 FPS 流式生成"]
```

图依据：论文 §3.1–§3.4 / Fig.2、Fig.4、Fig.6（四个核心组件）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 178/571 |
| 分组 | 52 Game & Open-World Exploration Application |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2604.08995> |
| 代码/项目 | <https://github.com/SkyworkAI/Matrix-Game/tree/main/Matrix-Game-3> |

## 核心机制（归纳）

### 策展导读要点

Real-time and streaming interactive world model with long-horizon memory.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 关键实验和局限见下文「原文复核」。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2604.08995) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **52 Game & Open-World Exploration Application** 分组逐条展开。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

下文「原文复核」保留 Matrix-Game 3.0 的关键结果及其测试口径；完整实验表与补充材料以论文为准。

- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as generate.py
  participant B as 配置与权重
  participant C as MatrixGame3InteractivePipeline
  participant D as 交互条件
  participant E as 视频输出
  A->>B: 解析交互标志和模型路径
  A->>C: 装配交互管线并调用 generate
  D->>C: 提供动作或相机条件
  C->>C: 推进潜空间生成及解码
  C->>E: 交付生成帧
```

以 Matrix-Game-3 分支的交互生成入口为例。

> 核对依据（2026-12-07）：[`SkyworkAI/Matrix-Game@51913b2b`](https://github.com/SkyworkAI/Matrix-Game/tree/51913b2bfa78a6d54de912b8348b1d318f4d36e2) 的 [`Matrix-Game-3/README.md`](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-3/README.md)、[`Matrix-Game-3/generate.py`](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-3/generate.py)、[`Matrix-Game-3/pipeline/inference_interactive_pipeline.py`](https://github.com/SkyworkAI/Matrix-Game/blob/51913b2bfa78a6d54de912b8348b1d318f4d36e2/Matrix-Game-3/pipeline/inference_interactive_pipeline.py)。

## 常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 不要将指定评测设置下的结论外推至未验证场景。

## 工程实践

按 Matrix-Game-3 目录配置生成入口和检查点。测试交互时保存输入帧、动作序列、分辨率与推理步数。

## 局限

平台交互帧率和动作一致性取决于所选版本及推理硬件。不同代际的模型不要混用配置。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 原文复核

- §2–4：视频、位姿、动作和提示组成训练数据；训练时重注入预测残差模拟推理误差，以相机位姿线索检索旧帧，然后用多段自回归 DMD 蒸馏及异步解码完成流式部署。
- §5.2.3 表 1：作者报告 5B、720p 的完整推理在异步 8+1 GPU 设置可达约 40 FPS；移除 INT8、轻量 VAE、GPU 检索分别为 27.38、25.79、6.60 FPS。该数值是特定并行设置的吞吐，不是单卡或键鼠到画面的端到端延迟。

详见[作者原文归档](../../sources/papers/sun_awesome_wm_2604_08995_matrix-game-3-0-real-time-and-streaming.md)。

## 参考来源

- [Matrix-Game-3 官方实现](../../sources/repos/matrix-game-3-skywork.md)

- [`sources/papers/sun_awesome_wm_2604_08995_matrix-game-3-0-real-time-and-streaming.md`](../../sources/papers/sun_awesome_wm_2604_08995_matrix-game-3-0-real-time-and-streaming.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2604.08995>
- [arXiv PDF](https://arxiv.org/pdf/2604.08995)：已通读方法部分（实验与附录以略读为准）：§1、§3（3.1 误差感知基础模型、3.2 相机感知记忆、3.3 训练-推理对齐少步蒸馏、3.4 实时推理、3.5 大模型扩展）、§4 数据系统概述

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2604.08995)

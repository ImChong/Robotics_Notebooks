---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2408.14837"
venue: "arXiv 2024"
summary: "Diffusion models are real-time game engines."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2408_14837_gamengen-diffusion-models-are-real-time.md
sources:
  - ../../sources/papers/sun_awesome_wm_2408_14837_gamengen-diffusion-models-are-real-time.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# GameNGen

**GameNGen: Diffusion Models Are Real-Time Game Engines** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 173/571** 篇，分组 **52 Game & Open-World Exploration Application**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Diffusion models are real-time game engines.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Diffusion models are real-time game engines.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["阶段一：RL 智能体与 DOOM 环境交互<br/>(PPO，输入降采样画面+地图+最近 32 个动作)"] --> B["记录整个训练过程的动作-观测轨迹 T_agent<br/>（含各技能水平）"]
    B --> C["阶段二：训练生成式扩散模型<br/>由 Stable Diffusion v1.4 初始化，去掉文本条件"]
    D["过去动作 a_<n → 动作嵌入 A_emb<br/>替代文本 cross-attention"] --> C
    E["过去帧 o_<n → 自编码器 φ 编码<br/>在通道维与加噪 latent 拼接"] --> C
    F["噪声增强：对上下文帧加随机高斯噪声<br/>噪声级别离散成桶并作为输入嵌入"] --> E
    C --> G["v-prediction 扩散损失<br/>（teacher forcing）"]
    G --> H["推理：自回归逐帧生成<br/>DDIM 4 步 + 对过去观测的 CFG"]
    H --> I["自编码器解码器输出画面<br/>（解码器单独微调以改善 HUD 细节）"]
    I -.->|"新帧加入上下文"| E
    J["玩家实时按键"] --> D
```

图依据：论文 §3 / Fig.3（方法总览）、§3.1 智能体数据采集、§3.2 生成模型训练（含 §3.2.1 噪声增强、潜在解码器微调）、推理设置。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 173/571 |
| 分组 | 52 Game & Open-World Exploration Application |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2408.14837> |

## 核心机制（归纳）

### 策展导读要点

Diffusion models are real-time game engines.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2408.14837) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **52 Game & Open-World Exploration Application** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「GameNGen」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **52 Game & Open-World Exploration Application**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2408.14837 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2408_14837_gamengen-diffusion-models-are-real-time.md`](../../sources/papers/sun_awesome_wm_2408_14837_gamengen-diffusion-models-are-real-time.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2408.14837>
- [arXiv PDF](https://arxiv.org/pdf/2408.14837)：已通读方法部分（实验与附录以略读为准）：§2 交互式世界模拟定义、§3 方法（3.1 智能体采集数据、3.2 训练扩散模型、噪声增强、解码器微调、推理采样步数）、附录训练细节略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2408.14837)

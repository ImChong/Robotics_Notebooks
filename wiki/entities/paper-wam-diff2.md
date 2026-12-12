---
type: entity
tags:
  - paper
  - vla
  - world-model
  - autonomous-driving
  - distillation
status: complete
updated: 2026-09-19
arxiv: "2608.01035"
related:
  - ../methods/vla.md
  - ../overview/vla-weekly-trends-2026-08-10-part1-technology-map.md
original:
  - ../../sources/papers/wam-diff2_arxiv_2608_01035.md
sources:
  - ../../sources/papers/wam-diff2_arxiv_2608_01035.md
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md
summary: "层次 AR→扩散蒸馏的高效智驾 VLA：分块适配/蒸馏/跨尺度整模蒸馏，将自回归预训练转为离散扩散 VLA，并行解码减轻暴露偏差。"
---

# WAM-Diff2（arXiv:2608.01035）

**WAM-Diff2**（[arXiv:2608.01035](https://arxiv.org/abs/2608.01035)）收录于 [多模空间 · 一周 VLA 研究趋势简析（2026.08.10–08.16）第一篇](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md) **世界模型** 段。

## 一句话定义

**层次 AR→扩散蒸馏的高效智驾 VLA：分块适配/蒸馏/跨尺度整模蒸馏，将自回归预训练转为离散扩散 VLA，并行解码减轻暴露偏差。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言多模态模型 |
| VLN | Vision-Language Navigation | 视觉–语言导航 |
| WAM | World Action Model | 联合未来与动作生成的具身策略 |
| TTT | Test-Time Training | 部署阶段无标注数据的在线适配 |

## 为什么重要

- 层次 AR→扩散蒸馏的高效智驾 VLA：分块适配/蒸馏/跨尺度整模蒸馏，将自回归预训练转为离散扩散 VLA，并行解码减轻暴露偏差。
- 开源状态：**待核实**（步骤 2.5，入库日 2026-09-19）。
- 与 [vla weekly trends 2026 08 10 part1 technology map](../overview/vla-weekly-trends-2026-08-10-part1-technology-map.md) 同批工作可横向对照。

## 流程总览

```mermaid
flowchart TD
  IN["多视角图像 + 语言指令 + 带噪 response tokens<br/>(统一 token 空间)"] --> BASE["Qwen3-VL 架构<br/>视觉编码器 + 跨模态 adapter + decoder-only 骨干"]
  BASE --> ATT["块因果注意力<br/>块内双向并行 / 块间因果"]
  P1["(可选) 多任务 AR 预训练<br/>next-token, 5 epochs"] --> S1["阶段 I 渐进块适配<br/>B: 1→4→8→16→32, 逐级初始化"]
  S1 --> S2["阶段 II 块级蒸馏<br/>小块扩散教师 → 大块学生 (JSD)<br/>4→8→16→32"]
  S2 --> S3["阶段 III 跨尺度整模蒸馏 (非必需)<br/>8B B=32 扩散教师 → 2B 学生 (JSD)"]
  S3 --> M["WAM-Diff2 (2B, B=32)"]
  M --> DEC["并行 remasking 解码<br/>全 mask 起步, 保留高置信 token, 其余重 mask"]
  DEC --> OPT["FlashInfer 注意力核 + CUDA Graph"]
  DEC --> OUT["理解 / 感知 / 规划输出<br/>(文本、2D 框、未来 waypoint)"]
  ATT -.-> S1
```

图依据：论文 §3.2–§3.3 / Fig. 2（阶段 I–III 与 Phase 1–3 训练流程、系统级推理优化）。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2608.01035](https://arxiv.org/abs/2608.01035) |
| **开源** | **待核实** |
| **文内评测** | NAVSIM、Bench2Drive、LingoQA、DriveBench、COCO |

## 源码运行时序图

**不适用**（截至入库日未提供可运行官方代码入口，或仓库尚未公开）。


## 实验与评测

**原文核对：** v4 报告 22.7→1.5 ms/token 的解码路径，并同时报告 NAVSIM v1 的 87.44 PDMS；二者口径既非完整轨迹规划延迟，也非公共道路测试。

- **文内口径：** NAVSIM、Bench2Drive、LingoQA、DriveBench、COCO
- **读法：** [公众号策展](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md) 只作发现线索；量化结论以本页所列的原文版本与试验设置为准。

## 与其他工作对比

> 下表只做**定位对照**：本页与下列同批各页均为 [公众号策展](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md) 的索引级摘要，未逐条核对原文实验表，彼此**不共享同一评测协议**，不可据此横比数字。

| 对照 | 差异读法 |
|------|----------|
| [JEPA-WAM](./paper-jepa-wam.md) | 同批「世界模型」段，改的位置不同：本文把自回归预训练**蒸馏成离散扩散**、靠并行解码减轻暴露偏差，JEPA-WAM 换的是预测所在的**表征空间**（V-JEPA 潜空间）。一个改解码，一个改表征 |
| [World Tokens](./paper-world-tokens-inference-trimmed-wam.md) | 同批同为降低世界模型的部署代价，手段不同：World Tokens 训练期加世界监督、推理期**裁掉生成分支**；本文保留生成但换成可并行的离散扩散。一个是不生成，一个是生成得更快 |
| [Depth-Wise Probing Driving VLA](./paper-depth-wise-probing-driving-vla.md) / [CMU-Drive / V2V-VLA](./paper-cmu-drive-v2v-vla.md) | 同批三条智驾 VLA 的不同取舍：本文改解码范式，Depth-Wise 剪层，CMU-Drive 加协同与通信头。选型先确认瓶颈落在暴露偏差、时延还是多车信息缺失 |
| [Diffusion Policy](../methods/diffusion-policy.md) / [Generative World Models](../methods/generative-world-models.md) | 前者给扩散式动作生成的机制背景，后者给「生成未来 → 驱动动作」一族的谱系；本文的特别之处是**离散**扩散且**由 AR 蒸馏而来**，不是从头训一个扩散头——分块 / 跨尺度整模蒸馏是这条路径的工程主体 |

## 结论

**WAM-Diff2 适合作为本期「世界模型」路线的快速索引页。**

1. 核心贡献：层次 AR→扩散蒸馏的高效智驾 VLA：分块适配/蒸馏/跨尺度整模蒸馏，将自回归预训练转为离散扩散 VLA，并行解码减轻暴露偏差。
2. 开源结论：**待核实** — 以项目页/仓库实际链接为准。
3. 横向对照见 [技术地图](../overview/vla-weekly-trends-2026-08-10-part1-technology-map.md)，避免与同 arXiv 重复造页。

## 工程实践

做选型时把块大小、去噪步数和推理后端固定，分别对齐输出任务的量测；端到端预算应另纳入输入预填充和后处理。

## 局限与风险

离散动作 token 可能有量化误差；语义能力受训练教师约束。公开数据基准不能推出真实驾驶安全结论。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [一周 VLA 趋势技术地图](../overview/vla-weekly-trends-2026-08-10-part1-technology-map.md)
- [Generative World Models](../methods/generative-world-models.md)

## 参考来源

- [wechat_duomo_vla_weekly_trends_2026-08-10_part1.md](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md)
- [arXiv:2608.01035](https://arxiv.org/abs/2608.01035)
- [arXiv PDF](https://arxiv.org/pdf/2608.01035)：已通读方法部分（实验与附录以略读为准）：摘要、Fig. 1–2、§3.1 预备、§3.2 AR-to-Diffusion 转换、§3.3 架构与训练、§4.1 实验设置

## 推荐继续阅读

- [VLA 方法页](../methods/vla.md)
- [arXiv PDF](https://arxiv.org/pdf/2608.01035)

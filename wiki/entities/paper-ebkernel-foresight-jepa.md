---
type: entity
project_id: ebkernel-foresight-jepa
arxiv: "2612.24257"
tags: [paper, jepa, vla, manipulation, ebkernel]
status: complete
updated: 2026-12-25
summary: "Foresight-JEPA 在 π0.5 goal-free 前缀后增加16个因果前瞻 query，训练预测冻结 V-JEPA 2-AC 的 t+10 latent，推理无目标图且保留 query；24项 RoboMemArena 仿真39.29% 对 Stage-Text 34.12%，接近归一化 RGB-L2 oracle 41.83%。"
original:
  - ../../sources/papers/ebkernel_foresight_jepa_arxiv_2612_24257.md
sources:
  - ../../sources/papers/ebkernel_foresight_jepa_arxiv_2612_24257.md
related:
  - ../methods/vla.md
  - ../methods/agentic-manipulation-policies.md
  - ../concepts/world-action-models.md
  - ./ebkernel-cog-wm.md
---

# Foresight-JEPA：不靠目标图像的传感运动前瞻

## 一句话定义

在 π0.5 视觉与阶段文本前缀后插入16个前瞻查询，训练监督短时未来表征，部署删去 teacher 和预测解码器但保留查询，直接生成动作，无需在线目标图片。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| JEPA | Joint-Embedding Predictive Architecture | 在嵌入空间预测 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| TSR | Terminal Success Rate | 最终任务成功率 |
| CSR | Stage completion（论文指标） | 阶段完成比例指标 |
| BOS | Beginning of Sequence | 文本开头标记 |

## 为什么重要

不同阶段可能视觉相近却动作相反，例如同一抽屉开合；当前 stage 文本消除部分感知混叠，短时动力学预测学习后果。比较目标图方法还要消除 token 尺度差。

| 条目 | 内容 |
| --- | --- |
| 机构 | 具脑磐石（EBKernel Technologies） |
| 原文 | [arXiv 2612.24257v1](https://arxiv.org/abs/2612.24257v1)，2026-12-15 |
| 证据 | RoboMemArena 24任务仿真配对评估 |
| 开源 | 未找到该方法公开实现/权重 |

## 核心原理

```mermaid
flowchart LR
 A["主相机和腕 RGB + task / stage text"] --> B["PaliGemma 968 slots"]
 B --> C["16 前瞻查询（读 B 与自身）"]
 C --> D["Action expert（B + F + A）"]
 D --> E["10×7 动作块（padding 32）"]
 C --> F["训练专用 2 层 decoder"]
 G["t+10 双相机真实未来"] --> H["冻结 V-JEPA 2-AC latent"]
 H --> I["Cosine loss stop-grad"]
 F --> I
 I -.-> C
```

输入 current main/wrist RGB 224×224、全局任务和基准**提供的当前 stage**，双 SentencePiece span（唯一 BOS、200 token内无截断）。goal-free 指没有目标图与查找表，非自主选阶段。16×2048 F 经 block-causal mask B→F→A；F 不读未来或动作。训练专用2层decoder宽1024，含每视图48mask tokens与view embeddings，监督冻结 V-JEPA 2-AC ViT-g/16 t+10 的2×64×1408 latent，stop-gradient cosine loss权重0.1。2,400示范、2,062,275 action windows（预测有效1,998,575），seed42、batch128、30k updates。部署仅新增1个query leaf/32,768参数而无38-leaf decoder与teacher，10×7动作块 pad32。

## RoboMemArena 评测与目标条件对比

| 方法 | 目标图 | TSR / CSR | 配对 N |
| --- | --- | --- | ---: |
| Pure | 否 | 18.75 / 31.87% | 480 |
| Stage-Text | 否 | 34.12 / 60.38% | 2400 |
| Foresight-SigLIP | 否 | 34.96 / 59.84% | 2400 |
| Foresight-JEPA | 否 | 39.29 / 63.96% | 2400 |
| Raw RGB | 是 | 32.25 / 57.33% | 2400 |
| RGB-L2 | 是 | 41.83 / 64.88% | 2400 |
| Pooled | 是 | 42.04 / 65.56% | 2400 |
| Full | 是 | 42.88 / 66.48% | 2400 |

24任务×100 reset seeds；943/2400对819/2400，+5.17pp，within-task paired reset bootstrap CI [+3.25,+7.08]、17/2/5 win/tie/loss；同设备1440 pairs +7.71pp，与静态 SigLIP +4.33pp。距 RGB-L2 −2.54pp，同设备1679 pairs −2.15pp[-4.59,+0.28]。39.29/41.83≈93.9%是相对 oracle 水平，非任务成功率。Raw RGB token中位 norm197.92 对 L2~1.06，仅归一化就+9.58pp；Full额外+1.04pp区间跨零，不能归因于视觉重建。

## 工程实践

单 GPU无争用50次/5热身，中位54.44ms/p95 55.60ms（18.37 replan chunks/s）；RGB-L2 61.13ms且stage变化需要额外73.57ms编码，10.9%是重规划耗时降低，非电机频率。倒水、转移动作内化可能更有效；需要精细实例位置布局的抽屉任务仍依赖记忆。

## 源码运行时序图

**不适用**：未取得公开训练/部署代码或权重，以上是论文架构非源码追踪。

## 局限与风险

仅 seed42 一次训练checkpoint，跨设备同checkpoint重跑12.7–18.3% terminal outcomes翻转。2136/2400 task/reset ID与演示采集 ID数值重叠；264非重叠样本9任务，Foresight-JEPA 28.03%、静态SigLIP 33.33%，不能声称全域动力学优于静态。无真机及自主stage管理/新episodic memory评估。

## 结论

- 无在线图片能保留大多数校准 oracle 性能，但实际任务SR仍为39.29%。
- 先校验特征尺度、目标可见性、查询数量及设备，避免将尺度因素归因于新模块。
- 后续应补多训练种子、同query无预测监督对照、采集ID隔离、实时自主阶段选择和真机实验。

## 关联页面

- [视觉语言动作模型](../methods/vla.md)
- [具身 Agent 操作策略](../methods/agentic-manipulation-policies.md)
- [世界动作模型](../concepts/world-action-models.md)
- [Cog-WM 路线](ebkernel-cog-wm.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [Foresight-JEPA 原文](https://arxiv.org/pdf/2612.24257v1)
- [RoboMemArena](https://arxiv.org/abs/2605.10921)

## 参考来源

- [论文原文归档](../../sources/papers/ebkernel_foresight_jepa_arxiv_2612_24257.md)

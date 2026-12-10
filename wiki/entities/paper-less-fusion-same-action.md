---
type: entity
project_id: less-fusion-same-action
tags: [paper, vla, transformer, efficient-inference]
status: complete
updated: 2026-12-10
arxiv: "2611.37247"
summary: "下游适配时保留浅层跨专家注意力，探索机器人策略能否以更少融合维持近似性能。"
original: ../../sources/papers/less_fusion_same_action_arxiv_2611_37247.md
sources:
  - ../../sources/papers/less_fusion_same_action_arxiv_2611_37247.md
related:
  - ../methods/action-chunking.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ./paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md
---

# 减少跨专家融合仍能保持动作性能 | Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models

## 一句话定义

下游适配时保留浅层跨专家注意力，探索机器人策略能否以更少融合维持近似性能。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MoT | Mixture of Transformers | 不同条件或动作专家沿深度交互 |
| KV | Key Value | 注意力使用的键值缓存 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |

## 为什么重要

从稠密检查点继续微调固定稀疏掩码；前半融合在上半层切断相应跨专家连接。独立条件分支可裁去未参与动作的层；LingBot-VA 共享层不能裁去，改为让上层不访问跨段历史 KV。

## 核心机制与流程

```mermaid
flowchart LR
    A["稠密策略检查点"]
    B["固定稀疏掩码继续微调"]
    C["裁条件栈或裁历史缓存"]
    D["同条件行为与部署对比"]
    A --> B --> C --> D
```

## 工程实践

先同时保留稠密基线和随机掩码对照；锁定输入、历史长度、动作段设定、编译模式和硬件，对照成功率、峰值显存及端到端每段时延。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

在同一 L40S 的表 6，π0.5 每段中位耗时 338.4 → 260.1 ms；LingBot-VA 为 7,344 → 5,187 ms、历史 KV 6.72 → 3.36 GiB。八组仿真设置的成功率变化为 −3.35 到 +1.36 个百分点；五项真机对比中部分任务下降。

## 与其他工作对比

[对照：LingBot-VA](paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md)。LingBot-VA 是被改造的被测模型；此处历史 KV 存储减半，不代表共享骨干参数减少。独立条件专家的参数节省不可照搬到共享骨干。

## 结论

先减少跨专家交互，再把不再参与动作生成的计算或缓存移出部署；不能省去针对稀疏结构的适配和重新评估。

## 局限与风险

稀疏模型经过继续微调，不支持把同样的掩码直接套上任意预训练模型。激进缩短融合深度会降性能；未核验本文可运行实现。

## 关联页面

- [动作分块](../methods/action-chunking.md)
- [视觉语言动作模型](../methods/vla.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [原文与核对归档](../../sources/papers/less_fusion_same_action_arxiv_2611_37247.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.37247v1) · [PDF](https://arxiv.org/pdf/2611.37247v1) · [原文 HTML](https://arxiv.org/html/2611.37247v1)

## 推荐继续阅读

- [LingBot-VA](paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md)

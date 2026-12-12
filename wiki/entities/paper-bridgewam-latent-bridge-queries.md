---
type: entity
project_id: bridgewam-latent-bridge-queries
tags:
  - paper
  - wam
  - video-expert
  - action-expert
  - latent-queries
status: complete
updated: 2026-10-14
arxiv: "2610.14746"
code: https://github.com/jxfang04/BridgeWAM-code
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../overview/embodied-station-2026-10-14-41-papers-technology-map.md
original: ../../sources/papers/bridgewam_latent_bridge_queries_arxiv_2610_14746.md
sources:
  - ../../sources/papers/bridgewam_latent_bridge_queries_arxiv_2610_14746.md
  - ../../sources/repos/bridgewam_latent_bridge_queries.md
  - ../../sources/blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md
summary: "BridgeWAM（arXiv:2610.14746）：用潜在桥接查询汇聚视觉、语言与本体信息，动作专家按需读取，避免视频与动作专家逐层密集耦合。"
---

# BridgeWAM（arXiv:2610.14746）

**BridgeWAM**（*BridgeWAM: Bridging Video and Action Experts via Latent Bridge Queries*，[arXiv:2610.14746](https://arxiv.org/abs/2610.14746)，[代码](https://github.com/jxfang04/BridgeWAM-code)）来自 [具身智能小站 2026-10-14 盘点](../../sources/blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md)，属「世界模型与记忆」组。

## 一句话定义

**用潜在桥接查询汇聚视觉、语言与本体信息，动作专家按需读取，避免视频与动作专家逐层密集耦合。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界动作模型 |
| LBQ | Latent Bridge Query | 潜在桥接查询 |
| MoE | Mixture of Experts | 专家混合 |

## 为什么重要

- 视频专家与动作专家密集耦合代价高；只传递动作所需信息更省。
- 开源结论：**已开源**（步骤 2.5，2026-10-14）。仓库可达。
- 同期同组工作见 [流式动作块与世界模型记忆：具身智能小站 10-14 期 41 篇阅读坐标](../overview/embodied-station-2026-10-14-41-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.14746](https://arxiv.org/abs/2610.14746) |
| **开源** | **已开源** |
| **要点** | latent bridge queries；含泛化与延迟分析。轻量动作头不代表整体轻量。 |
| **文内指标** | 以原文为准。 |

## 源码运行时序图

固定公开提交 [`63a9af57`](https://github.com/jxfang04/BridgeWAM-code/blob/63a9af57d2bcf8b377403a5f14527b4c54a307e6/experiments/libero/eval_libero_single.py)。本图只对齐公开 LIBERO 单进程模拟入口：默认动作请求走 infer_action，显式打开视觉诊断时改走 infer_joint；诊断路径不是部署默认测时路径。

```mermaid
sequenceDiagram
  participant E as LIBERO 单进程评测器
  participant P as 观察预处理与统计
  participant M as BridgeWAM
  participant S as LIBERO 模拟环境
  E->>M: 实例化配置并加载检查点
  loop 动作队列不足时
    E->>P: RGB 与本体状态转为模型输入
    P-->>E: 条件张量
    alt 开启未来视频诊断
      E->>M: infer_joint
      M-->>E: 动作及未来画面
    else 默认动作
      E->>M: infer_action
      M-->>E: 动作块
    end
    E->>E: 逆归一化并修正夹爪约定
    E->>S: 执行重规划窗口内的动作
  end
```

## 实验与评测

表 4 中 BridgeWAM 的 LIBERO／零样本 LIBERO-Plus 为 98.25%／72.24%，冻结视频 DiT 变体为 85.50%／25.48%；表 5 中 24 个 LBQ 对照为 97.50%／72.63%，64 个为 97.80%／62.98%，说明桥接 token 并非越多越好。

- 以原文为准。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [流式动作块与世界模型记忆：具身智能小站 10-14 期 41 篇阅读坐标](../overview/embodied-station-2026-10-14-41-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**WAM 的视频–动作接口应窄而可控：桥接查询是一种可行的信息瓶颈。**

1. 开源边界：**已开源** — 仓库可达。
2. 核心机制：latent bridge queries；含泛化与延迟分析。轻量动作头不代表整体轻量。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

若复现实验先固定动作去噪 10 步、扰动子类及归并方式，再测试桥接查询数量与动作头深度；训练中的可微视觉—动作适配不能用单纯冻结视频网络来替代。

## 局限与风险

作者报告复杂长时真机任务拟合困难，且保留 Fast-WAM 底层的一些不稳定性；零样本 LIBERO-Plus 指在扰动模拟基准上评测，不是跨真机任务证明。

## 关联页面

- [world-action-models](../concepts/world-action-models.md)
- [generative-world-models](../methods/generative-world-models.md)
- [vla](../methods/vla.md)
- [embodied-station-2026-10-14-41-papers-technology-map](../overview/embodied-station-2026-10-14-41-papers-technology-map.md)

## 参考来源

- [bridgewam_latent_bridge_queries_arxiv_2610_14746.md](../../sources/papers/bridgewam_latent_bridge_queries_arxiv_2610_14746.md)
- [wechat_embodied_station_41_papers_streamingwam_2026-10-14.md](../../sources/blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md)
- [arXiv:2610.14746](https://arxiv.org/abs/2610.14746)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.14746)
- [https://github.com/jxfang04/BridgeWAM-code](https://github.com/jxfang04/BridgeWAM-code)

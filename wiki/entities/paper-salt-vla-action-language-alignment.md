---
type: entity
tags:
  - paper
  - vla
  - representation
  - language-alignment
  - cmu
status: complete
updated: 2027-01-02
arxiv: "2608.10484"
related:
  - ../methods/vla.md
  - ../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md
original: ../../sources/papers/last500-20261212-569.md
sources:
  - ../../sources/papers/last500-20261212-569.md
  - ../../sources/papers/salt-vla-action-language-alignment_arxiv_2608_10484.md
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md
summary: "SALT（arXiv:2608.10484）：动作编码需同时可重建轨迹且让 VLM 猜回语言指令，避免 L1/L2 把语义不同但数值相近的动作混为一谈。"
authors:
  - "Li Wenjie"
  - "Yash Jangir"
  - "Ignacy Stepka"
  - "Yash Agarwal"
  - "Marion Kipsang"
  - "Yonatan Bisk"
---

# SALT（arXiv:2608.10484）

**SALT**（*Lost in Reconstruction: Aligning Action Representations with Language in Vision-Language-Action Models*，[arXiv:2608.10484](https://arxiv.org/abs/2608.10484)）收录于 [多模空间 · 一周 VLA 研究趋势简析（2026.08.10–08.16）第二篇](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md) **架构模块** 段。

> 署名核对（2027-01-02）：[arXiv:2608.10484v1 作者元数据](https://arxiv.org/abs/2608.10484v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**动作编码需同时可重建轨迹且让 VLM 猜回语言指令，避免 L1/L2 把语义不同但数值相近的动作混为一谈。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言多模态模型 |
| RL | Reinforcement Learning | 强化学习 |
| CoT | Chain-of-Thought | 链式推理 |

## 为什么重要

- 重建损失不等于语义对齐；SALT 显式绑动作方式与语言。
- 策展机构：卡内基梅隆大学（美）
- 开源结论：**待核实**（步骤 2.5，2026-10-01）。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["动作轨迹"]
    N1["动作编码"]
    N2["轨迹重建目标"]
    N3["语言指令"]
    N4["VLM 指令恢复目标"]
    N5["联合语义对齐"]
    N6["动作表示"]
    N0 --> N1
    N1 --> N2
    N1 --> N4
    N3 --> N4
    N2 --> N5
    N4 --> N5
    N5 --> N6
```

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2608.10484](https://arxiv.org/abs/2608.10484) |
| **开源** | **待核实** |
| **文内评测** | SimplerEnv WidowX |

## 源码运行时序图

**不适用**（截至入库日未提供可运行官方代码入口，或仓库尚无可辨识训练/推理入口）。

## 实验与评测

- **文内口径：** SimplerEnv WidowX
- **读法：** 本页为 [公众号策展](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md) 摘要；逐项指标以 **原文 PDF** 为准。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [第二篇技术地图](../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md) | 同批 15 篇横向索引；本文属 **架构模块** |
| [VLA 方法页](../methods/vla.md) | 单篇机制细节以原文为准 |

## 结论

**SALT 适合作为本期「架构模块」路线的快速索引页。**

1. 核心贡献：动作编码需同时可重建轨迹且让 VLM 猜回语言指令，避免 L1/L2 把语义不同但数值相近的动作混为一谈。
2. 开源结论：**待核实** — 以项目页/仓库实际链接为准。
3. 横向对照见 [第二篇技术地图](../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md)。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [一周 VLA 趋势技术地图（第二篇）](../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md)

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-569.md)

- [wechat_duomo_vla_weekly_trends_2026-08-10_part2.md](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md)
- [arXiv:2608.10484](https://arxiv.org/abs/2608.10484)

## 推荐继续阅读

- [VLA 方法页](../methods/vla.md)
- [arXiv PDF](https://arxiv.org/pdf/2608.10484)


## 原文边界核对

表 1 研究语言目标和运动动态的探针，表 2 为 SimplerEnv 的 WidowX 策略回合结果。

动作表示探针作为代理指标，不可将其直接当闭环到达率，且该部分不是实机。

## 工程实践

动作表示探针作为代理指标，不可将其直接当闭环到达率，且该部分不是实机。


## 局限与风险

动作表示探针作为代理指标，不可将其直接当闭环到达率，且该部分不是实机。

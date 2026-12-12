---
type: entity
tags:
  - paper
  - vla
  - autonomous-driving
  - cot
status: complete
updated: 2026-10-03
arxiv: "2608.10976"
related:
  - ../methods/vla.md
  - ../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md
sources:
  - ../../sources/papers/xcot-vla-driving_arxiv_2608_10976.md
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md
summary: "XCoT-VLA（arXiv:2608.10976）：智驾 VLA 用少量可执行内部行动提示替代冗长 CoT 文本，再交给轨迹生成模块，兼顾推理开销与实时规划。"
original:
  - ../../sources/papers/last500-20261212-rank-699.md
---

# XCoT-VLA（arXiv:2608.10976）

**XCoT-VLA**（*XCoT-VLA: Executable Chain-of-Thought for Vision-Language-Action Driving*，[arXiv:2608.10976](https://arxiv.org/abs/2608.10976)）收录于 [多模空间 · 一周 VLA 研究趋势简析（2026.08.10–08.16）第二篇](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md) **架构模块/智驾** 段。

## 一句话定义

**智驾 VLA 用少量可执行内部行动提示替代冗长 CoT 文本，再交给轨迹生成模块，兼顾推理开销与实时规划。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言多模态模型 |
| RL | Reinforcement Learning | 强化学习 |
| CoT | Chain-of-Thought | 链式推理 |

## 工程实践

推理压缩和轨迹表现不等价于整车安全或无监督上路证据。

## 局限与风险

推理压缩和轨迹表现不等价于整车安全或无监督上路证据。

## 为什么重要

- 长 CoT 拖慢车辆决策；XCoT 保留判断过程并降低输出成本。
- 策展机构：小鹏汽车
- 开源结论：**待核实**（步骤 2.5，2026-10-01）。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["驾驶视觉与语言"]
    N1["内部可执行行动提示"]
    N2["轨迹生成模块"]
    N3["驾驶规划"]
    N4["推理开销评测"]
    N5["规划行为评测"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N1 --> N4
    N3 --> N5
```

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2608.10976](https://arxiv.org/abs/2608.10976) |
| **开源** | **待核实** |
| **文内评测** | 换道等智驾规划场景（文内） |

## 源码运行时序图

**不适用**（截至入库日未提供可运行官方代码入口，或仓库尚无可辨识训练/推理入口）。

## 实验与评测

- **文内口径：** 换道等智驾规划场景（文内）
- **读法：** 本页为 [公众号策展](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md) 摘要；逐项指标以 **原文 PDF** 为准。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [第二篇技术地图](../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md) | 同批 15 篇横向索引；本文属 **架构模块/智驾** |
| [VLA 方法页](../methods/vla.md) | 单篇机制细节以原文为准 |

## 结论

**XCoT-VLA 适合作为本期「架构模块/智驾」路线的快速索引页。**

1. 核心贡献：智驾 VLA 用少量可执行内部行动提示替代冗长 CoT 文本，再交给轨迹生成模块，兼顾推理开销与实时规划。
2. 开源结论：**待核实** — 以项目页/仓库实际链接为准。
3. 横向对照见 [第二篇技术地图](../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md)。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [一周 VLA 趋势技术地图（第二篇）](../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md)

## 参考来源

- [wechat_duomo_vla_weekly_trends_2026-08-10_part2.md](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md)
- [arXiv:2608.10976](https://arxiv.org/abs/2608.10976)

## 推荐继续阅读

- [VLA 方法页](../methods/vla.md)
- [arXiv PDF](https://arxiv.org/pdf/2608.10976)


## 一手证据核对：表 2–3、推理接口实验；全文 v1

XCoT 用 2–6 个 token 的执行相关接口替代长文本解释，对照变体列出不同监督及使用方式。

推理压缩和轨迹表现不等价于整车安全或无监督上路证据。

- [原文核对归档](../../sources/papers/last500-20261212-rank-699.md)。

---
type: entity
tags:
  - paper
  - vla
  - long-horizon
  - llm-planner
status: complete
updated: 2027-01-02
arxiv: "2608.16889"
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/vla-weekly-trends-2026-08-17-part1-technology-map.md
sources:
  - ../../sources/papers/baton_long_horizon_manipulation_arxiv_2608_16889.md
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-17_part1.md
summary: "BATON（arXiv:2608.16889）：冻结 VLA + LLM 规划 + 子任务探索与 transition-aware 记忆。"
original: ../../sources/papers/baton_long_horizon_manipulation_arxiv_2608_16889.md
authors:
  - "Bingxin Xu"
  - "Yuzhang Shang"
  - "Emilio Ferrara"
---

# BATON

**Don't Drop the BATON: Long-Horizon Robot Manipulation via Agentic Subtask Exploration and Transition-aware Memory**（arXiv:[2608.16889](https://arxiv.org/abs/2608.16889)）— **南加州大学（USC）、中佛罗里达大学（UCF）**。多模空间 [2026.08.17–08.23 周报](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-17_part1.md) 策展条目；细节以 arXiv 为准。

> 署名核对（2027-01-02）：[arXiv:2608.16889v3 作者元数据](https://arxiv.org/abs/2608.16889v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

冻结 VLA + LLM 规划 + 子任务探索与 transition-aware 记忆。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| RL | Reinforcement Learning | 强化学习后训练或微调 |
| TTA | Test-Time Augmentation / Adaptation | 测试时增强或适配 |
| SR | Success Rate | 任务成功率 |
| LIBERO | LIBERO Benchmark | 常见操作仿真基准套件 |

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["长程任务"]
    N1["LLM 子任务规划"]
    N2["子任务探索"]
    N3["冻结 VLA 执行"]
    N4["转移结果"]
    N5["transition-aware 记忆"]
    N6["后续子任务"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N1
    N4 --> N6
    N6 --> N2
```

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 南加州大学（USC）、中佛罗里达大学（UCF） |
| **评测** | RoboMemArena |
| **开源** | 待核实（截至 2026-09-29） |

## 为什么重要

- 纳入 [一周 VLA 趋势（2026.08.17 第一篇）](../overview/vla-weekly-trends-2026-08-17-part1-technology-map.md) 横切面索引。
- 与 [VLA](../methods/vla.md) 方法页及同周其他 **16/16 独立 canonical 节点** 交叉对照。

## 评测与指标

- **基准：** 长程记忆操作基准 **RoboMemArena**；VLA 冻结、**不更新任何参数**（agent + 记忆层做适配）。
- **主结果：** 相对此前 SoTA（论文发表时的对照方法），**任务成功率 +11.6%**、**累计（逐阶段）成功率 +14.9%**（数值摘自 arXiv 摘要，完整表格与基线设定以原文为准）。
- **机制指标：** 探索成本由整任务的 ~T^K 降为逐子任务的 ~T·K，且每次失败可归因到单一阶段——这是方法主张，读实验时重点看各阶段失败归因是否成立。

## 与其他工作对比

| 维度 | BATON | 对照 |
|------|-------|------|
| 记忆载体 | 语言记忆 + **transition-aware**（调用 / 交接 / 前瞻三类转移） | [HyMeS](./paper-hymes-hybrid-memory-manipulation.md)：coding agent 管高层记忆规则，VLA 学低层技能 |
| 是否训练 | 不更新参数，测试时逐子任务探索 | [SimpleMemVLA](./paper-simplememvla.md)：把历史视频直接喂进 VLA 训练，无专用记忆模块 |
| 长程分解 | agent 规划 + 解析原语走自由空间，VLA 只做接触段 | [τ₀-VLA](./paper-tau0-vla.md)：记忆增强高层子任务策略 + 世界模型引导 beam search |

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 结论

**BATON 在本库中作为 arXiv:2608.16889 的 canonical 详情节点；部署与复现前请对照原文 PDF/HTML 与作者发布资源。**

1. **canonical 唯一性** — 全库仅此一页绑定 arXiv:2608.16889。
2. **读法** — 先读公众号策展摘要，再读 arXiv 方法与实验节。
3. **开源** — 待核实（截至 2026-09-29）。
4. **安全/评测类**（若适用）— 勿把任务成功率等同于安全或授权跟随。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [VLA](../methods/vla.md)
- [Manipulation](../tasks/manipulation.md)
- [一周 VLA 趋势地图（2026.08.17）](../overview/vla-weekly-trends-2026-08-17-part1-technology-map.md)

## 参考来源

- [baton_long_horizon_manipulation_arxiv_2608_16889.md](../../sources/papers/baton_long_horizon_manipulation_arxiv_2608_16889.md)
- [多模空间周报归档](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-17_part1.md)
- arXiv：<https://arxiv.org/abs/2608.16889>

## 推荐继续阅读

- [arXiv 摘要页](https://arxiv.org/abs/2608.16889)

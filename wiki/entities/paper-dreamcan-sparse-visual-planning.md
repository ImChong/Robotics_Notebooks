---
type: entity
project_id: dreamcan-sparse-visual-planning
tags: [paper, robot-manipulation, long-horizon-planning, video-model]
status: complete
updated: 2026-12-12
arxiv: "2610.24981"
project: "https://dreamcan.github.io"
related:
  - ../entities/paper-hint-robot-manipulation.md
  - ../entities/unifolm-world-model-action.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-211.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-211.md
  - ../../sources/papers/dreamcan_arxiv_2610_24981.md
  - ../../sources/sites/dreamcan.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
summary: "DreamCan 将预训练视频模型用作长程操作高层规划器，生成稀疏视觉子目标，再由低层视觉运动策略执行；论文报告 LIBERO-Long 成功率为 91.2%。"
---

# DreamCan：长程操作的稀疏视觉规划

## 一句话定义

DreamCan 从预训练视频模型产生稀疏视觉子目标，由低层 visuomotor 策略执行，以把长程操作规划拆成可达的小阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DreamCan | Dream What I Can | 以稀疏视觉规划连接视频模型与机器人执行的分层策略 |
| LIBERO | Lifelong Benchmark for Robot Manipulation | 论文用于评测多任务与长程操作的仿真基准 |
| DP | Dynamic Programming | 从候选子目标中优化选择序列的动态规划 |
| VMP | Visuomotor Policy | 根据视觉输入生成机器人动作的低层策略 |

## 为什么重要

视频模型可以预测看似合理的未来画面，但视觉上合理的轨迹未必可由机器人执行。DreamCan 通过少量、可达的视觉目标约束高层规划，并由专门的低层策略完成动作落地。

## 流程总览

```mermaid
flowchart TD
    V["离线无动作机器人视频 D_vid + 语言指令"] --> R["可达性价值 V_R：goal-conditioned expectile 离线 RL（冻结 RADIO 特征）"]
    V --> U["任务效用 U：RoboMeter + LoRA，或 VLM / SAM 进度估计"]
    R --> DP["动态规划选 K 个子目标：reachability 代价 + 间距先验 - 终点 utility"]
    U --> DP
    DP --> SG["稀疏子目标图像序列 g_1..g_K + 末帧"]
    SG --> FT["LoRA 微调 Wan2.2-TI2V-5B 作为稀疏视觉规划器 P_θ"]
    FT --> PL["推理：观测 o_t + 指令 ℓ 生成子目标 ĝ_1..ĝ_K"]
    PL --> POL["goal-conditioned 低层 flow-matching Transformer 策略 π_φ（0.1B）"]
    POL --> ACT["输出动作块 a_t:t+H-1"]
    ACT --> OBS["新观测，定期重规划（closed-loop）"]
    OBS --> PL
    PL -.-> TTS["test-time search：保留前缀子目标，重生成剩余部分"]
```

图依据：论文 §III-A、§IV-A–E / Fig.1、Fig.3

## 核心原理

从无动作标签的机器人视频估计子目标的可达性和任务效用，再用动态规划选取有用的子目标序列。高层输出稀疏视觉状态而非每一帧动作，低层策略把当前观测与目标转换成具体运动。

## 评测与结果

作者报告 Language-Table 任务的规划结果，以及 LIBERO-Long 上 **91.2%** 成功率；低层策略为 0.1B 参数。论文还展示未见物体组合下的真实双臂折盒、装箱任务。该数字应连同数据、任务和成功判据一起引用。

## 与其他工作对比

论文比较语言规划器、稠密视频规划和均匀间隔子目标规划。其主要区别是按可达性和任务效用选择子目标，而不是固定密度生成未来帧。论文摘要报告整体优于这些对照，但完整复现仍需核对实验设置。

## 工程实践与开源状态

| 项目 | 现状 |
|------|------|
| 规划器 | 预训练视频模型适配为高层稀疏子目标生成器 |
| 子目标 | 依据可达性与任务效用动态规划选择 |
| 执行器 | 0.1B 参数视觉运动低层策略 |
| 代码 | arXiv 页面未列代码仓库；项目页可达性与源码入口待复核 |

### 源码运行时序图

**不适用：** 当前没有核验到官方代码仓库或可运行入口，待项目页可访问后补充。

## 局限与风险

- 高层目标视觉可达并不保证低层策略在新场景中能可靠到达。
- 动态规划的可达性和任务效用估计质量会影响子目标链。
- 91.2% 是特定 LIBERO-Long 设置的结果，不应外推为一般真实机器人成功率。
- 项目页代码状态仍待核查，本文档依据 arXiv 摘要整理。

## 结论

**DreamCan 的关键取舍是用更少但更可达的视觉子目标，替代难执行的稠密视频轨迹规划。**

- 优先关注子目标可达性与任务效用如何估计，这是高层规划的核心。
- 91.2% 仅对应论文的 LIBERO-Long 评测口径。
- 真实双臂任务展示了应用潜力，但摘要未给出足够细节来评估跨任务泛化范围。
- 未核实源码前，不应将论文指标视作开箱可复现性能。

### 原文核对：证据与适用边界

表 I 用 LT 与 LIBERO-Long 的图像生成指标评视觉计划；后续执行结果另测。

像素保真不是可执行或实际成功的充分条件。

## 关联页面

- [Generative World Models (生成式世界模型)](../methods/generative-world-models.md) — 视频模型提供稀疏视觉子目标，需区分可达性/效用估计与低层动作执行。
- [Manipulation](../tasks/manipulation.md) — 长程操作评价应检查子目标达成与完整任务成功，不能仅以生成帧质量验收。

- [HINT 长程操作](../entities/paper-hint-robot-manipulation.md) — 通过语义子任务和跟踪维持长程意图
- [UnifoLM 世界模型动作](../entities/unifolm-world-model-action.md) — 世界模型与动作策略的结合路线

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-211.md)

- [DreamCan 论文摘录](../../sources/papers/dreamcan_arxiv_2610_24981.md)
- [DreamCan 项目页归档](../../sources/sites/dreamcan.md)
- [arXiv PDF](https://arxiv.org/pdf/2610.24981)：已通读方法部分（实验与附录以略读为准）：摘要、§I–§IV（分层架构、可达性与任务效用、动态规划子目标选择、视频模型微调、低层策略）；§V 实验设定与结果仅浏览

## 推荐继续阅读

- [DreamCan arXiv 页面](https://arxiv.org/abs/2610.24981)
- [DreamCan 项目页](https://dreamcan.github.io)

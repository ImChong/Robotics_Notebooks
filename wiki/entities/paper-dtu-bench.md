---
type: entity
project_id: dtu-bench
tags: [paper, benchmark, evaluation, vla, manipulation, csiro, monash]
status: complete
updated: 2026-12-10
arxiv: "2611.34538"
project: "https://dtu-bench.github.io/"
summary: "DTU-Bench 在 LIBERO 上用 40 个场景评估 VLA 中途改指令，区分新任务本身的能力、保持旧进度、短期达标、最终状态及干预副作用。"
original: ../../sources/papers/dtu-bench_arxiv_2611_34538.md
sources:
  - ../../sources/papers/dtu-bench_arxiv_2611_34538.md
  - ../../sources/sites/dtu-bench-project.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/loco-manipulation.md
  - ./libero-benchmark.md
  - ./paper-libero-vpro.md
  - ../overview/hub-embodied-eval-benchmark.md
---

# DTU-Bench：机器人操作中途改指令 / Dynamic Task Update Benchmark: Evaluating Runtime Task Adaptation in Robotic Manipulation

## 一句话定义

在机械臂从原指令出发、场景已产生部分进度后，换一条指令却不重置物理状态，检验策略是否及时转向并保持新目标，同时检查不必要的物体移动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DTU | Dynamic Task Update | 执行中修改任务而不是重新开局 |
| VLA | Vision-Language-Action | 根据视觉和语言输出动作的被测策略 |
| LIBERO | Lifelong Robot Learning Benchmark | 提供原始任务与官方初始状态的仿真套件 |
| CI | Confidence Interval | 统计不确定区间，论文按任务内初始状态成对重采样 |

## 为什么重要

固定指令高分不等于能放下已经抓住的旧物体。换目的地时，已有抓取可能仍有用；换物体时，同一抓取会妨碍改任务。评测要区分“本来就不会”“会做但不会切换”和“碰巧完成新目标”。

## 核心机制

- 取 LIBERO-Spatial / Object / GOAL / Long 的 40 个任务，分别成对定义原目标与新目标。修订覆盖对象身份、空间指称、目的地、放置关系、终态、子目标替换和组合目标。
- 每个任务以同一组 50 个官方状态做两个起点对照，再做早、中、晚三种运行时更新；阶段按接近、抓稳、搬运等事件确定，不按固定帧数。达到事件时替换语言输入，清空旧动作块未执行部分，保留机器人和物体状态；未到事件则标为未递送。标准后续窗口 300 个动作，少数诊断扩至 600。
- 按步检查新目标谓词：Ever 是至少一次，Held-10 是连续满足 10 个观测，Final 是末步满足。将同一中间状态复制为保持旧指令与切换新指令的续跑，有助辨认有无真正的指令依赖行为。

```mermaid
flowchart LR
  A["同一 LIBERO 场景与起始状态"] --> B["原指令从起点"]
  A --> C["新指令从起点"]
  A --> D["原指令执行到事件"]
  D --> E["保留物理状态并丢弃旧动作块剩余动作"]
  E --> F["用新指令继续 300 个动作"]
  B --> G["对照任务能力、切换效果和目标保持"]
  C --> G
  F --> G
  F --> H["选定状态配对复跑并比较原/新目标到达顺序"]
```

## 工程实践

对一条运行时更新，保存指令递送事件、动作块清空事件、第一次接触物体和新旧目标各自的首次达成时刻。报表并列更新递送率、Held-10、Final 和物体异常移动。图 3 的分母包含仿真有效但未递送的试验；不要和只统计已递送试验的分数混用。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Yanran Jiang、Cécile Paris、Dana Kulić、Leimin Tian |
| 机构 | 澳大利亚联邦科学与工业研究组织（CSIRO Technology）、蒙纳士大学（Monash University） |
| 原文 | [arXiv:2611.34538v1](https://arxiv.org/abs/2611.34538)，2026-11-25 |

## 实验与评测

| 结果 | 口径 |
|---|---|
| 论文摘要原物体操作 95.8%，运行时换物体 1.6% | 跨 13 配置；原任务与更新目标不同，不能用差值单独估计切换代价。官网等权 CSV 复算新任务从开局约 22.0%，显示修订任务本身也更难 |
| DM0.5 终态更新 Held-10 64.9%，Final 0.22% | 可能短暂保持抽屉打开后继续关上；不能把连续十步当终态 |
| 同一对象改目的地 vs. 改对象 | π0 和 π0.5 都满足各 10 次目的地续跑；抓稳后改变对象时两者各 0/5，而起点直接执行新目标的对照均成功 |
| 稳定抓取后释放再后撤 | π0.5：1/50→19/50；DM0.5：4/50→24/50（Held-10），两者各 49/50 有失去支撑的下落 |

## 与其他工作对比

[LIBERO](libero-benchmark.md) 的固定指令适合作为起点能力基线。[LIBERO-VPro](paper-libero-vpro.md) 改变执行中的视觉证据，考察原任务能否在感知扰动下保持；DTU-Bench 保留场景但改目标，测试的是转向新要求。按原文 §2，SwitchVLA 和 ReSteer 侧重训练更容易切换的策略，本工作侧重可对不同策略应用的诊断协议。

## 结论

运行时改指令应当和固定任务能力分别验收，且“达成”不等于“及时并安全地改了目标”。

- 为同一新目标同时跑从头执行和中途更新的对照，并显式记录未递送的更新。
- 除末步结果外，记录条件持续时间与新旧目标的先后顺序，防止把偶然重合当成响应。
- 释放与回撤应作为需验证副作用的外部干预，不以成功数上涨替代物体状态和执行安全检查。

## 局限与风险

- 仅评测 LIBERO 仿真，未证明对真实执行、人身安全或任意语言改写的泛化。类别之间的场景及难度不同，应结合受控的同场景诊断。
- 标称每配置 10,000 个试验；仿真报错被排除，各配置有效覆盖见作者结果材料。使用原生推理接口不意味着每个方法的完整规划系统都参与了评测。
- **源码运行时序图：不适用。** 官网提供演示与汇总 CSV，Code 尚不可用，未找到可运行的官方基准评估实现。

## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md) · [具身评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)
- [LIBERO](libero-benchmark.md) · [LIBERO-VPro](paper-libero-vpro.md)
- [视觉语言动作模型](../methods/vla.md)：区分策略在固定观测条件下的动作生成与运行时任务切换。
- [具身评测纵深路线](../../roadmap/depth-embodied-eval.md)

## 参考来源

- [论文归档](../../sources/papers/dtu-bench_arxiv_2611_34538.md)
- [项目与公开结果 CSV 归档](../../sources/sites/dtu-bench-project.md)

## 推荐继续阅读

- [作者项目：任务分类、诊断例子及 F50 结果表](https://dtu-bench.github.io/)

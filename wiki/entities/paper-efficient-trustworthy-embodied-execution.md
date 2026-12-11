---
type: entity
project_id: efficient-trustworthy-embodied-execution
tags: [paper, survey, embodied-ai, runtime, robot-safety, benchmarking]
status: complete
updated: 2026-12-10
project: "https://zhengzihaopku.github.io/Awesome-Embodied-Trustworthy-Execution/"
code: "https://github.com/zhengzihaoPKU/Awesome-Embodied-Trustworthy-Execution"
summary: "以动作段连接模型、运行时、硬件和物理反馈；独立验证来源、计算保真、时效和适用性，在相同保障要求下比较整任务效率。"
original: ../../sources/papers/efficient_trustworthy_embodied_execution_preprints_202612_0221.md
sources:
  - ../../sources/papers/efficient_trustworthy_embodied_execution_preprints_202612_0221.md
  - ../../sources/repos/zhengzihaopku-awesome-embodied-trustworthy-execution.md
related:
  - ../methods/vla.md
  - ../methods/embodied-agent-benchmarking.md
---

# 具身 AI 的高效可信执行：跨层系统综述｜Efficient and Trustworthy Execution of Embodied AI: A Cross-Layer Systems Survey

## 一句话定义

以一段动作从何时观测到何时生效为单位，把模型推理、运行时验证、硬件争用及机器人恢复纳入同一个评测协议。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision–Language–Action | 视觉、语言和状态共同产生机器人动作 |
| WAM | World–Action Model | 用世界变化预测辅助动作生成或选择 |
| RTC | Real-Time Chunking | 并行生成后续动作段，需要检验接续时机 |
| ABFT | Algorithm-Based Fault Tolerance | 用算法约束检查计算结果，一般不直接判断物理安全 |

## 为什么重要

Zihao Zheng、Hangyu Cao 等的 Preprints.org v1（2026-12-02）是一篇系统综述，不是新控制器。单次推理变快时，推理可能原本就与动作重叠，节省的时间也可能被复核、等待或恢复吃掉。[VLA](../methods/vla.md)部署更应该追问：检查结果能否在动作还可改时到达，以及整任务是否在同等保护要求下更快完成。

## 核心机制

| 执行属性 | 用什么来判 | 何时能拿到可用证据 |
|---|---|---|
| 来源（source） | 准入策略、身份与来源记录 | 输入或组件进入系统前；准入不能证明数值正确 |
| 保真（fidelity） | 计算规格、全精度对照或一致性检查 | 计算中或计算后；数值相符不能替代任务验收 |
| 时效（currency） | 观测时刻与物理使用时状态 | 释放前只能以时间戳及预测界定，使用时才能确认 |
| 适用性（suitability） | 指令、可行性及物理安全约束 | 候选可预查，接触执行结果只能事后观测 |

§2 区分这些接口属性与内部的安全性、鲁棒性、决策可信状态；不同证据不应互相抵消。§3 强调离散偏差会沿数据流、等待时间和物理状态传播，异常值幅度并不等于该模块、该任务阶段对动作的影响。§4–8 将精度、计算范围和验证强度视为共同配置；运行时将动态任务派给硬件，硬件遥测和物理结果反哺后续决策，不应用一次恢复成功直接证明可放宽检查。

```mermaid
flowchart LR
  O["观测与任务意图"] --> M["模型：评估风险及动作敏感性"]
  M --> R["运行时：选择推理与验证强度"]
  R --> H["硬件：调度、缓存和资源仲裁"]
  H --> G["动作交接：检查截止及约束"]
  G --> P["物理执行及反馈"]
  H -->|资源遥测| R
  P -->|带时间和动作 ID 的证据| M
```

图为 §2–8 的分析框架。配套仓库是分类文献索引，未发布可执行的统一框架，因此没有源码运行时序图。

## 工程实践

用同一时钟和动作段 ID 记录采样、证据到齐、切换配置、命令释放、生效、恢复与结束，外加同时运行的负载。比较整任务墙钟时间时为监控、验证、重试与失败恢复计账，重叠区间只算一次。判断检测器是否有用时，除准确率还要看结论到达时动作是否仍能修改或中止。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

[具身智能体评测](../methods/embodied-agent-benchmarking.md)可借鉴 §9 以同等必需保障为基准：固定与按需配置共用目标风险覆盖、安全裕度及动作接续截止时间。固定输入隔离计算差异，闭环仿真构造可控扰动，真机揭示通信抖动、接触和磨损；不能用硬件台架的 forward 延迟替代真机结果。分别报告总体回合成功与检测到失败后的条件恢复率。

## 结论

真正的目标是同等约束下安全完成整任务，而不只是局部算子更快。

- 比较配置时先锁定任务、风险覆盖、安全裕度和交接截止。
- 用计算对照和任务约束分别判断保真与适用，不用一个分数遮蔽证据缺口。
- 记录动作是否尚可干预、错过多少截止时间，以及最终恢复成本。

## 局限与风险

本文提出分析框架与协议而没有训练新模型或报告一组自身的端到端总分。查阅案例的系统、预算和实验场景不完全一致，不能把局部结果相乘或汇总成统一排名；框架也不是安全认证。

## 关联页面

- [VLA 纵深：部署与系统整合](../../roadmap/depth-vla.md)

- [视觉语言动作模型](../methods/vla.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [综述原文核对](../../sources/papers/efficient_trustworthy_embodied_execution_preprints_202612_0221.md)
- [作者文献清单仓库](../../sources/repos/zhengzihaopku-awesome-embodied-trustworthy-execution.md)

## 推荐继续阅读

- [作者维护的主题文献索引](https://zhengzihaopku.github.io/Awesome-Embodied-Trustworthy-Execution/)

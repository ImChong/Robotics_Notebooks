---
type: entity
project_id: thinktime-bench
arxiv: "2612.48092"
project: https://vincent-leon.github.io/ThinkTime-Bench/
code: https://github.com/Vincent-Leon/ThinkTime-Bench
tags: [paper, benchmark, robot-use-agent, real-time, manipulation, reasoning]
status: complete
updated: 2027-01-01
summary: "ThinkTime-Bench 将推理时间计入长程机器人技能评测，用暂停与计时成绩分解决策质量和效率，刻画快慢推理的盈亏平衡。"
sources:
  - ../../sources/papers/thinktime-bench-arxiv-2612-48092.md
  - ../../sources/sites/thinktime-bench-project.md
  - ../../sources/repos/thinktime-bench.md
original:
  - ../../sources/papers/thinktime-bench-arxiv-2612-48092.md
  - ../../sources/sites/thinktime-bench-project.md
related:
  - ../methods/action-chunking.md
  - ../methods/vla.md
  - ../concepts/robot-use-agent.md
  - ../formalizations/control-loop-latency-modeling.md
  - ./paper-live-rua.md
---

# ThinkTime-Bench：机器人应当思考多快？

[论文](https://arxiv.org/abs/2612.48092) · [项目与榜单](https://vincent-leon.github.io/ThinkTime-Bench/) · [代码](https://github.com/Vincent-Leon/ThinkTime-Bench) · [评测协议](https://github.com/Vincent-Leon/ThinkTime-Bench/blob/main/docs/evaluation.md)

## 一句话定义

让机器人决策所用时间占据任务时间预算，而不是无限等待模型推理，再比较直接决策、逐步思考与后台异步思考。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RUA | Robot-Use Agent | 通过技能调用控制机器人 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| KV | Key-Value Cache | 复用前缀减少预填充 |
| MAE | Mean Absolute Error | 预测分数绝对误差 |
| LoRA | Low-Rank Adaptation | 离线低秩动作标签蒸馏 |

## 为什么重要

暂停仿真得到的得分可能高估慢模型。以60秒收拾桌面为例：好决策若耗时20秒，而技能仅3秒，任务中能够做的动作显著减少。关键指标是预算内交付，不只是推理正确率。此评测针对[机器人智能体](../concepts/robot-use-agent.md)高层技能，而非[VLA](../methods/vla.md)动作向量或[动作块](../methods/action-chunking.md)的低层控制周期。

## 核心机制

```mermaid
flowchart TD
    A["时间戳观测与合法技能"] --> B["快速直接决策"]
    A --> C["慢推理或后台建议"]
    B --> D["时间计费与交付"]
    C --> D
    D --> E["脚本技能执行器"]
    E --> F["子目标进度和时间线"]
    F --> A
    F --> G["暂停 / 计时分数与盈亏平衡"]
```

- 状态轨60配置（30基础任务），视觉轨最初8任务，扩展59；26任务空间定位子集新种子、三模型验证，但并非独立新任务，11目标簇。Franka Panda仿真以20Hz控制，7类技能基于仿真真值执行；最多40次技能或300秒。
- S(B)=B秒内完成子目标/初始未完成子目标；C为参考成绩、Q=S_paused/C、E=S_timed/S_paused，S=CQE。参考不是理论上界，E可因路径变化超过1。
- Wall用实际调用延迟。Paused冻结。Token冻结推理，返回后推进 τ=k[a+max(input−cached,0)/P+output/D] 再交付，k越大越慢。Qwen H20参考a≈.056s、P≈3136、D≈75.6。旧CLI L20常量不同。
- 若推理阻塞、路径不变且没有外部状态变化，重放暂停轨迹，把各子目标时刻加上之前阻塞费用。近似 S(B;k)≈S_paused(B/(1+kρ))，ρ为思考时长/执行时长。异步建议、过期计划、突发人机交互不满足这些假设。

## 代码实现

```mermaid
sequenceDiagram
    participant CLI as thinktime.py
    participant P as Planner thread
    participant R as RealtimeSim
    participant E as ScriptedExecutor
    CLI->>P: run_jobs / task mode seed
    R-->>P: latest snapshot
    P->>R: clock_begin
    P->>P: model call
    P->>R: clock_end with usage
    R-->>P: due time then clock_wait
    P->>R: submit_skill
    R->>E: skill with control ticks
    E-->>R: result and score
    R-->>P: next snapshot
```

官方公开关键路径见源码归档；CLI dry-run实测540任务计划、11个本地CPU断言通过，包括真值函数token费用和滞后界限。未调用模型或完整仿真。代码部分技能用运动学抽象，不可视作完整物理操作。

## 实验与评测

26任务（seed3，H20档案）60秒子目标进度，非整任务成功率：

| 模型 | Slow 暂停 | Slow 计时 | Text 暂停 | Text 计时 |
|---|---:|---:|---:|---:|
| Qwen3.8 | .706 | .277 | .618 | .618 |
| DeepSeek V4.1 | .718 | .458 | .685 | .636 |
| Gemma | .801 | .360 | .722 | .662 |

Slow保留39–64%，落后.18–.34。60秒重放交点需约1.8–8倍计算速度（k=.12–.55），14–22%重采样无交点；300秒差距约.04内且置信区间包含0。时钟预测误差.005–.031限阻塞型决策；异步与deadline高估更明显。离线蒸馏1614决策8B student：留出22任务8目标簇，60秒暂停.787、k1 .773、k4 .781；300秒暂停从.452→.808，教师.864。只监督动作标签，不使用CoT。全部为作者仿真评测。

## 对比

- 逐步慢思考只有在额外决策收益高于时间损失时有意义。弱快分支得到瞬时oracle建议增益.197，但强快分支.028且CI含0；弱分支建议延迟30s几乎无收益。
- [LiveRUA](paper-live-rua.md) 将抢占监控与规划分开，关注扰动下提前中断；ThinkTime评估的是推理占用预算与建议延迟，不能直接替代真机软停测量。
## 工程实践

- 与[控制环路延迟建模](../formalizations/control-loop-latency-modeling.md)区分：这里是秒级技能选择，不是电机1kHz或策略50Hz控制。部署应独立测观测年龄、技能执行时长、模型响应分位数、截止成功率和停止时间；先仿真/录制回放验证。
## 局限与风险

- 26任务选自第一次未达门槛的视觉扩展试验，后续归档新假设而非全然独立外部验证；目标级相关性、真值执行器、脚本评分、预算、模型服务并发均影响结果。无真机；未打包完整轨迹/权重，仓库未见许可。API个别模型可出现慢推理优势，非普遍定律。

## 结论

决策质量必须乘以时间效率才是预算内任务进度。优先优化阻塞路径，并通过实测任务分数验证快速策略；不把技能级结果外推为硬件闭环保证。

## 参考来源

- [论文全文核对](../../sources/papers/thinktime-bench-arxiv-2612-48092.md)
- [官网核对](../../sources/sites/thinktime-bench-project.md)
- [源码与CPU核对](../../sources/repos/thinktime-bench.md)

## 关联页面

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 在高层技能评测中记录时限与进度口径。
- [Action Chunking](../methods/action-chunking.md) · [VLA](../methods/vla.md)
- [Robot-use agent](../concepts/robot-use-agent.md) · [LiveRUA](paper-live-rua.md)
- [控制环路延迟建模](../formalizations/control-loop-latency-modeling.md)
- [Agentic Robotics 纵深](../../roadmap/depth-agentic-robotics.md)

## 推荐继续阅读

- [论文 §4 与补充材料](https://arxiv.org/html/2612.48092v1)：时间重放公式、适用条件及预注册实验。
- [官方评测协议](https://github.com/Vincent-Leon/ThinkTime-Bench/blob/main/docs/evaluation.md)：复核时钟、有效性和技能定义，再选配模型档案。

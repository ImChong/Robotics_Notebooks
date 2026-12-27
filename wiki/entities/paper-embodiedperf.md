---
type: entity
project_id: embodiedperf
arxiv: "2612.40954"
project: https://wan-research-group.github.io/EmbodiedPerf/
code: https://github.com/wan-research-group/EmbodiedPerf
tags: [paper, benchmarking, gpu, real-time, deployment, whole-body-control, columbia, georgia-tech, harvard]
status: complete
updated: 2026-12-26
original:
  - ../../sources/papers/embodiedperf_arxiv_2612_40954.md
sources:
  - ../../sources/papers/embodiedperf_arxiv_2612_40954.md
  - ../../sources/repos/embodiedperf.md
  - ../../sources/sites/embodiedperf.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/robot-control-architecture.md
  - ../queries/robot-inference-deployment-profiling.md
  - ../formalizations/control-loop-latency-modeling.md
  - ./nvidia-sonic.md
  - ./paper-oneflow-action-generation.md
summary: "EmbodiedPerf统一请求、周期控制、任务耗时/能量与成功率测量；Policy Backbone以共享执行域的控制优先级和单次GPU提交减少尾延迟。Thor OpenHLM+SONIC P99 21.949→4.371ms，仿真落地28/50→47/50；开源MIT profiler/core，具体Backbone模型适配器未公开。"
---

# EmbodiedPerf：从策略推理到系统级实时性

[论文](https://arxiv.org/abs/2612.40954) · [项目主页](https://wan-research-group.github.io/EmbodiedPerf/) · [代码](https://github.com/wan-research-group/EmbodiedPerf)

| 机构 | 哥伦比亚大学、佐治亚理工学院、哈佛大学 |
|---|---|
| 作者 | Yichong Zhang、Jiayi Qian、Yanxiang Zhu、Zizhuo Wang、Jason Jabbour、Zishen Wan |
| 提交 | 2026-12-24，arXiv v1 |
| 开源 | MIT profiling SDK、评估补丁、CPU 示例、Policy Backbone core/plan compiler；具体 Backbone model adapter 未随仓库发布 |

## 一句话定义

用统一协议测具身策略的实际执行成本、尾延迟与共享GPU干扰，再用 Policy Backbone 将控制更新优先送进GPU，减少不必要的中间同步。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Control | 全身控制 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| P99 | 99th Percentile | 完成请求中第99百分位延迟 |
| DVFS | Dynamic Voltage and Frequency Scaling | 动态电压与频率调整 |
| MPS | Multi-Process Service | CUDA 多进程共享执行域 |
| SM | Streaming Multiprocessor | GPU流式多处理器 |

## 为什么重要

一次模型推理快不等于完成任务快，也不等于 50 Hz 控制每一拍都按时。共享 GPU 时高层规划与控制的尾延迟相互影响，median 与 P99 又可能隐藏跳过的周期。

## 流程总览

```mermaid
flowchart TD
    A["固定任务 policy runtime hardware"] --> B["Sim / paced replay / real robot"]
    B --> C["episode 边界与成功结果"]
    B --> D["请求 dispatch 和完成时间"]
    B --> E["周期 release 与 skip 计数"]
    B --> F["能耗采样 与硬件 scope"]
    C --> G["请求 / 任务级成本及成功率"]
    D --> G
    E --> G
    F --> G
    G --> H["Roofline 到任务成本模型"]
    G --> I["基于共享 GPU 干扰的 Policy Backbone"]
```

## 核心原理

| 量 | 时间边界 / 统计 |
|---|---|
| Request latency | dispatch 到 CPU 可见输出，completed-only |
| Control response time | scheduled release 到输出，含 dispatch 等待；P50/P99 同报 scheduled/completed/skipped |
| Task latency | 活跃 episode，含动作执行及等待，不含 warmup/reset；仅成功 episode 平均 |
| Task energy | 同时间窗口；H100 GPU、Thor board、Orin module，不能直接跨 scope 排名 |
| Success | 所有试验；重试总能耗另报 total energy / successes |

三个模式：sim wall-clock （含渲染/仿真耗时）；sim-for-real replay（记录观测按真实动作时长 pacing，省去仿真器耗时，不是闭环真机）；real robot（延迟改变未来观测）。

算子时间近似 $t=\delta+\max(F/\Pi,B/W)$；DAG 关键路径估计单次推理 $L=L_0+nL_{step}$。已知实际 calls 和 executed actions，动作片段耗时 $\tau_i$，第 i 次推理派发 $d_i$，前一段完成 $e_{i-1}$，显露等待 $W_i=\max(0,d_i+L_i-e_{i-1})$；任务时间 $\sum_i(W_i+\tau_i)$。能量 $\sum_kP_k\Delta t_k$。周期控制则 $R_i=J_i+S_i$，J 是 release 到 dispatch，S 是自身 host/GPU/传输及竞争等待。减少 W 不必然减少动作数。

Policy Backbone：
1. 高低层放进 MPS 等共同执行域，为 control stream 提高优先级；只有资源可用时便于调度，不是绝对抢占或硬实时保证。
2. 适配器事先绑定 GPU/host pinned buffer 与各 stage graph，compiler 排序，native executor 一次提交 H2D、encoder、decoder、D2H，最后 event 确认；中间 latent 不回 host。
3. 不改模型计算；每个 plan 单个固定 buffer slot，需自建具体 policy adapter 和 CUDA context。

## 评测条件与对比（作者报告）

| 条件 | 实测 |
|---|---|
| H100 RoboTwin（Table 3） | TurboVLA 请求 29.7ms / DM0.5 784.3ms，任务 60.74/62.13s，calls 191/4.3，success 88%/95% |
| H100 8 配置 | 5个动作时间 >90%，消除 inference wait 仅1.02–1.10×；loaded idle 等效 81–95% GPU energy，batch1 kernel 占 13–28% request latency |
| 4种优化、3个平台 | 任务时间误差最大11.21%、能量3.1%；前提是有实际 rollout calls/actions/outcomes 与校准成本 |
| Thor OpenHLM+full SONIC | P99 21.949→4.371ms，约5.02×；单独6.693ms；三种 timing traces 仿真落地44/50→28/50→47/50，非真机落地 |
| Thor / H100 / Orin 各 pair | control P99 最多降低5.8× / 3.0× / 2.8×，并不保证没有迟到 |
| Orin OpenHLM+full SONIC | 100s: 50Hz control 4994→5000/5000 completed，高层64→68/120 completed；不能当成高层按时完成 |
| Franka 真机独立例 | RTX5090 π0.5 取绿色方块，P50 63.69ms，policy1.821Hz、动作14.59Hz；目标10cm，移动9.86cm/3.187s。未验证 Backbone 真机效果 |

异步调度不是必然收益：Thor Fast-WAM 原10步执行 10.578s、49/50；延长到32步 7.234s、47/50；提前2动作派发则12.164s、40/50（Table6），动作需求改变抵消推理 overlap。另一个口径例：RoboTwin 10 次样本只看成功平均 π0.5 5.57kJ vs DM0.5 7.27kJ，含失败总能量除成功次数 27.94 vs 7.27kJ，排序反转。

## 结论

总判：部署优化应该以完整任务及独立控制时限验收，而非用一次 forward latency 代替整个系统性能。

- 分别统计高层、低层，固定 request schedule、硬件、DVFS、runtime、输入。
- 记录所有 scheduled releases，报告按时获得输出比例和最长连续 missed，不能只看 completed-only P99。
- 估测优化 headroom 时把动作执行、等待、调用次数和成功率一起算；更低 GPU clock 未必省总能量。
- Shared GPU 控制优先和单提交是可组合措施，但要在目标硬件实测端到端；控制输出可用不等于机械安全执行。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as examples/minimal_control.py
    participant P as profile_control
    participant W as record_workers
    participant R as run_periodic
    participant C as ControlTrace
    U->>P: update, 250 releases, 50 Hz
    P->>W: sample telemetry
    P->>R: abs release schedule
    loop each slot
        R->>R: wait until due, check now vs due plus period
        alt too late to dispatch
            R->>C: skip
        else dispatch
            R->>U: update(slot) and wait if required
            R->>C: release, dispatch, complete
        end
    end
    R-->>P: trace
    P->>C: summary plus requests.csv
```

```mermaid
sequenceDiagram
    participant A as Backend adapter
    participant L as optimizer.plan.lower
    participant P as core.runtime.Plan
    participant N as native pb_run
    A->>L: Region buffers, stages, stream
    L->>L: validate and topologically order
    L->>P: compile_region creates plan
    A->>P: run with bound input
    P->>N: one entry
    N->>N: H2D, graph stages, D2H, completion event
    N-->>P: done
    P-->>A: CPU visible output
```

实际源码固定提交见[源码归档](../../sources/repos/embodiedperf.md)。本次官方 plan compiler CPU tests 16/16 pass；另直接提取原 scheduler/summary 原函数在云 CPU 跑 stand-in，250 slots 中248 completed，2 skip，2 completed late，P99 8.253ms、按时246/250=98.4%。这是软件计时复核，不是完整 SDK、GPU 或真机验证。

## 工程实践

对50 Hz、20ms period 做最小实验：t=1000ms 长请求45ms，1020ms 的 release 太迟跳过，1040ms 的 release 等至1045开始、1047完成。本来正常时每拍2ms。250拍理想时钟 P99 7ms，但两次长请求导致两次迟到、两次 skip。这解释为什么只测 P99 可能过于乐观。

## 局限与风险

测量合同只代表公开配置和硬件范围；没有真实机器人 SONIC 落地比较，没有目标机器人 SDK 通信/伺服反馈时间。成功 episode 的 replay 不会验证新的时序改变闭环成功；没有所有具体 Backbone adapter、模型 checkpoint 或 H100/Thor/Orin 复现实测。加载权重/能耗范围/定时器依赖须另核对，不能直接迁移 RTX3070 8GB。

## 参考来源

- [论文通读归档](../../sources/papers/embodiedperf_arxiv_2612_40954.md)
- [代码与 CPU 测试](../../sources/repos/embodiedperf.md)
- [官方项目网页](../../sources/sites/embodiedperf.md)

## 关联页面

- [机器人推理部署与性能剖析](../queries/robot-inference-deployment-profiling.md)
- [模型服务与推理](../methods/ai-model-serving-inference.md)
- [控制系统架构](../methods/robot-control-architecture.md)
- [控制延迟建模](../formalizations/control-loop-latency-modeling.md)
- 联合选取推理时延、控制截止率和任务成功率时，先明确各指标的评测层级。 [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [SONIC](./nvidia-sonic.md)
- [OneFlow](./paper-oneflow-action-generation.md)
- [实时部署纵深](../../roadmap/depth-realtime-systems.md)

## 推荐继续阅读

- [官方项目与 Quick Start](https://wan-research-group.github.io/EmbodiedPerf/)
- [README 与 Policy Backbone](https://github.com/wan-research-group/EmbodiedPerf)

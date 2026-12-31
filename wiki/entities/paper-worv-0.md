---
type: entity
project_id: worv-0
arxiv: "2612.47164"
project: https://worv-ai.github.io/worv-0/
code: https://github.com/worv-ai/WoRV-0
weights: https://huggingface.co/worv-ai/WoRV-0-9B
tags: [paper, vla, robot-use-agent, memory, reasoning, imitation-learning, kaist, snu, eth-zurich]
status: complete
updated: 2026-12-31
summary: "WoRV-0 是 9B 原生文本机器人控制 VLM，联合训练记忆、推理和 Adaptive Keypose；仿真 RoboMME 745/800，LIBERO-PRO 5723/8000。"
original: ../../sources/papers/worv_0_arxiv_2612_47164.md
sources:
  - ../../sources/papers/worv_0_arxiv_2612_47164.md
  - ../../sources/repos/worv-0.md
  - ../../sources/sites/worv-0.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-astra-on-robomme.md
---

# WoRV-0：仿真监督训练记忆、推理与原生文本机器人控制

[论文](https://arxiv.org/abs/2612.47164v1) · [项目页](https://worv-ai.github.io/worv-0/) · [代码](https://github.com/worv-ai/WoRV-0) · [权重](https://huggingface.co/worv-ai/WoRV-0-9B)

## 一句话定义

9B VLM 在单个 episode 多轮对话中更新历史记忆、推理、计划及文本末端动作，由 Adaptive Keypose 执行器转换为关节目标，依据观测与执行结果继续或修订。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 视觉语言模型 |
| AK4 | Adaptive Keypose v4 | 可定时、可提前观察的关键位姿文本接口 |
| MTP | Multi-Token Prediction | 一次验证多 token 草稿 |
| TCP | Tool Center Point | 工具末端中心 |
| ER | Embodied Reasoning | 具身推理 |
| SFT | Supervised Fine-Tuning | 有监督微调 |

## 核心信息

| 条目 | 内容 |
|---|---|
| 机构 | MAUM.AI、首尔大学、韩国科学技术院、苏黎世联邦理工学院 |
| 作者 | Suhwan Choi、Jaeyoon Jung、Seonghu Jeon、Woojin Cheong、MinSeo Kim 等 |
| 发布 | 2026-12-29 arXiv v1；2026-12-30 公开推理、RoboMME 评测与权重 |
| 输入 | 指令、相机标定、历史及新图像、末端位姿、手指开度、上一命令反馈 |
| 输出 | memory/think/plan/act 等文本字段；执行器吃末端关键位姿序列、截止步与模式 |
| 开源 | Apache-2.0 推理及 RoboMME 评测；CC BY-NC 4.0 权重；全训练数据/源码未确认 |

## 为什么重要

同一目标的动作可能依赖已经不可见的线索、过去的动作结果或主动探索的发现。WoRV-0 将这些证据的生成时间作为监督，区分语义决策与控制执行。它既不是直接输出每周期关节轨迹的 VLA，也不等于真正异步实时控制。

## 核心机制与流程总览

```mermaid
flowchart LR
  S["多域仿真与反应式专家"] --> D["按时间记录观测、记忆、推理、关键位姿"]
  Q["Qwen3.5-9B"] --> B["WoRV-0-Base ER 监督"]
  B --> M["长上下文联合 SFT"]
  D --> M
  M --> V["多轮 VLM"]
  O["历史、新观测和反馈"] --> V
  V --> T["文本 AK4 与观察截止步"]
  T --> E["确定性执行器：路径、IK、时间律"]
  E --> A["关节目标及夹爪"]
  A --> R["仿真状态与新观测"]
  R --> O
```

1. **反应式数据生成**：行为树先检查后置条件，对缺失前置条件调用技能；blackboard 汇集信息。每决策记录当时可推断的新证据。去除未来观测后重新生成标签检查未来泄漏，并回放动作验收。保留 26,394 演示，其中 LIBERO 8,963、RoboMME 15,939、Mind2Act 1,492（84任务）。新布局的2cm 去重检查仅覆盖新采样的同任务位置，不包含官方和中途起点。
2. **两阶段 SFT**：先用约30来源的1.1B token强化空间视觉推理，再混合三域机器人演示及8% ER token联合训练4.23B token、5698 updates。只对响应 token 计算 loss；每 update 目标46k监督 token，按长度分桶、四组每组8卡进行并行。最长278192 token，超限保留 memory、当前 plan 与最近十轮；此为论文策略，不是 RoboMME 公开服务的默认上限。
3. **Adaptive Keypose**：位置用机器人基座 cm（代码转换 m），旋转矩阵前两列；pass/stop/touch/free/rest、@auto 或指定步数、夹爪开度与 wait grip/arm、dwell、track、sync；next n 是最多多少控制步后重观测。continue 保留原计划时钟，可追加。执行器遇计划耗尽、拒绝、wait结束可提前请求；行边界最小0.1s，默认0.1–1.0s上限（反应任务0.5s）。LIBERO/RoboMME 20Hz；Mind2Act 30Hz。
4. **反馈与几何**：已知相机内外参+估计目标高度，按相机射线与水平面交点得到基座目标；不是直接读取真实深度。执行器解析位姿后经路径/IK/时间律形成关节命令并反馈到当前对话。

## 源码运行时序图

固定源码 469e6be1；官方 `scripts/eval_robomme.sh` 启动 `worv0.robomme.server` 和 vla-eval 分片。以下为实际 RoboMME 单臂路径。

```mermaid
sequenceDiagram
  autonumber
  participant H as vla-eval RoboMME
  participant S as WoRV0Server.step
  participant T as episode.prompt_at
  participant V as vLLM generate
  participant P as episode.ak4_act / ak4.parse
  participant D as Drive / Executor
  H->>S: 20Hz 图像及关节观测
  alt row 边界且 Drive.due
    S->>T: 对话和测量状态
    T-->>S: stream_text 及图片
    S->>V: generate
    V-->>S: 文本输出
    S->>P: 提取 act 并 check_next
    P->>D: begin 新命令、续行或保持
  end
  S->>D: ak4_command / step 实测关节
  D-->>S: 七关节目标与夹爪
  S-->>H: actions
  H->>S: 下一控制步
```

公开服务 131072 context、224px、900 token/turn、greedy、默认关闭 MTP；通用推理命令支持278192 context 与3 MTP 草稿。无硬件验证，不应挪用 RoboMME 仿真执行器的配置作安全承诺；其 executor_id 排除 scene_collision、link_self_collision、sync_group。

## 实验评测与对比

| 评估 | 结果与条件 |
|---|---|
| RoboMME | 745/800（93.1%），约16k该域演示训练；零样本 Astra 92.1% 非同预算 |
| LIBERO | 1795/2000（89.8%） |
| LIBERO-PRO | 5723/8000（71.5%）、PEAR 62.1%、PEAR-Go 63.3%；读取修改后的任务定义 |
| Mind2Act World Clean validation | 900布局，33.8/100，Mind 56.7、Act43.0、混合17.7；不是 Clean test |
| ER | Base 74.9%，联合训练后70.7% |
| 模型耗时 | 单 H100 的60个 PRO 回合均值6.78秒、中位2.98秒，856次调用输入 token 缓存命中93.8%；计时不含仿真 |
| 官方仓库复测 | 9轮总6669/7200=92.62%，单次739–745/800，context溢出计为失败 |

401 H200 GPU-h 仅机器人阶段；不含 Base、生成数据、评测和探索；33k H100-h PEAR 及两 H100 推理比较非同硬件。论文 84 任务覆盖三训练域，不能据此推断跨本体零样本。Mind2Act 仿真在模型生成期间暂停，真机不会。当前推理/评测依赖 GPU + Docker；两个权重各约18GB BF16，8GB RTX3070 不能直接装载。

## 工程实践与局限

- 把动作 deadline、控制频率、真实推理 wall-clock 分开，以任务终态、越权、安全退出以及观测年龄验收。缓存命中不是端到端控制时延。
- 仿真专家的特权状态不能直接作为真机输入；使用可观察信号构造标签。训练/评估都在三域，对跨本体、实时动态目标尚未验证。
- 官方公开推理与 RoboMME 评测，权重非商业许可；未执行模型与仿真，局部解析测试不代表策略复现。

## 结论

WoRV-0 给出可观察历史监督加文本接口的具身路径，但未跨越实时真机验证边界。

- 先固定任务与观测格式，核对 memory 标签不泄漏未来。
- 将推理和执行器的时钟、事件拒绝和复测分离。
- 分别报告训练域、留出扰动和未见本体。
- 将机器人监督 GPU-hours 与总数据生成预算分别记录。
- 以闭环终态和独立安全检查验收，而非仅看文本格式。

## 关联页面

- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [具身 Agent 评测](../methods/embodied-agent-benchmarking.md)
- [Astra on RoboMME](paper-astra-on-robomme.md)
- [智能体机器人纵深](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [原文与证据](../../sources/papers/worv_0_arxiv_2612_47164.md)
- [官方源码与实际发布](../../sources/repos/worv-0.md)
- [项目页](../../sources/sites/worv-0.md)

## 推荐继续阅读

- [RoboMME](https://robomme.github.io/)
- [WoRV-0 官方源码](https://github.com/worv-ai/WoRV-0)

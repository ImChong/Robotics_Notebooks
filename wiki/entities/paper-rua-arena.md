---
type: entity
project_id: rua-arena
arxiv: "2612.37516"
project: https://xwzhang221.github.io/RUA-Arena/
code: https://github.com/xwzhang221/RUA-Arena
docs: https://xwzhang221.github.io/RUA-Arena/doc/
dataset: https://huggingface.co/datasets/XingwuZhang/RUA-Arena-Assets
tags: [paper, benchmark, rua, rsi, manipulation, polyu, ntu, hku, cuhk, shanghai-innovation-institute, zju]
status: complete
updated: 2026-12-23
summary: "RUA-Arena 在固定基础模型下比较 Harness 练习后冻结的技能、代码与记忆能否跨六种分布变化；仿真验证包含轨迹有效性和墙钟效率。"
original:
  - ../../sources/papers/rua_arena_arxiv_2612_37516.md
sources:
  - ../../sources/papers/rua_arena_arxiv_2612_37516.md
  - ../../sources/sites/rua-arena-official.md
  - ../../sources/repos/rua-arena.md
related:
  - ./paper-ruabench.md
  - ./paper-embodied-evo-coding-agent.md
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
---

# RUA-Arena：机器人使用智能体递归自我改进基准

## 一句话定义

固定基座模型、观察和执行接口，把可持续改进的 harness（代码、技能、提示或记忆）作为独立变量，通过练习、冻结和留出测试衡量这种改进能否迁移。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 机器人使用智能体 |
| RSI | Recursive Self-Improvement | 递归自我改进 |
| OOD | Out-of-Distribution | 分布外 |
| EEF | End Effector | 末端执行器 |
| SR | Success Rate | 完整成功率 |
| AT-SR | Anytime Success Rate | 对成功时间加权的指标 |
| TTS | Time to Success | 全部耗时除以成功数 |
| JSON-RPC | JSON Remote Procedure Call | 观察与执行接口 |

## 为什么重要

配同一大模型的不同 harness 若在不同任务、不同感知权限或多次重试下测试，很难分辨是否真正学到了可迁移能力。冻结制品，限制每个测试布局只执行一次，既隔离练习与测试，也可揭示思考时延与物理失败。

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Xingwu Zhang、Jingyi Zhang、Yuxi Wei、Fan Feng、Duanyang Du、Changxu Wei、Zhiyu Zheng、Dongzhou Cheng、Xiaojuan Qi、Jiangning Zhang、Jiaxing Huang |
| 机构 | 香港理工大学、南洋理工大学、香港大学、香港中文大学、阿伯丁大学、上海创智学院、浙江大学 |
| 版本 | 2026-12-22 arXiv v1 |
| 开放状态 | Apache-2.0 评测源码、资产、清单、汇总结果及六个外部 harness 适配器；仿真依赖、模型/API 与对应上游 harness 另备 |

## 核心原理

- 30 个任务族（单臂15、双臂15），四种机体：Franka Panda→UR5e，Dual ARX X5→Dual I2RT YAM；8 室内场景、总数 539 个 oracle 校验布局，81 Dev、458 OOD；公开主榜使用 210 个 canonical 布局（30×7），每种 harness×模型共210，7×3×210=4,410 仿真回合。另有51个 Dev 练习布局和278个留出池；非4,410次真机。
- Practice：每任务族最多 K=6 次 Dev，两个不同种子成功则提前结束；可利用二值完成反馈写入持久制品，不更新基座参数。仅一个 Dev 布局的 S08/D07 在练习与 Dev 验证共用，OOD 仍分离。
- Freeze：记录 SHA-256、只读、每回合复核；Transfer：每场景一次，禁止持久改写、不向 agent 提供在线评分。六轴为场景、物体、任务规则、指令、本体、五轴组合；主榜指令只是直接改写，更难两档留在额外池。
- 允许输入：前相机640×480及腕部 RGB、相机内外参、proprioception、任务指令（个别任务有参考照片）。可选 RGB 派生感知 SAM3.1、DA3、GraspGenX 的推理耗时一并记账；不直接给仿真深度、掩码、物体位姿。统一 6-DoF EEF、夹爪宽度、柔顺系数与收臂接口，内部 IK/阻抗负责落地。
- 物理判据：终态谓词与连续 ProcessMonitor 轨迹有效性同时成立。独立评测进程与 host-only 检查用于减少泄漏，完整测试不靠 LLM 判断任务是否成功。

## 流程总览

```mermaid
flowchart TD
 B["固定模型、观测接口和预算"] --> P["Dev 练习 K 最多 6"]
 P --> F["二值反馈 迭代代码/技能/记忆"]
 F --> P
 F --> S["SHA256 冻结制品"]
 B --> Z["无练习 Zero-Shot 对照"]
 S --> T["Dev + 六种留出变化 每布局一次"]
 Z --> T
 T --> A["RGB 与本体观测 -> EEF 动作"]
 A --> R["Isaac Sim 内部 IK/阻抗"]
 R --> A
 R --> V["隔离终态判据 + 过程监控"]
 V --> M["成功率、迁移差、时延与配对置信区间"]
```

## 源码运行时序图

固定仓库 410856226df066fe5034f718f70858693899af8f 的自定义适配器演示路径（`cli.py` → `harness_api.py`）。该最小 API 是可信适配器接口，不等同完整比赛 OS 隔离证据。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as rua-arena eval-custom
  participant R as run_task_with_harness
  participant H as BaseHarness
  participant S as SimClient / agent_env.py
  participant F as freeze_artifacts / verify_frozen
  CLI->>R: 载入 adapter 与 manifest
  loop Dev 练习 K 不超过 6
    R->>S: privileged reset
    R->>H: practice_episode
    H->>S: look + camera_info + EEF 操作
    R->>S: privileged check
    R->>H: after_practice_feedback
  end
  R->>F: SHA256 与只读文件权限
  loop 7 canonical splits
    R->>S: privileged reset allow_evaluate=False
    R->>H: act_episode allow_write=False
    H->>S: 观测及动作
    R->>F: verify_frozen
    R->>S: privileged check 与过程评分
    R->>R: 记录 result.json 和 results.jsonl
  end
```

## 工程实践

- 使用 `python -m rua_arena info` 查看 30 任务/539 布局；`python -m rua_arena list-tasks` 枚举任务；`python -m rua_arena reproduce-tables --table all` 从已发布 JSON 打印摘要。本次三项 CPU 入口成功；它们不是重新跑 4,410 个仿真回合。
- 官方仿真需 Isaac Sim 5.1、Isaac Lab 0.54.3、资产包约16 GB，建议每并行实例 24GB+ 显存；适配器和 perception 可独立配置。不要直接运行未经审查的自动生成控制程序到实机。
- 真正评测应逐回合保留动作、状态、耗时、冻结哈希、有效性判据；对比必须同基座、同实例、同预算，区分模型权重与外层 scaffold 的收益。
- 实际发布 `harness_api.py` 的可信自定义适配器直接调用 Python 类并传 layout；只读文件权限与事后哈希不等于对不可信代码的独立 OS 沙箱。应另外使用并核实官方 `codex_seal.py` / `agy_seal.py` 隔离与主机端校验，不从 dry-run 推断无泄漏。另需验证自定义 SimClient 的 host-secret header 与仿真端 body 字段是否兼容。模拟器、外部 harness、API、完整闭环均未本地执行。

## 实验与评测

| 基座 | OOD 最佳 | Zero-Shot | 关键比较 |
|---|---:|---:|---|
| GPT-6.3 Astra | EmbodiedEvo 68.9% (124/180) | 13.3% | RPent 67.2% (121/180)，配对 p=0.739 |
| Gemini 4 Neon | ENPIRE 48.3% | 24.4% | SEEK 12.8%，ASPIRE 18.3% |
| GPT-6-Luna | EmbodiedEvo 2.2% | 1.7% | 练习未见明显收益 |

- SR 是二值成功；OOD macro 为六轴平均。Gap=Dev SR−OOD SR；ΔRSI=OOD−无练习无状态基线 SR，既含 scaffold 也含练习收益，需 K=0 消融区分。AT-SR(T)=100×s×max(0,1−t/T)；Time-SPL 用单/双臂 120/180s 参考时长，SR@t 是截止时间内的二值成功率，TTS 为总耗时/成功数。

## Harness 耗时对比与轨迹有效性

- Astra 全 210 回合时间比较：RPent 67.1% 在300秒内完成，EmbodiedEvo 60.0%；AT-SR(600) 47.7 vs 43.1。主表只使用180 OOD 回合，AT-SR(600) 46.5 vs 42.3，切勿混用。附录 C.6 时间差配对 p=0.095，不能断言所有工作负载都优于另一 harness。
- 两较强基座 2,940 回合中，1,271 个满足终态谓词，96 个被轨迹监控拒绝（7.6% 是终态初过的分母，不是全部回合）；GPT-6-Luna 另行事后核查。
- 六任务族消融仅36个 OOD：EmbodiedEvo K=0 44.4%，K=6 61.1%，撤冻结 77.8%，三次尝试 80.6%；K=10 52.8%。宽 Wilson 区间约±15pp，不能夸大小差距。非真机安全认证。

## 结论

这一工作提供 harness 级 RSI 的可归因、可审计评测框架，表明自我改进与基座能力、评测时限、任务分布共同决定。

- 区分无状态零样本、冷启动 harness 与练习后冻结三组，避免把全部提升归因于练习。
- 同时报告 Dev、六轴留出、复杂组合、截止时间与过程通过率。
- 把任务族作为配对统计单元，保留相同实例的逐回合结果。
- 将最终状态和轨迹安全分开验收，并验证隔离机制；仿真成功不代表具备实机部署资格。

## 局限与风险

仅固定工位的仿真接触操作，两个跨本体对；没有真实硬件、移动操作或跨任务终身学习部署验证。指令主榜仅最低难度直接改写。统计上30任务族的置信区间较宽，不能用微小榜单差异选型。真实模型服务与资产可变，需要固定版本和许可。本次公开数据是 manifest、OpenUSD 资产与汇总，未下载资产或复制闭环运行。

## 关联页面

- [RUABench](./paper-ruabench.md) — 另测动态仿真随墙钟推进，而本篇评估冻结 harness 迁移
- [EmbodiedEvo](./paper-embodied-evo-coding-agent.md) — 被测的代码自改进机制
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 对照闭环任务成功率、轨迹有效性和墙钟预算。
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [具身测评纵深路线](../../roadmap/depth-embodied-eval.md)

## 参考来源

- [论文通读归档](../../sources/papers/rua_arena_arxiv_2612_37516.md)
- [官方项目与榜单](../../sources/sites/rua-arena-official.md)
- [官方源码及评测入口](../../sources/repos/rua-arena.md)

## 推荐继续阅读

- [论文全文](https://arxiv.org/html/2612.37516v1)
- [官方使用文档](https://xwzhang221.github.io/RUA-Arena/doc/)
- [公开结果 JSON](https://github.com/xwzhang221/RUA-Arena/tree/main/results)

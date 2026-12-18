---
type: entity
project_id: activemoma
arxiv: "2612.03729"
project: https://activemoma.github.io/
code: https://github.com/Gamma-Robot/ActiveMoMa
institutions: [gamma-robotics, teleai]
tags: [paper, mobile-manipulation, agentic-robotics]
status: complete
updated: 2026-12-18
summary: "ActiveMoMa 在学生策略的失败仿真快照上实际执行多个候选，用结果蒸馏重试或重规划、技能参数和新目标。"
original: ../../sources/papers/activemoma-arxiv-2612-03729.md
sources:
  - ../../sources/papers/activemoma-arxiv-2612-03729.md
  - ../../sources/repos/activemoma.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/agent-planning-feedback.md
  - ../methods/robot-agent-harness.md
---

# ActiveMoMa：经执行核验的移动操作恢复 | ActiveMoMa: Distilling Verified Active Recovery for Efficient Agentic Mobile Manipulation

## 一句话定义

让 8B 移动操作智能体学会在技能失败后判断：继续用新参数处理同一目标，还是换目标或子任务。训练标签来自仿真执行结果，不把教师第一选择直接当真值。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VLM | Vision-Language Model | 从视觉与文字上下文选择技能 |
| LoRA | Low-Rank Adaptation | 微调 Qwen3-VL-8B 的适配器 |
| SFT | Supervised Fine-Tuning | 用示范及核验标签训练学生 |
| DAgger | Dataset Aggregation | 对比方法，在学生访问的状态上收集教师标签 |

## 为什么重要

抓空一次和手臂根本够不到是两类失败。只教成功重试会漏掉「何时该放弃这一个目标」，只模仿未执行的教师回复又可能把无效坚持蒸馏给学生。

## 核心机制

- **训练：** 保存 R1 Pro 在仿真中 approach、pick、place 失败后的状态。从同一快照执行教师、学生及参数网格提出的候选，并检查下游技能能不能接上。训练同步监督是否重试、具体参数和改走哪个目标；未找到有效重试不等于物理上没有解。
- **推理：** 用任务文本、历史文本和最近三张头部相机图像，生成进展说明与一个 JSON 技能调用。八个技能是 go_to、search、find、approach、pick、place、release、done。执行完再读反馈，不让 vLLM 直接驱动电机。
- **跨本体：** 在 BEHAVIOR-1K 的 Galaxea R1 Pro 上收集训练数据，再通过共享技能契约接 Astribot S1。仿真仍使用精确相机/机体位姿、场景地图、碰撞模型与辅助抓取；真机报告则来自可测结果，不能回档试遍所有候选。

```mermaid
flowchart LR
    F["学生失败与仿真快照"] --> C["教师、学生、参数网格候选"]
    C --> E["恢复状态并执行候选及后继技能"]
    E --> L["重试或重规划、参数、替代目标"]
    L --> S["蒸馏 8B 学生"]
    S --> A["按观测选择单个技能"]
    A --> R["执行并报告结果"]
    R --> A
```

## 评测与证据

| 口径 | 作者报告 | 不应误读为 |
| --- | --- | --- |
| BEHAVIOR-1K，6 项、120 个未见实例 | 平均目标完成分 72.4%，未核验 66.4%，教师 73.4% | 二元任务成功率 |
| 决策测试表 1，94 个不可恢复、46 个可恢复状态 | 对两类的重规划率分别 54% / 13%；教师 38% / 24%；未核验 3% / 0% | 154 条公开测试记录全部进入这两列 |
| 最难 3 项 | 失败后无效调用 8.9 → 5.2 次/回合，约减少 42% | 所有调用或总时长都减少 42% |
| 仿真推理计时 | 学生 RTX 5090 中位数 1.65 秒/调用，教师在该计时负载下 15.3 秒 | 控制频率、其他显卡性能或所有负载下的倍数 |
| Astribot S1，附录表 16 | 不可达黄块案例中，学生 3/3 次改抓另一块并放齐，底座 0/3；学生有一次耗尽调用预算 | 大样本真机总体成功率，或每次都提前主动结束 |

## 与其他工作对比

在 BEHAVIOR-1K（6 项任务、120 个未见实例，Table 1）中，ActiveMoMa（72.4% 平均分、最难 3 项 50.6%、1.65 秒/调用）显著高于未核验教师蒸馏（66.4%，最难 3 项 36.4%）、DAgger（64.5%，最难 3 项 33.7%）、OWMM-Agent/AIDA-OWMM 口径 SFT（61.3%，最难 3 项 28.7%）与未微调 Qwen3-VL-8B 基座（51.0%，最难 3 项 13.6%、0.92 秒/调用），并接近 GPT-6 教师（73.4%，最难 3 项 49.1%、15.3 秒/调用）。在 140 状态的决策测试中，ActiveMoMa 对不可恢复/可恢复失败的重规划率为 54%/13%（$J=41$），高于未核验蒸馏（3%/0%，$J=3$）与 DAgger（10%/0%，$J=10$）；相比仅保留成功重试的基线，核验「改换目标/重规划」是拉开最难任务差距的关键。

## 结论

核心收益来自把「该改策略」也纳入可验证监督，而非只限制重试次数。

- 比较时锁定技能接口及预算，先看失败是否被正确分流，再看任务完成分。
- 在线应保留感知、规划与动作结果的证据，不能把模型的进展总结当作实际完成。
- 真机验证只有一个平台及有限任务；失败样本上的强化学习没有改善论文所测整回合分数。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant L as launch.py 和 runner.py
    participant T as trial.py
    participant M as vLLM 学生
    participant S as R1 Pro 技能与 OmniGibson
    L->>T: 加载任务配置，启动试次
    loop 每次一项工具调用
        T->>M: 当前提示、历史和相机观测
        M-->>T: 文本与 JSON 工具调用
        T->>T: 校验并解析工具调用
        T->>S: 执行指定技能
        S-->>T: 技能结果及更新观测
    end
```

时序依据固定提交的 launch、runner、trial 与工具解析器；真机入口另在 real_robot/s1。

## 工程实践

先用发布的决策测试记录复核指标，再拉齐底座、LoRA 和感知权重跑单一仿真任务。真机使用前要做接口、坐标、碰撞与停机行为验收。本次未执行。

## 局限与风险

重试判定受候选上限、单次执行与恢复误差影响，不能视为不可达证明。MIT 源码不把 CC BY-NC 4.0 权重和数据变成商业可用。

## 关联页面

- [Agentic 操作策略](../methods/agentic-manipulation-policies.md)：技能调用后的结果驱动恢复。
- [智能体规划反馈](../methods/agent-planning-feedback.md)：区分重试同一目标与更换子目标。
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)：物理核验与恢复阶段。

## 参考来源

- [论文全文核对](../../sources/papers/activemoma-arxiv-2612-03729.md)。
- [源码、权重及数据归档](../../sources/repos/activemoma.md)。

## 推荐继续阅读

- [作者项目页](https://activemoma.github.io/) · [LoRA](https://huggingface.co/GammaRobotics/ActiveMoMa) · [失败状态数据](https://huggingface.co/datasets/GammaRobotics/ActiveMoMa-Data)。

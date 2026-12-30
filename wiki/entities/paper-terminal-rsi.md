---
type: entity
tags: [paper, recursive-self-improvement, llm-agents, reinforcement-learning, tencent, nus, umd]
status: complete
updated: 2026-12-31
project_id: terminal-rsi
arxiv: "2610.22192"
project: https://jyyang26.github.io/terminal-rsi/
code: https://github.com/jyyang26/Terminal-RSI
summary: "Terminal-RSI 在终端任务交替使用验证轨迹重写和继承 critic 的策略精炼；四个 Terminal-Bench 套件宏平均成功率由 20.68% 升至 50.58%，没有证明等算力下的递归优势。"
related:
  - ../concepts/recursive-self-improvement.md
  - ../methods/ppo.md
  - ../methods/coding-agent-verification-loops.md
sources:
  - ../../sources/papers/terminal-rsi-arxiv-2610-22192.md
  - ../../sources/repos/terminal-rsi.md
original:
  - ../../sources/papers/terminal-rsi-arxiv-2610-22192.md
---

# Terminal-RSI：通过递归自重写与策略精炼改进终端智能体 / Terminal-RSI: Recursive Self-Improving Terminal Agents via Recursive Self-Rewrite and Policy-Refine

## 一句话定义

把可在受控终端环境重新执行并通过严格验收的经验写回策略，再保留价值模型继续强化学习，两轮交替后得到 Terminal-RSI-27B。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RSR | Recursive Self-Rewrite | 将已验证的发现改写为可复验监督轨迹 |
| RPR | Recursive Policy-Refine | 在继承并校准价值模型后优化策略 |
| TB-GAE | Turn-Boundary Skip-Observation Generalized Advantage Estimation | 按交互轮边界而非观测 token 推进信用分配 |
| FDR | Family Dense Reward | 按任务家族标定部分进展 |
| SPR | Success-Prioritized Reward | 完成优先；部分进展的附加分有界 |
| LHTB | Long-Horizon Terminal-Bench | 长程终端任务，过程得分与完成分别统计 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | [arXiv:2610.22192v3](https://arxiv.org/abs/2610.22192v3)，2026-10-30 修订 |
| 机构 | 腾讯混元前沿团队、新加坡国立大学、马里兰大学学院公园分校、佐治亚大学、印第安纳大学 |
| 底座 | Qwen3.8-27B；论文选择的终版为 RPR-2 第 18 步 |
| 范围 | 软件工程与科学工作流的终端执行，不是机器人或真实部署评测 |

## 为什么重要

解决了两类不同问题：已找到的好解法如何稳定留进策略，以及做了一半的任务如何继续训练到通过完整验收。尤其适合与[递归自我改进](../concepts/recursive-self-improvement.md)里的 harness 改写区分：本论文改变的是策略与价值权重，不等于修改学习规则或让评测器自我批准候选。也可对照[编程智能体验证闭环](../methods/coding-agent-verification-loops.md)理解为什么重跑和独立验收比日志里的完成声明更可靠。

## 核心原理

- **RSR：** 从不同执行框架中发现已通过验证的轨迹，整理成操作纲要、评审后在目标框架重新执行。只有通过验收和泄漏筛查的原生重跑轨迹才监督更新 actor；critic 权重保留。
- **RPR：** 第一轮从预热价值模型起步，第二轮沿用选定的一轮 critic。每轮最初四次更新只训练 critic，随后执行[近端策略优化（PPO）](../methods/ppo.md)。论文保留版第二轮降低 actor 学习率并变更奖励，不能把增益归到单个变化上。
- **信用分配：** TB-GAE 让观测参与上下文而不进入优势递推，保留生成位置各自的价值基线。同一输入链被切成计算块时，需要同时传递后继价值和优势。论文推导、仓库可选实现和主表检查点实际配置是不同证据；作者项目页明确标注报告检查点的 TB-GAE 启用状态未核实。
- **终局奖励：** FDR 以任务家族的常数为分母来缩放语义检查通过数。SPR 把严格完成与饱和的部分分相加，确保失败小于 1、严格成功至少为 1。两者都是终局读出的奖励；不能当作逐动作标签。

## 流程总览

```mermaid
flowchart LR
  Actor["当前策略"] --> Discovery["采样已通过验收的终端轨迹"]
  Discovery --> Replay["重写、评审与独立重跑"]
  Replay --> SFT["RSR：只监督更新 actor"]
  SFT --> Calibration["RPR：先校准 critic"]
  Critic["预热或上一轮选定的 critic"] --> Calibration
  Calibration --> PPO["观测终局奖励后联合优化"]
  PPO --> Retain["保留阶段检查点评估"]
  Retain --> Actor
  Retain --> Critic
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Shell as run_rpr2_spr.sh / common.sh
    participant Driver as train_async.py
    participant Rollout as RolloutManager
    participant Harbor as Harbor rollout 插件
    participant Critic as critic
    participant PolicyWorker as actor
    Shell->>Driver: 启动并加载已准备的模型与任务配置
    Driver->>PolicyWorker: update_weights 同步初始采样权重
    Driver->>Rollout: generate 首批轨迹
    Rollout->>Harbor: generate_rollout 委托沙箱任务采样
    Harbor-->>Rollout: 轨迹与终局检查记录
    Rollout->>Rollout: 奖励后处理 success_smoothed_progress_rewards
    Rollout-->>Driver: 返回当前训练批次
    Driver->>Rollout: 异步提前发出下一批
    Driver->>Critic: async_train 更新价值估计
    opt 超过 critic-only 窗口
        Critic-->>Driver: 价值预测引用
        Driver->>PolicyWorker: async_train 使用当前批次及价值预测
    end
    Driver->>PolicyWorker: 到更新间隔时同步权重
```

时序图仅覆盖固定提交已公开的 RPR-2 实现，未将论文里的 RSR 数据生产步骤画成实际源码。[入口与发布边界](../../sources/repos/terminal-rsi.md)。

## 工程实践

做软件工作流比较时，固定沙箱状态、输入、可见反馈和验收预算；把过程分、严格完成与基础设施错误分开统计。与机器人研发可类比的是验证设计，不是线上控制能力。

## 局限与风险

主表只覆盖一个 27B 底座，三个重复是评测重复而非不同训练种子。SWR100 与训练任务不重叠，不能据此推定所有评测都与预训练仓库无重叠。

## 实验与评测

论文表 2 五个保留版本比较的是三个独立评测的算术平均（Mean@3），不是“任一次做成”：

| 套件 | Qwen3.8-27B 底座 | Terminal-RSI-27B |
|---|---:|---:|
| Terminal-Bench 2.1 | 51.70% | 86.52% |
| Terminal-Bench 3.0 | 0.00% | 16.95% |
| Terminal-Bench 4.0 | 0.00% | 19.84% |
| Terminal-Bench Hard | 31.00% | 79.00% |
| 上述四套宏平均 | 20.68% | 50.58% |
| LHTB 平均过程得分 | 0.21 | 0.37 |
| LHTB 平均严格完成数 | 0/46 | 5/46 |
| SWR100 成功率 | 3.00% | 6.00% |

SWR100 在 RPR-1 已达 6.00%，后两阶段持平。固定 4,352 条轨迹的失败奖励份额从 50.09% 降至 28.72%，只反映重算奖励，不能当成独立训练消融。

## 对比

| 对照维度 | Terminal-RSI-27B（RSR + RPR 两轮交替） | Qwen3.8-27B 底座 / 对照说明 | 论文实测口径（Mean@3） |
|---|---|---|---|
| **Terminal-Bench 四套件宏平均** | **50.58%**（2.1 `86.52%` / 3.0 `16.95%` / 4.0 `19.84%` / Hard `79.00%`） | **20.68%**（2.1 `51.70%` / 3.0 `0.00%` / 4.0 `0.00%` / Hard `31.00%`） | 表 2 五个保留版本三次独立评测算术平均 |
| **LHTB 长程任务与 SWR100** | LHTB 平均过程分 `0.37`、严格完成 `5/46`；SWR100 `6.00%` | LHTB 平均过程分 `0.21`、严格完成 `0/46`；SWR100 `3.00%` | SWR100 在 RPR-1 已达 `6.00%`，后两阶段持平 |
| **vs 直接 PPO 与阶段消融** | 交替监督重写（RSR）与继承 critic 的策略精炼（RPR） | 作者单列历史直接 PPO 对照，但未计入等量总探索与监督成本 | 不能拆解为 TB-GAE、critic 传递或 SPR 单项独立增益 |

## 结论

这是在固定任务和受保护验证器下，围绕同一底座做的有界权重级改进，不能外推为普适递归加速。

- 先看严格交付率，再看过程分；LHTB 的 0.37 不是 37% 完成率。
- 保留检查点的提升无法拆解成 TB-GAE、critic 传递或 SPR 任一项的单独效果；直接 PPO 对照未计入完整等量探索与监督成本。
- 将检测器未覆盖的工程约束写入独立验收；论文跨语言案例即使通过测例，也没有证明满足全部内部架构约束。
- [作者代码](https://github.com/jyyang26/Terminal-RSI)和[最终权重](https://huggingface.co/Teriminal-RSI/Terminal-RSI-27B)已公开；从头运行还缺发布范围之外的 RSR 数据生产链和待核实的完整训练资产。这里未执行模型或训练。

## 参考来源

- [论文 v3 与附录归档](../../sources/papers/terminal-rsi-arxiv-2610-22192.md)
- [官方仓库及权重核查](../../sources/repos/terminal-rsi.md)

## 关联页面

- [Skill2Env](paper-skill2env.md)：从公开技能构造具有独立 Oracle/NOP 门控的终端训练任务，对照固定 benchmark 中的轨迹重写及权重精炼。

- [递归自我改进](../concepts/recursive-self-improvement.md)
- [近端策略优化](../methods/ppo.md)
- [编程智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 推荐继续阅读

- [作者项目页：从轨迹重写到保留检查点](https://jyyang26.github.io/terminal-rsi/)

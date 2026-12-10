---
type: entity
project_id: robota-rsi
tags: [paper, agentic-robotics, robot-use-agent, harness, recursive-self-improvement]
status: complete
updated: 2026-12-10
arxiv: "2612.13193"
project: "https://robota-ai.github.io/robota-rsi/"
summary: "Robota-RSI 用执行反馈修改固定模型的策略文档与工具库，将执行经验固化为原生技能，再用独立副本适配目标任务。"
original: ../../sources/papers/robota-rsi-arxiv-2612-13193.md
sources:
  - ../../sources/papers/robota-rsi-arxiv-2612-13193.md
related:
  - ../methods/robot-agent-harness.md
  - ./robodojo.md
  - ./paper-robowild.md
  - ./paper-pear-robot-use-rl.md
  - ./libero-benchmark.md
---

# Robota-RSI：机器人智能体执行框架的预训练、整合和后训练 | Robota-RSI: Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use Agents

## 一句话定义

NVIDIA 的 Robota-RSI 把[机器人智能体执行框架](../methods/robot-agent-harness.md)当作可反复修改和验证的工件：模型权重固定，改动落在策略说明及可执行工具上；目标任务只改独立副本的策略，保留继承的技能库。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RSI | Recursive Self-Improvement | 基于执行反馈反复修订及评测 |
| RUA | Robot-Use Agent | 通过工具与机器人或仿真器交互的智能体 |
| IK | Inverse Kinematics | 动作前检查逆运动学可达性 |
| RGB | Red, Green, Blue | 多相机视觉输入，与标定和估计深度组合 |

## 为什么重要

单任务提示能修补当前失败，却不一定能跨任务保留有效操作。该研究区分三件事：学共享策略与例程、把反复使用的执行模式做成原生工具、最后只修改目标任务如何调度这些工具。它是 [PEAR](paper-pear-robot-use-rl.md) 一类控制模型的互补方向，不等于对模型继续反向传播。

## 核心原理

1. **预训练：** 用 [RoboDojo](robodojo.md) 匹配布局的调用轨迹和结果，让编码智能体修订一个共享策略与例程库，而不是给每个源任务单独保留成功脚本。
2. **整合：** 把常见感知、运动、验证和恢复程序包成有 JSON 参数约束的原生技能。工具复用感知和运动服务；平台适配器提供采图、状态、运动、夹取和规划，平台配置则记录标定、桌面和夹爪等参数。工具返回状态、关键测量及失败阶段；中间动作留在内部。
3. **后训练：** 为每个目标任务复制已整合的框架；修订策略里的工具选择、顺序与检查，不改继承的共享技能库。真机案例先在双臂 YAM 工作站的数字环境中适配，真实失败回流后再进仿真修改。

```mermaid
flowchart LR
  A["源任务：匹配布局与执行轨迹"] --> B["编码智能体修订共享策略和工具"]
  B --> A
  B --> C["整合：将复用、校验与恢复封装成原生技能"]
  C --> D["固定的共享 Robota-Harness"]
  D --> E["单任务副本：仅修订策略"]
  E --> F["目标任务执行与核验"]
  F --> E
  D --> G["直接迁移骨干，或接入新平台适配器"]
```

## 工程实践

区分「同一个工具库」「同一个策略文档」「同一个平台配置」三种可复用程度。迁移验证应固定任务集、初始布局和各骨干的终止预算，单独报告原生成功、部分任务进度与失败类型。仅在共同成功集合测成本时，同时列出集合大小和各自遗漏，不将费用降幅泛化至所有尝试。

**发布边界：** [官方仓库固定提交 7abbcd1](https://github.com/robota-ai/robota/tree/7abbcd1a169019d2d8bac21ebfa2d770c05ec94b) 只有 README、引用及展示素材；团队列出 42 个原生工具并预告两周后发布实现。未发现可独立运行的工具库、训练循环或权重，本次流程图对应论文方法，不是已核验的源码调用时序。

### 源码运行时序图

**不适用**：官方入口 https://github.com/robota-ai/robota 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 评测与对比

| 设置 | 论文报告 | 阅读边界 |
|---|---|---|
| RoboDojo / Opus 5.5 | 无框架 31/340（9.1%），预训练 131/340（38.5%），整合 168/340（49.4%） | 从 42 项保留 27 项，再加 7 个随机化变体，每配置 10 次。Opus 用开发中见过的布局；整合新增 67 个成功，也丢失 30 个原成功。 |
| 整合的资源变化 | 平均时间 10.12→6.81 分钟，估算模型费 USD 1.266→0.690（−45.5%） | 只统计两种框架都做成的 101 对布局；不是控制器推理时延，且输入增加使总 token 增长。 |
| 跨模型直接复用 | PEAR 2.1%→24.4%，Astra 40.0%→65.3%，Kimi K3.1 Pro 5.6%→25.3% | 不做目标骨干 RSI；服务、上下文或停止预算有差异。不能把跨骨干分差全部归于框架。 |
| [LIBERO-Long](libero-benchmark.md) / Opus 5.5 | 28/50→40/50（56%→80%），模型调用中位数 33→5 | 10 个任务各 5 个未见初态；用新适配器、平台配置，且在开发初态调整过共享工具设置。不是未经平台适配。 |
| [RoboWild](paper-robowild.md) / Mobile ALOHA | 整合版后训练后平均进度 0.488、原生成功 6/40；从头开始 0.293、1/40 | 10 个任务各 30 次策略更新，按开发进度选策略，再每项独立运行 4 次。复用同一设计场景；进度不等于成功率。 |
| 实机 / 双臂 YAM | 演示麻将杠牌后补牌、拼装标志两项任务 | 独立副本在 real-to-sim 中做任务适配，实机失败可回流；报告未给任务成功率或对照分母。 |

## 结论

Robota-RSI 的证据表明，可执行技能的整合能让共享框架比只积累说明与底层例程更有用，同时提供一个可解释的迁移边界。

- 先按同布局测共享框架的增益，再按共同成功集度量执行成本。
- 将可复用的感知、运动和校验置于技能内部，目标任务适配尽量先改调用策略。
- 分开记录迁移骨干、迁移平台和仿真到真机；两项实机演示不能替代统计验证。

## 局限

公开的实验仍以仿真为主。RoboDojo 作者排除 14 项有明显物理或接触设置问题的任务，另排除 1 项未发现物理缺陷的投币任务；并非完整 42 项榜单；RoboWild 的重试与最终评估使用相同设计场景。动作检查、拒绝和后退策略是具体实验工具实现，不是形式安全保证。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [RoboDojo](robodojo.md)
- [RoboWild](paper-robowild.md)
- [PEAR](paper-pear-robot-use-rl.md)
- [LIBERO](libero-benchmark.md)

## 参考来源

- [Robota-RSI 论文、项目页与材料核对](../../sources/papers/robota-rsi-arxiv-2612-13193.md)

## 推荐继续阅读

- [作者项目：框架、结果和真机视频](https://robota-ai.github.io/robota-rsi/)
- [完整论文与附录](https://arxiv.org/html/2612.13193v1)

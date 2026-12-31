---
type: entity
project_id: wisp-weight-space-programming
tags: [paper, robotics, manipulation, umich, samsung]
status: complete
updated: 2026-12-31
arxiv: "2612.29333"
project: https://um-arm-lab.github.io/wisp/
summary: "视觉语言模型在试验间直接写小网络结构与权重，Allegro V5 真机 20 Hz 本地关节与触觉闭环；网球 846 参数、4 次开发试验、独立 30/30 评测。"
original:
  - ../../sources/papers/paper-wisp-weight-space-programming.md
  - ../../sources/sites/wisp-weight-space-programming.md
sources:
  - ../../sources/papers/paper-wisp-weight-space-programming.md
  - ../../sources/sites/wisp-weight-space-programming.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../concepts/tactile-sensing.md
  - ../methods/ppo.md
---

# WISP：直接写权重的灵巧手策略 / WISP: Dexterous Manipulation Policies from Scratch via Weight Space Programming

## 一句话定义

让通用视觉语言模型在试验间生成并修改小神经网络的结构和权重，执行时由该小网络独立进行本地触觉反馈控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WISP | Weight-space Iterative Synthesis of Policies | 在权重空间迭代合成策略 |
| VLM | Vision–Language Model | 试验之间推理、诊断、生成权重 |
| PPO | Proximal Policy Optimization | 使用奖励及梯度优化的强化学习对照 |
| DoF | Degrees of Freedom | Allegro 手具有 16 个自由度 |
| VLA | Vision–Language–Action | 层级系统中常作为预训练低层策略 |
| WAM | World–Action Model | 世界动作模型 |
| CPU | Central Processing Unit | 官方称小网络可在本地 CPU 闭环 |

## 为什么重要

开放式推理的秒级时延不能直接放到每 50 ms 一拍的触觉反馈环中。WISP 将模型生成与执行分开，同时允许 Agent 选择神经网络架构、各输入的响应和内部记忆，而非只能提示现成的策略。

| 核心信息 | 内容 |
|---|---|
| 作者 | Ziqian Wang、Haoyang Wu、Fan Yang、Dmitry Berenson |
| 机构 | 密歇根大学 ARM Lab、三星研究美国（Samsung Research America） |
| 原文 | [arXiv v1](https://arxiv.org/abs/2612.29333v1)，2026-12-17 |
| 项目版 | [官网 PDF](https://um-arm-lab.github.io/wisp/WISP.pdf?v=121971e)，新增附录表 III |
| 代码与权重 | 官网标注待发布（2026-12-31） |

## 核心原理

任务语言（含成功条件）与机器人运动学模型进入 Agent。初次没有动作记录，Agent 在数值沙盒中依靠已有知识构造网络；每次执行后读侧视图像、状态和动作历史，推断失败原因并计算新权重。沙盒允许数值计算、正逆运动学和规划，但不允许用内部仿真或梯度拟合权重。没有向 Agent 提供标量奖励或外部成功标签，不意味着任务没有明确成功条件。快环仅使用关节测量、指尖触觉与历史/内部状态，不查询 VLM、不接相机。

```mermaid
flowchart LR
  A["任务语言和运动学"] --> B["VLM 推理 + 数值沙盒"]
  B --> C["新网络结构与权重"]
  C --> D["本地小网络：20 Hz"]
  E["关节测量与指尖触觉"] --> D
  D --> F["16 个关节目标"]
  F --> G["Allegro V5 手"]
  G --> E
  G --> H["试验录像与传感轨迹"]
  H -->|试验结束后| B
```

### 真机接口与网络大小

官方网站公开的网球 prompt 给出如下接口，**并非已公开的源码**：

- 16 自由度 Allegro V5 B 右手；控制策略每 50 ms 更新，由操作者进行试验重置、放球和启停。
- 网络输入由观察窗口与可选内部记忆组成；输出维度为 16 加上记忆槽数。先截断网络输出至 ±1，前 16 维除以 24 作为关节目标增量，并限制关节范围。剩余输出除以 8，用于有界累积记忆；记忆初始为零。
- 角度增量单位按弧度计，20 Hz × 1/24 rad 换算约 47.75°/s，与 prompt 中关节参考限速一致。该接口输出**角度目标增量而不是绝对力矩**。未公开各传感字段的完整索引，不能凭输入维度补写。

项目版 PDF 附录表 III 公布最终网络（包含权重与偏置）：

| 真机任务 | 层宽（输入至输出） | 参数数 |
|---|---|---:|
| 网球旋转 | 46→18 | 846 |
| PVC 管旋转 | 45→79→17 | 4,994 |
| 螺丝刀旋转 | 45→215→64→17 | 24,819 |
| 螺丝刀对准 | 45→50→64→17 | 6,669 |
| 螺母对准并旋入 | 45→190→64→17 | 22,069 |
| 开瓶盖 | 45→78→17 | 4,931 |

独立重算相邻仿射层参数总量 $\sum_i (d_i+1)d_{i+1}$：六项均吻合。网球 846 个参数是一层仿射映射（46×18+18）；结构虽公开，具体矩阵与传感索引并未发布。按网球接口定义推断其 18 维输出可分为 16 个关节增量 + 2 个记忆更新，但完整实现仍待核对。

## 源码运行时序图

**不适用**（截至 2026-12-31 官方项目页明确 Code Coming soon）。公开 prompt 提到 `save_network()`、`run_trial()`、`view_trial()`；仅能用作接口线索，尚无可核实的代码调用链、网络权重或执行器驱动实现。

## 实验与评测

### 仿真：开发试验数、最终成功率和旋转量

论文表 I：WISP 与 ASPIRE 分别独立启动 10 次 session，每次最多 32 次开发试验，最终冻结策略在相同的 16 个留出起始条件上评估，因此每种方法/条件为 160 个评估 rollout；每个 20 秒、400 控制步（20 Hz）。

| 任务 | WISP / ASPIRE / PPO 开发 rollout | WISP / ASPIRE / PPO 成功率 | WISP / ASPIRE / PPO 平均旋转（rad） |
|---|---|---|---|
| 网球 | 32 / 29.1 / 154,941 | 67.50% / 38.75% / 68.75% | 9.71 / 5.87 / 17.59 |
| 螺母 | 27.8 / 23.2 / 20,480 | 97.50% / 88.13% / 100% | 22.33 / 15.80 / 21.59 |
| 螺丝刀旋转 | 30.8 / 18.6 / 275,594 | 88.13% / 60.00% / 87.50% | 19.00 / 7.91 / 15.64 |
| 网球有扰动 | 32 / 28.5 / 未报告 | 71.88% / 30.00% / 未报告 | 8.93 / 3.75 / 未报告 |

同一个 Astra 6.3 VLM、相同观测用于 WISP 和 ASPIRE；PPO（oracle）有模拟器真值作为训练信号，取达到相近成功率的最早保存 checkpoint 的累计训练 rollout。螺丝刀 WISP 88.13% 对应约 141/160（PPO 87.50% 为 140/160），275,594/30.8≈8,948 是**交互次数比**，不是计算加速比。网球虽然成功率近似，WISP 的平均转角明显较小。扰动在开发和评估均包含，并非未知扰动的零样本泛化。

### 真机：各任务独立合成策略

| 任务 | 开发试验 | 开发耗时（min） | 冻结策略独立评测 |
|---|---:|---:|---:|
| 对准螺丝刀 | 13 | 20 | 11/30 |
| 转动螺丝刀 | 11 | 15 | 26/30 |
| 对准并旋入螺母 | 7 | 8 | 30/30 |
| 开瓶盖 | 2 | 11 | 30/30 |
| 掌内旋转网球 | 4 | 3.3 | 30/30 |
| 旋转 PVC 管 | 9 | 15 | 17/30 |

表 II 耗时包含 Agent 推理、机器人运行和重置，排除 30 次最终评估。真机网球在公开 prompt 中要求保持球满 20 秒且净顺时针至少一整圈（仿真为半圈），开发预算 20 次，实际用 4 次。三个 30/30 来自各自冻结的最终策略，不是 30 次独立从零合成。没有公布每次采集的完整 trace 或重复合成成功率。

## 与其他工作对比

| 方法 | Agent 下传内容 | 执行期反馈 |
|---|---|---|
| 逐拍 Agent | 当前动作 | 每拍查询大模型 |
| Agent + 预训练 VLA/WAM | 高层指令或子目标 | 冻结低层策略 |
| ASPIRE/Code-as-Policy | 可运行控制程序 | 本地规则与传感反馈 |
| WISP | 新网络结构、权重及偏置 | 20 Hz 本地关节和触觉，Agent 仅试验间介入 |

## 结论

**低延迟权重空间编程的价值是利用模型先验产生可独立闭环的小策略，而非让大模型在控制周期内无限加速。**

1. 网球最终仅 846 参数，说明网络复杂度未必主导简单任务；实际权重未公开。
2. 4 次开发与 30 次评估是不同统计对象，不能算作 4 次独立技能复现。
3. 约 8,948 倍交互次数比仅对应螺丝刀仿真及特定 PPO checkpoint 选择，不等于端到端耗时或能耗收益。
4. 20 Hz 是案例策略更新频率，未报告电机内环、端到端抖动或每步延迟分布。
5. 口头任务目标不是外部训练奖励；数字工具与运动学先验仍构成任务输入及约束。

## 工程实践

在已有模拟或限幅的实验环境，分别测权重生成耗时、每次试验耗时、关节目标速率、推理尾延迟和留出场景成功率。需在完成网络接口的版本管理、输入字段核验和独立安全约束之后才讨论部署。本文不提供官方可运行策略，不将参数统计重算等同于复现。

## 局限与风险

现阶段只验证短时、可在无实时相机输入情形下处理的接触任务；物体位置在试验间从图像被编码进权重，执行中改变布局可能失败。官网只报告最终人工重置下的固定策略评估，也未证实跨本体泛化、高速动态接球、长时程自动任务串联。完整源码、网络矩阵、输入索引与试验原始记录未发布。

## 关联页面

- [Agentic Manipulation Policies](../methods/agentic-manipulation-policies.md)
- [触觉感知](../concepts/tactile-sensing.md)
- [PPO](../methods/ppo.md)
- [接触操作纵深路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [原论文归档](../../sources/papers/paper-wisp-weight-space-programming.md)
- [官方项目页核读与开放边界](../../sources/sites/wisp-weight-space-programming.md)
- [arXiv v1](https://arxiv.org/abs/2612.29333v1)
- [项目版 PDF 与附录表 III](https://um-arm-lab.github.io/wisp/WISP.pdf?v=121971e)

## 推荐继续阅读

- [官方项目页与完整表格](https://um-arm-lab.github.io/wisp/)

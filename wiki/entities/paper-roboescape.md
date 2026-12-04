---
type: entity
project_id: roboescape
arxiv: "2612.02012"
project: https://fudancvl.github.io/robotics/roboescape/
code: https://github.com/FudanCVL/RoboEscape
status: complete
updated: 2026-12-04
tags: [paper, benchmark, agent, manipulation, fudan, tsinghua, meituan]
summary: "把可复用机关组合成逃生室，先求符号解、再在 Isaac Sim 中验证，最后用仿真状态评估机器人智能体的长程完成度和失败原因。"
original:
  - ../../sources/papers/roboescape_arxiv_2612_02012.md
sources:
  - ../../sources/papers/roboescape_arxiv_2612_02012.md
  - ../../sources/sites/roboescape.md
  - ../../sources/repos/fudancvl_roboescape.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/manipulation.md
---

# RoboEscape：为长程机器人智能体生成可验证的逃生室 | RoboEscape: Generating Verifiable Escape Rooms for Long-Horizon Robot-Use Agents

## 一句话定义

RoboEscape 在同一长程任务中测试探索、记忆、移动与接触操作，并用符号可达性和物理状态区分尚可恢复和已经无法完成的回合。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RUA | Robot-Use Agent | 通过机器人接口执行任务的智能体 |
| BFS | Breadth-First Search | 搜索最短符号参考计划 |
| USD | Universal Scene Description | 物理场景组装所用的场景描述 |
| RGB | Red, Green, Blue | 智能体读取的机载彩色图像 |

## 为什么重要

机器人逃脱任务既要找到线索，也要维持可执行的操作顺序。符号可解性与物理回放分别排查逻辑死锁和仿真交互失败，避免把坏关卡误判成策略能力差。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 复旦大学、清华大学、美团 |
| 原文 | [arXiv:2612.02012v1](https://arxiv.org/html/2612.02012v1)，2026-12-01 提交 |
| 环境 | Isaac Sim 5.1；PandaOmron 单臂移动操作平台 |
| 规模 | 100 个通过验证的关卡，五档各 20 个；11 个模型、560 次计分尝试 |

## 核心原理

1. **先生成可解任务。** 从出口所需条件反向递归地产生机关和线索，优先把开门要用的前置物件放在前序可达房间。机关库定义 61 种符号单元，其中 55 种有物理模板，横跨 21 类机关。广度优先搜索给出最短参考计划。
2. **再证明场景可执行。** 通过容量检查与线索审查的草案被组装为 USD 场景；参考控制器要在 Isaac Sim 成功逃脱，并通过接触穿透、抓取和支撑间隙、碰撞体等入库检查。符号有解并不自动意味着物理可执行。
3. **按物理状态评分。** 评测智能体只读三路机载 RGB、本体状态与篮中匿名标识，不读地图或物体真值。机器人要让整个底盘到达外部、按确认键、保持过门合法且最大倾角不超过 20°，不是调用 `finish` 就算成功。中途失败按终态到目标的最短剩余计划衡量进度；符号已无解时得 0。

```mermaid
flowchart LR
  A["出口条件与参数化机关"] --> B["反向组合房间及线索"]
  B --> C["BFS 求解与场景容量检查"]
  C --> D["线索审查并生成 USD 场景"]
  D --> E["Isaac Sim 参考控制器试跑"]
  E --> F["成功且通过物理检查"]
  F --> G["冻结关卡交给被测智能体"]
  G --> H["物理状态转为符号状态"]
  H --> I["逃脱、进度与失败类型"]
```

## 源码运行时序图

官方入口 `scripts.evaluate` 按关卡启动 `roboescape.serve` 并等待就绪，再启动选定的智能体适配器。图中为该评测路径，不是训练流程。

```mermaid
sequenceDiagram
  participant V as scripts.evaluate
  participant S as roboescape.serve
  participant H as agents harness
  participant P as Isaac Sim
  V->>S: 启动关卡服务和工具预算
  S->>P: 构建关卡和 PandaOmron
  V->>H: 启动所选适配器
  loop 回合执行
    H->>S: 请求观测或执行机器人动作
    S->>P: 渲染相机或推进物理
    P-->>S: 图像与物理状态
    S-->>H: 返回结果并记录动作
  end
  S-->>V: 写出 verdict.json
  V->>V: 汇总回合结果
```

## 工程实践与评测

| 项目 | 作者报告 | 如何解读 |
|---|---:|---|
| Basic 单房间最高 | 12/20（60%） | 三个配置并列；全部 11 个模型都覆盖这 20 关 |
| 多房间最高 | 15/80（18.8%） | 只有四个模型完成全部 80 关；第二名 13/80，配对差异未显著 |
| 物理验证入库 | 63/98 | 指生成漏斗里达到 Isaac Sim 的草案最终通过物理准入，不是评测成功率 |
| 机关瓶颈 | 已满足前置条件的按键 199/221；槽位放置 31/87 | 实例数是满足前置条件的次数，不是回合数；不同模型和关卡贡献不均 |

跟 [具身智能体评测](../methods/embodied-agent-benchmarking.md) 的通用组织结合时，应同时记录成功、进度、失败归因及调用量，并把 [机器人智能体执行框架](../methods/robot-agent-harness.md) 的底层工具、上下文压缩与模型推理预算视为评测条件。具备规划能力不代表可以恢复失手掉落、错误使用单向门或不正确的物件插入。

## 与其他基准对比

[EmbodiedExploreGym](./paper-embodied-explore-gym.md) 在可配置场景中考察探索、记忆和任务规划；RoboEscape 额外用符号求解与物理回放验证机关链的可解性，并记录不可逆失败。两者的任务和控制接口不同，成功率不能直接横向排名。

## 局限与风险

- 只验证单一种类的仿真移动操作平台，参考控制器过关并不意味着真机或人类遥操作可复现。
- 每个模型和关卡仅一次计分，适配器和推理设置也不同，不能把结果解释成模型独立能力或多次试跑后的稳定性。
- [官方仓库](https://github.com/FudanCVL/RoboEscape/tree/3dd809206a3cfd6d7e3f17fd32c1028b47d52246) 提供生成、求解、工具服务、评测和分析代码。官方声明在 [Hugging Face](https://huggingface.co/datasets/FudanCVL/RoboEscape) 发布关卡及 560 次已计分尝试；本次未下载全量数据，也未运行 Isaac Sim。第三方资产须按各自许可取得。

## 结论

可解性验证和失败诊断比单一逃脱率更有用，但不能代替真机验证。

- 先用 Basic 关卡分辨感知、抓取和接触操作的瓶颈，再比较长程探索。
- 在同一模型与框架下分开报告可恢复失败、物理故障和不可逆困住。
- 比较框架前固定关卡、工具接口和预算，必要时用重复试验估计波动。

## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [机器人操作任务](../tasks/manipulation.md)
- [具身大模型评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [论文全文归档](../../sources/papers/roboescape_arxiv_2612_02012.md) · [官网与数据入口](../../sources/sites/roboescape.md) · [源码归档](../../sources/repos/fudancvl_roboescape.md)

## 推荐继续阅读

- [原文与实验附录](https://arxiv.org/abs/2612.02012v1)

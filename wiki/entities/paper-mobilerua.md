---
type: entity
project_id: mobilerua
arxiv: "2612.14377"
project: https://kaname-madoka18.github.io/mobilerua-page/
code: https://github.com/kaname-madoka18/MobileRUA
tags: [paper, pku, tsinghua, hku, hkust-gz, sysu, agentic, mobile-manipulation]
institutions: [pku, tsinghua, hku, hkust-gz, sysu]
status: complete
updated: 2026-12-11
summary: "MobileRUA 将在线空间提示、离线语言先验和两级原语组成跨房间移动操作闭环；两套仿真基准的轨迹目录均公开。"
original:
  - ../../sources/papers/mobilerua-arxiv-2612-14377.md
sources:
  - ../../sources/papers/mobilerua-arxiv-2612-14377.md
  - ../../sources/repos/mobilerua.md
  - ../../sources/datasets/mobilerua-dataset.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/loco-manipulation.md
  - ./behavior-1k.md
---

# MobileRUA：家庭移动操作的智能体框架 | MobileRUA: An Agent Framework for Household Mobile Manipulation

## 一句话定义

将跨房间找物、站位调整与双臂操作放进同一个闭环：多模态模型在决策边界选择原语，低层执行器完成动作，再把结果带回下一轮。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 通过工具调用控制机器人的智能体 |
| TSDF | Truncated Signed Distance Field | 在线融合的局部三维距离表示 |
| BEV | Bird’s-Eye View | 俯视空间布局提示 |
| RAB | RobotAgentBench | 按五类能力聚合的仿真评测 |

## 为什么重要

同一张第一视角图既难表达跨房间布局，也不容易判断手臂是否够得着。将全局地图、局部可达性与原语反馈同时交给上层，可以减少让模型逐步发低层指令的开销，但不能消除模型等待。

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 北京大学、清华大学、香港大学、香港科技大学（广州）、中国科学院、中山大学 |
| 发表 | arXiv v1，2026-12-09 |
| 平台 | BEHAVIOR-1K 仿真 Galaxea R1 Pro v2；RobotAgentBench 仿真智元 G1，非宇树 G1 |

## 核心原理

- **看全局也看局部：** BEHAVIOR-1K 用 ORB-SLAM3 RGB-D 里程计与在线 TSDF 提供俯视布局，头视角可达性掩码帮助选站位和操作臂。RobotAgentBench 则使用测得的底座位姿，房间任务采用基准按视锥揭示的二维地图，不能把两者当作同一套建图链路。离线语言先验描述房间连接、候选物体和任务提示，不等于系统从完全未知房屋起步。
- **目标层与运动层分工：** 目标层包办较长的导航或操作步骤，运动层用于微调底盘、躯干、末端与局部恢复。上层处理何时切换，两级共用 [执行框架](../methods/robot-agent-harness.md)，而不是按任务 ID 切换不同模型。
- **评测不是混算一个成功率：** [具身智能体评测](../methods/embodied-agent-benchmarking.md)应同时报告进度、完成率和预算；两套仿真各有协议。

## 流程总览

```mermaid
flowchart LR
    Obs["RGB-D 与当前机器人状态"] --> Spatial["在线地图、可达性与局部预览"]
    Prior["离线语言先验"] --> Policy["多模态模型：事件触发决策"]
    Spatial --> Policy
    Policy --> Choice["目标级或运动级原语"]
    Choice --> Native["规划与底层动作执行"]
    Native --> Obs
    Native --> Result["原语状态与基准原生评分"]
    Result --> Policy
```

## 源码运行时序图

下图核对官方 [2032d6f](https://github.com/kaname-madoka18/MobileRUA/tree/2032d6ffc6e2a29ed59de3e0ade7b83d275e0ad7) 的 B1K 路径，不代替 RAB 执行链或实际测试。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as runtime.b1k.cli
    participant Run as runner.drive_job
    participant Sim as BEHAVIOR 仿真 worker
    participant Agent as agent.decide
    CLI->>Run: prepare 后 run
    Run->>Sim: 启动原生评测回合
    loop 到达观测边界且回合仍运行
        Sim-->>Run: 当前观测与上一原语结果
        Run->>Run: snapshot_boundary 固化观测
        Run->>Agent: 发送图像、状态和反馈
        Agent-->>Run: 返回候选原语
        Run->>Sim: 通过校验及观测版本检查后提交
        Sim->>Sim: 规划、仿真步进、记录结果
    end
    Sim-->>Run: 原生终局结果
    Run-->>CLI: collect 汇总回合指标
```

## 实验与评测

| 设置 | 主结果 | 口径 |
| --- | --- | --- |
| BEHAVIOR-1K 全表 | Q-score 0.5485；42/100 成功 | 各任务一个公开实例回合；RoboHarness V2 为 0.4572 / 26%，HiPhys-RSI 为 0.6828 / 48.2% |
| RobotAgentBench | GPT-6.2-sol 五维平均 70.49；Codex / Astra 6.2 为 62.3 | 37 个任务、100 个回合，先逐任务聚合；不是 70.49% 成功率 |
| B1K 前 20 任务消融 | 全框架 0.6448；只保留目标层 0.4139；只保留运动层 0.5782 | 两层并用较纯运动层少 34.5% 决策调用，不能代表其他 80 项 |

表 3 中，MobileRUA 的主要优势是发现能力（90.7 对 42.2）；推理同为 100.0，但操作（50.1 对 64.7）和恢复（64.7 对 66.9）低于 Codex / Astra 6.2。总分领先不等于各项都更强。

## 结论

1. 两级原语减少调用次数的代价对比应看同一 20 项消融，不用全表结果代替。
2. **30 Hz 是仿真动作执行，不是模型反应。** B1K 平均每回合 170.7 分钟，其中 128.2 分钟等待模型；29 个回合撞到墙钟上限。
3. **把 200 行读成评测索引。** 可用两个 CSV 复算结果，不能把它当作训练示范的规模或真机验证。

## 工程实践

先读取公开回合索引并核对聚合，再选择单个回合做重放。BEHAVIOR-1K 联机评测另需 cuRobo、ORB-SLAM3 RGB-D 运行时和上游资产；RobotAgentBench 另需其原生资产与 SAM3 服务。在线评测需要模型接入与对应许可；重放原语不等于在线模型重新决策。

## 局限与风险

两项主结果均来自仿真；没有视觉丢失、未知家庭环境或真机接触力的可靠性证明。接触与复杂几何物体仍可能失败。发布物没有随附上游受限场景。

## 与其他工作的对比

| 对比维度 | MobileRUA（本文，arXiv:2612.14377） | RoboHarness V2（BEHAVIOR-1K 对照） | HiPhys-RSI（BEHAVIOR-1K 对照） | 仅保留单一原语层消融（B1K 前 20 任务） |
|---|---|---|---|---|
| **架构设计** | **目标层 + 运动层两级原语**驱动 BEHAVIOR 仿真与 RobotAgentBench | 通用机器人 agent harness 基线 | 物理分层自改进基线 | 仅保留目标层（0.4139）或仅保留运动层（0.5782） |
| **BEHAVIOR-1K 表现** | 全表 Q-score **0.5485**（42/100 成功）；前 20 任务 **0.6448** | 全表 Q-score **0.4572**（26% 成功） | 全表 Q-score **0.6828**（48.2% 成功） | 两级并用较纯运动层减少 **34.5%** 决策调用 |
| **边界与可复核性** | 附 200 行回合索引 CSV 可复算；等待模型占每回合 170.7 分钟中的 128.2 分钟 | 各自公开评测协议 | 面向不同训练/物理交互假设 | 仅在仿真验证，缺真机接触力闭环证明 |

## 关联页面

- [GroundedRUA](paper-groundedrua.md)：移动操作的局部可行性与偏差诊断，保障累计物理进度。

- [Robot Agent Harness](../methods/robot-agent-harness.md) · [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [移动操作](../tasks/loco-manipulation.md) · [BEHAVIOR-1K](./behavior-1k.md)

## 参考来源

- [论文全文核对](../../sources/papers/mobilerua-arxiv-2612-14377.md) · [官方源码核查](../../sources/repos/mobilerua.md) · [数据索引复算](../../sources/datasets/mobilerua-dataset.md)

## 推荐继续阅读

- [官方项目页与演示](https://kaname-madoka18.github.io/mobilerua-page/) · [评测数据卡](https://huggingface.co/datasets/MobileRUA/MobileRUA-Dataset)

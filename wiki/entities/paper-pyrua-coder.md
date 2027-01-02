---
type: entity
project_id: pyrua-coder-1-0
tags: [paper, robot-use-agent, manipulation, reinforcement-learning, sim2real, pku, nvidia]
status: complete
updated: 2027-01-02
arxiv: "2612.17172"
project: https://dagroup-pku.github.io/PyRUA-Lean/coder/
code: https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder
summary: "在仿真中后训练 27B 智能体，以带行间注释的 Python 操作机器人，在未见双臂真机上验证。"
original: ../../sources/papers/pyrua_coder_arxiv_2612_17172.md
sources:
  - ../../sources/repos/pyrua_coder_harness_20261212.md
  - ../../sources/papers/pyrua_coder_arxiv_2612_17172.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/sim2real-transfer-workflow.md
  - ./paper-pyrua-dex.md
authors:
  - "Ruiyang Si"
  - "Guodong Lv"
  - "Jiayu Huang"
  - "Haoqing Wang"
  - "Xiaoyi Zhang"
  - "Kewei Zhang"
  - "Feixiang Ruan"
  - "Yintianrun Zhang"
  - "Yufan Deng"
  - "Yichen Liu"
  - "Xu Huang"
  - "Ye Huang"
  - "Yihao Zhang"
  - "Hao Chen"
  - "Shukai Gong"
  - "Duomin Wang"
  - "Haiwen Feng"
  - "Xiuyu Li"
  - "Zhen Dong"
  - "Daquan Zhou"
---

# PyRUA-Coder 1.0：面向实时开放世界操作的机器人使用智能体 | PyRUA-Coder 1.0: Towards a Real-Time Open-World Robot-Use Agent

> 署名核对（2027-01-02）：[arXiv:2612.17172v1 作者元数据](https://arxiv.org/abs/2612.17172v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

27B 策略每轮生成一个可执行 Python 单元，用行间注释保留代码没有表达的任务目标、检查依据或失败上下文。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 通过机器人接口闭环执行任务的智能体 |
| RCR | Residual Contextual Reasoning | 用行间注释保留程序未表达的任务上下文 |
| EEF | End Effector | 机械臂末端执行器 |
| SFT | Supervised Fine-Tuning | 用教师轨迹监督微调 |
| GRPO | Group Relative Policy Optimization | 论文所用在线强化学习算法 |

## 为什么重要

程序本身能表达坐标变换、动作依赖和顺序，注释只保留后续决策需要但代码没写明的信息。换机体时替换相机、基座、夹爪等参数，不代表无需标定。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 北京大学 DAGroup、NVIDIA、Magenta Labs, Impossible Inc. |

## 核心原理

教师在 LIBERO 与 RoboDojo 生成 2,048 条均衡成功轨迹。Qwen3.8-27B 先蒸馏带注释的程序，再在同两套仿真中以稀疏二值奖励做在线 GRPO。统一接口支持只观察、发单条末端命令或打包多条，持久 Python 会话保留测量值和辅助函数。27B 配置仍依赖分割、度量深度和相机标定。训练时策略须自己声明完成，评分另用基准判据。

## 流程总览

```mermaid
flowchart LR
    A["两套仿真中的教师成功轨迹"] --> B["监督微调：代码与行间注释"]
    B --> C["仿真在线强化学习"]
    C --> D["结合机体卡片、当前观测与会话状态"]
    D --> E["生成并执行带注释的 Python"]
    E -->|图像和接口返回值| D
```

## 源码运行时序图

按 2026-12-12 发布的 [Coder 分支固定提交 `362ed7e4`](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/362ed7e4421d0d3941fb07cf1d731a6f77c00a85) 静态走读。这里只画 LIBERO 的公开评测路径，不把官方托管端当作可本地复现的模型服务。

```mermaid
sequenceDiagram
    participant Runner as eval/run.py
    participant Session as pyrualean.play
    participant Client as openai_runtime
    participant Remote as 官方 27B API
    participant Station as 本地 LIBERO 与 Robot API
    Runner->>Session: 按任务和种子启动评测回合
    Session->>Station: 初始化仿真并取观测
    Session->>Client: 传入机体说明和会话
    loop 决策轮
        Client->>Remote: 提交观测和已有上下文
        Remote-->>Client: 返回工具调用与可用计时
        Client->>Station: 在本地执行受约束的机器人操作
        Station-->>Client: 返回动作和观测结果
    end
    Session-->>Runner: 记录评测结果与结束状态
```

## 评测与结果

| 设置 | 作者报告 | 解读边界 |
|---|---|---|
| 五项仿真对比 PEAR | 每回合生成 token 约为对方的 1/18 至 1/45 | 对方采用其接口与推理配置；不能把节省全部归因于注释 |
| 同数据的 SFT 消融 | 加注释后 RoboTwin 2.0 从 42.0% 到 48.6%，RoboLab-120 从 40.4% 到 52.5% | 不是完整 RL 配置的成绩；两者都成功的回合中，带注释版反而生成更多 token |
| 完整模型零样本仿真 | RoboTwin 2.0 57.1%，RoboLab-120 61.2% | RoboTwin 是 50 任务的 245 个有效回合，表 5 对照 15.0% 来自不同试验规模 |
| 未见双臂 Franka FR3 | 图片叠积木 7/10、杂物堆找玩具 8/10 | 每次人工复位；按录像终态评分，不采信模型自报 |
| 模型服务 | 单张 48 GB RTX 4090 上，LIBERO 平均 0.91 秒/生成轮 | 不是低层控制周期；两项真机任务成功回合平均用时 99.6 秒与 108.8 秒 |

## 工程实践

迁移先查坐标系、标定和不可达返回；分别计量模型生成、代码执行和机械臂到位。单独统计保护停机、执行回退与误报完成。官方 API 可返回排队耗时和模型推理耗时；网络耗时是客户端估算值，不是仿真步时。托管推理会上传回合图像，复现时只使用获授权数据。

## 局限与风险

真机仅验证一套工作站，重复成绩样本小；严重遮挡、反光表面与标定漂移尚未系统测试。已公开 Apache-2.0 评测 harness 和托管 27B API，未公开该 27B 模型权重、训练代码及数据、真机工作站实现或论文中的 FP8 服务栈。旧 4B 权重仍不等于此版本。本次未申请 API 密钥，也未运行模型、仿真或真机。

## 对比与选型

与同规模显式推理智能体的整套系统对比说明 token 和延迟差异；同轨迹的纯代码与加注释消融更适合衡量 RCR 本身。

## 结论

代码使不同粒度的动作和上下文共存；公开数字支持特定评测下的效率和迁移，不说明任意机体或场景已可靠运行。

- 比较 RCR 消融时固定训练轨迹和训练阶段。
- 分别记录生成轮次、执行时长与整任务时长。
- 换机体先验证标定和低层动作接口。

## 关联页面

- [机器人使用智能体](../concepts/robot-use-agent.md) · [执行框架](../methods/robot-agent-harness.md) · [仿真到实机](../methods/sim2real-transfer-workflow.md) · [PyRUA-Dex](./paper-pyrua-dex.md)

- [纵深路线](../../roadmap/depth-vla.md)

## 参考来源

- [官方 harness 与托管边界核对](../../sources/repos/pyrua_coder_harness_20261212.md)
- [论文全文与发布核对](../../sources/papers/pyrua_coder_arxiv_2612_17172.md)

## 推荐继续阅读

- [作者项目主页](https://dagroup-pku.github.io/PyRUA-Lean/coder/)

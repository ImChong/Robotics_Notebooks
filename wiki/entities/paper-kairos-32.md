---
type: entity
tags: [paper, world-action-models, manipulation, egocentric-video, ace-robotics]
status: complete
updated: 2027-01-02
project_id: kairos-32
arxiv: "2612.00978"
project: https://kairos-agi.github.io/kairos32_website/
code: https://github.com/kairos-agi/kairos32
summary: "Kairos 3.2 用多粒度指令树、潜动作及 OmniUAS 预训练可转向的世界–动作模型；200K 小时是论文的第一人称预训练规模，公开 Kairos-Data 为 26K+ 小时混合视频。"
related:
  - ./paper-kairos-native-world-model-stack.md
  - ../concepts/world-action-models.md
  - ../tasks/loco-manipulation.md
sources:
  - ../../sources/papers/kairos-32-arxiv-2612-00978.md
  - ../../sources/repos/kairos-32.md
original:
  - ../../sources/papers/kairos-32-arxiv-2612-00978.md
authors:
  - "Shan You"
  - "Fei Wang"
  - "Wenhao Li"
  - "Ruixuan Zhang"
  - "Feng Lv"
  - "Qiming Zhang"
  - "Pu Li"
  - "Zheng Zhang"
  - "Zeyu Liu"
  - "Yuwei Zhang"
  - "Kangkang Zhu"
  - "Zhi Tao"
  - "Cong Wan"
  - "Zhisheng Zheng"
  - "Qiao Tang"
  - "Ziyi Zhang"
  - "Qiang Wu"
  - "Xiaoming Wu"
  - "Xuzeng Fan"
  - "Shaopeng Yin"
  - "Bixuan Jin"
  - "Xiu Su"
  - "Tao Huang"
  - "Chen Change Loy"
  - "Dacheng Tao"
  - "Xiaogang Wang"
---

# Kairos 3.2：以指令可转向性扩展世界–动作预训练 / Kairos3.2: Steerability-Centric Scaling of World-Action Pretraining for Reliable Embodied Agents

> 署名核对（2027-01-02）：[arXiv:2612.00978v1 作者元数据](https://arxiv.org/abs/2612.00978v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

让同一个执行模型能按整任务、子任务乃至原子动作指令出动作，并在上层要求变化时切换，而不只会从头到尾照最初的提示完成一个回合。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World-Action Model | 将视频未来与机器人动作关联的执行模型 |
| OmniUAS | Omni Unified Action Space | 256 维带有效槽位掩码的统一动作接口 |
| MoT | Mixture of Transformers | 视频与动作分支内外的选择性共享 |
| DiT | Diffusion Transformer | 以 Transformer 进行扩散或流式生成 |
| JiL | Judgment-in-the-Loop | 在关键时刻才调用推理规划器的实验系统 |
| NTP | Normalized Task Progress | 按里程碑衡量的进度，不是全程成功率 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 报告 | [arXiv:2612.00978v1](https://arxiv.org/abs/2612.00978v1)，2026-12-01 |
| 机构 | Kairos Team（官方权重及数据由 ACERobotics 发布） |
| 发布 | [作者技术页](https://kairos-agi.github.io/kairos32_website/) · [代码](https://github.com/kairos-agi/kairos32) · [模型与数据合集](https://huggingface.co/collections/ACERobotics/kairos32) |
| 版本身份 | 独立技术报告；[早期 Kairos](paper-kairos-native-world-model-stack.md) 的 2606.16533 不重命名为本版本。 |

## 为什么重要

对于[世界–动作模型](../concepts/world-action-models.md)，生成可行的轨迹与接受上层纠正是两个问题。Kairos 3.2 把跨粒度指令服从作为预训练目标，再通过[移动操作](../tasks/loco-manipulation.md)和独立仿真套件检验，避免只用一次性整任务提示测“能不能做”。

## 核心原理

- **理解监督：** 将视频切成有起止区间的多层节点，同一段动作可以同时对应局部动作、子任务和整任务。训练选择的指令粒度与执行窗口匹配，而不是给所有片段一个回合级标签。
- **执行监督：** CD-LAM 一类潜动作信号从无标签视频提供 32 维运动先验；OmniUAS 用 256 个字段槽、掩码和统一时间语义连接不同机器人或人体动作。潜表示不是可直接下发的电机命令。
- **Latent2Real：** 外层视频与动作分支协同，动作分支内再共享潜动作与实体动作的部分计算。单次视频前瞻为动作提供缓存特征，动作分支联合去噪。与此不同，额外的动作条件世界模型预测不同候选动作的后果用于重排序，不改变模型权重。

## 流程总览

```mermaid
flowchart LR
    Video["第一人称视频与机器人示范"] --> Tree["指令树：时间片段对齐多粒度指令"]
    Video --> Latent["32 维潜动作监督"]
    Video --> UAS["256 维 OmniUAS + 有效字段掩码"]
    Tree --> Train["Latent2Real 预训练和目标平台适配"]
    Latent --> Train
    UAS --> Train
    Train --> Exec["执行器：单次视频特征 + 动作共去噪"]
    Planner["上层可更新当前指令"] --> Exec
    Exec --> Chunk["原生动作块或候选动作块重排序"]
    Chunk --> Env["执行选定前缀并刷新观测"]
    Env --> Planner
    Env --> Exec
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Example as Base LIBERO run.py
    participant Fixture as windows.npz / prompts.json
    participant Policy as KairosPolicy
    participant WamPipe as predict_action_chunk / model.pipe
    Example->>Fixture: 读取 32 个固定观测窗与指令
    Fixture-->>Example: 双视角 RGB、末端状态与目标动作
    Example->>Policy: predict 只输入初始观测、状态和指令
    Policy->>Policy: 拼接画面并编码带掩码的 OmniUAS
    Policy->>WamPipe: 推理生成动作块
    WamPipe-->>Policy: 返回归一化 UAS 动作
    Policy->>Policy: decode 反归一化并恢复平台坐标与字段
    Policy-->>Example: 36 步末端与夹爪动作
    Example->>Example: 对齐四元数符号并写入开环误差
```

图中是实际可检查的 Base 入口，不把固定数据回放画成真机闭环。[源码证据与发布边界](../../sources/repos/kairos-32.md)。

## 工程实践

先确认所用的是 Base 后训练还是 Generalist 仿真闭环；适配机器人时逐项核对时钟、四元数顺序、动作坐标系、掩码和执行前缀长度。若评估 Jetson Thor，官方 746.08 → 98.28 ms 是特定配置下从解码后的输入到动作返回 CPU 的动作块延迟，比较同时改变了去噪步数与精度/运行时，既不是等设置算力对比，也不是传感器到电机的总延迟。

## 实验与评测

| 设置 | 论文所报结果 | 解释 |
|---|---|---|
| G1 已见任务适配，十任务各 100 条示范、50 次评测 | 50K→200K 预训练的平均成功率 46.4%→75.0%；200K 档同设定实动作监督对照 50.0% | 目标任务先后训练；非开箱零样本 |
| G1 三项长程任务，各 50 次 | 同样的规模变化下全任务 46.7%→63.3%，NTP 51.7%→71.1% | 绝对成功率与里程碑分开 |
| G1 单视频条件，两个任务各条件 50 次 | 用香蕉把苹果扫进簸箕 10%→42%；倒咖啡 0%→70% | 提供单条人类参考视频给已做 ICL 训练的策略，不是只用一个示范训练出通用策略 |
| 共享 Generalist，仿真 | LIBERO 98.3%、LIBERO-Plus 92.9%、RoboTwin 2.0 82.8%、RoboCasa50 83.1% | 静态任务指令、同一个后训练检查点 |
| Generalist + JiL，仿真 | LIBERO-Plus 96.5%、RoboTwin 90.6%、RoboCasa50 84.2%；候选重排序的 RoboTwin 设置 91.3% | 额外规划/筛选，不等同于单模型或真机；1.09 次是报告的高层调用均值 |

## 对比：Kairos 3.1 与 3.2

论文表 6 将 Kairos 3.1 作为专用检查点对照：LIBERO-Plus 为 90.8%，3.2 共享 Generalist 为 92.9%，加 JiL 后为 96.5%。前两项的训练设置与检查点覆盖不同，第三项又增加了在线规划，不能把差值都归因于指令树。若要单看指令树作用，优先参考同篇报告表 9 的消融。

## 局限与风险

训练第一人称规模、公开资产和跑通某个闭环协议是三个不同概念。论文的 200K 小时规模不等于可下载量；公开的 26K+ 小时含约 11.4K 小时 Ego 和 14.8K 小时 Robot。视频沿用上游许可，新增指令树为 CC BY-NC 4.0。结论只覆盖论文所测的机器人、任务、预算和指令切换场景。

## 结论

最值得复用的是把上层改令能力作为独立验收项，而不是把最高的仿真成功率当成上机保证。

- 比较模型时分别记录静态指令、上层干预和世界模型重排序三档。
- 真机读数同时给出运行次数、目标任务适配和里程碑口径。
- 代码、Base、Generalist 与公开数据已核查；未运行训练、GPU 推理或机器人实验。

## 参考来源

- [Kairos 3.2 技术报告及附录](../../sources/papers/kairos-32-arxiv-2612-00978.md)
- [代码、模型与数据发布档案](../../sources/repos/kairos-32.md)

## 关联页面

- [早期 Kairos](paper-kairos-native-world-model-stack.md)
- [世界–动作模型](../concepts/world-action-models.md)
- [移动操作](../tasks/loco-manipulation.md)

## 推荐继续阅读

- [技术博客与指令树演示](https://kairos-agi.github.io/kairos32_website/)

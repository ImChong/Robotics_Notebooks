---
type: entity
project_id: native-rua
arxiv: "2612.28879"
project: https://wzdthu.github.io/NativeRUA/
code: https://github.com/WZDTHU/NativeRUA
weights: https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboDojo
dataset: https://huggingface.co/datasets/Good-Fellow/NativeRUA-Dataset
status: complete
updated: 2027-01-01
tags: [paper, robotics, riemann-dynamics, cuhk, sjtu, tsinghua, ntu]
summary: "用标定 RGB 解析物体三维锚点，生成可执行的 Python 子目标；接触、打滑或抓空时返回执行证据并重新规划。"
original:
  - ../../sources/papers/native-rua-arxiv-2612-28879.md
sources:
  - ../../sources/papers/native-rua-arxiv-2612-28879.md
  - ../../sources/repos/native-rua.md
  - ../../sources/sites/native-rua-project.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-tool-use-interface.md
  - ./rua-leaderboards.md
  - ./robodojo.md
---

# Native-RUA：用可执行子目标闭环操作机器人 / Native-RUA: Learning to Use Robots Beyond Action Policies

## 一句话定义

用标定 RGB 解析物体三维锚点，生成可执行的 Python 子目标；接触、打滑或抓空时返回执行证据并重新规划。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 生成并执行机器人操作子目标 |
| VLM | Vision-Language Model | 理解场景、选像素点并生成操作程序 |
| SFT | Supervised Fine-Tuning | 监督学习有效执行与失败恢复 |
| GRPO | Group Relative Policy Optimization | 用组内结果优化多轮决策 |

## 为什么重要

同一个抓放任务，物体位置和机械臂起姿都可能变。让模型定位语义像素、让标定几何计算空间坐标、让执行器反馈实际动作结果，比把这三件事绑在固定动作块里更便于解释失败。

## 核心信息

| 维度 | 信息 |
| --- | --- |
| 机构 | Riemann Dynamics、香港中文大学、上海交通大学、清华大学、南洋理工大学 |
| 作者 | Zidong Wang 等 |
| 版本 | [arXiv:2612.28879v1](https://arxiv.org/abs/2612.28879v1) |
| 项目主页 | [官方页面](https://wzdthu.github.io/NativeRUA/) |
| 代码 | [官方仓库](https://github.com/WZDTHU/NativeRUA) |
| 公开权重 | [全模型合集](https://huggingface.co/collections/Good-Fellow/nativerua)（CPT / RoboDojo / RoboTwin / LIBERO） |
| 训练数据 | [NativeRUA-Dataset](https://huggingface.co/datasets/Good-Fellow/NativeRUA-Dataset)，14 归档共约 31.55 GB / 29.38 GiB |

## 核心原理

固定与腕部相机提供标定 RGB，模型找同一目标的二维对应点；运行时三角化，或让单视角射线与已知支撑平面相交。目标必须通过视差、正深度与重投影检查。物体锚点确定后，模型生成相对该点的接近、闭合和抬升程序。触碰阻塞或物体滑落会截断剩余语句。运行时保留 Python 变量、以状态版本标记过期观测，并在 32k 上下文中保留近期帧和结构化回执。训练从 Qwen3.5-9B 开始：演示转代码及教师探索 → 持续预训练 → 冻结视觉编码器并监督微调（保留异常上下文、遮掉异常监督） → 多轮受保护的在线 GRPO 与有效自采轨迹巩固。

### 流程总览

```mermaid
flowchart TD
  A["RGB 与运动反馈"]
  A --> B["像素定位及几何锚点"]
  B --> C["物体相对 Python 子目标"]
  C --> D["受限动作与执行回执"]
  D --> E["状态更新与重规划"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant H as HarnessEpisode
  participant L as AgentLoop
  participant M as VLM 服务
  participant P as Python worker
  participant S as Robot adapter
  H->>L: 运行 episode 和预算
  loop 迭代至终止或预算到达
    L->>M: 发送观测与工具上下文
    M-->>L: 返回 Python 调用或终止
    L->>P: 执行当前代码单元
    P->>S: 调用机器人方法
    S-->>P: 返回状态或结构化停止信息
    P-->>L: 工具回执
    L-->>H: 记录当前事件
  end
```

图对应公开示例的运行通路，不表示本次已经启动模型或真机。

## 工程实践

固定相机和腕相机的外参不能混用。SDK 可分开记录目标、实测到达、位姿误差、抓持状态、停止原因和仿真步预算。抓持失败后刷新锚点，不能仅复发旧命令；原论文暂停式仿真推理期间暂停物理；新实时赛道把模型等待时间折算为 25 Hz 仿真步推进。两者都不能直接等同真机响应时间。

## 评测与证据

作者报告 RoboDojo 42 任务、3 种子共 6,300 回合，五维成功率 51.3%、部分进度分 59.8；不含 Open 的成功率为 52.9%。LIBERO / PRO / Plus 为 95.8% / 74.2% / 83.3%，84.4% 是三个基准的均值。天机 Marvin M6 双臂是四项演示，不是同口径真机成功率。RTX 5090 混合 FP4/FP8 的每次推理约 0.75 秒和 8.3 GB 显存，不能直接套到 RTX 3070 8GB。

## 评测条件对比

RoboTwin 2.0 仅用 clean 条件后训练时，Native-RUA 在 clean 下成功率为 70.8%，在 random 下为 55.6%。应按后训练条件和测试条件成对读取成绩，比较不同方法时也应对齐这两个条件。

## 2027-01-01 更新：实时赛道、评测复算与训练实现

[更新代码](https://github.com/WZDTHU/NativeRUA/tree/cc9cff4666ac92cae48524c926787bf01a4542c0) 包含实时 Harness 和 RL 损失/数据审计对齐，论文仍 v1。

| 协议 | 原始/重算结果 | 条件 |
|---|---|---|
| 原论文 RoboDojo | 51.3% 五维等权，3155/6300=50.08% 微平均 | 3 种子、旧环境 |
| [后续 RoboDojo](https://huggingface.co/datasets/Good-Fellow/nativerua-9b-robodojo-eval-results) | 983/2100=46.8%，进度55.5 | 1 种子，评分/URDF更改，261 次墙钟超时 |
| [后续 LIBERO](https://huggingface.co/datasets/Good-Fellow/nativerua-9b-libero-eval-results) | 1895/2000=94.75%，未见初态376/400=94.0% | 同一发布权重、T=1 随机重跑 |
| [RoboDojo Real-time](https://huggingface.co/datasets/Good-Fellow/nativerua-9b-robodojo-realtime-eval-results) | 93/250=37.2%，进度42.84 | 5动态任务×50布局, 25Hz仿真世界；非真机 |

本次逐行重算三份公开 results.jsonl 共 4350 条，无重复 sample。实时五项为 50/50 make_kong、32/50 井字棋、11/50 模仿排序、两个传送带任务 0/50。作者同五任务零等待上限 57.6%，不是与原论文42任务结果直接比较；作者未优化25回合探测 36%，与250回合非严格配对。判断策略实时性，应分离模型等待、物理进展、迟到命令失效和任务失败。

**新增执行路径：** AgentLoop 调用 model.ask 时测 perf_counter，返回后通过 on_model_reply→spend_realtime_wait→realtime_spend 让官方实时环境推进相应等待步；同步物理帧、清捕获缓存、读新状态；若回合结束，丢弃本次调用。这是事后等效模拟等待，并非同时在实际硬件实时执行模型。

**部署：** 同一 RoboDojo 权重不重新训练，作者 TP=4（4×RTX 5090）在线 FP8 + MTP3 + 异步调度/prefix warmup 峰值516–572 tok/s，相比单5090 BF16 无 MTP/cache 的91–92 tok/s。例首轮 imitate 2248 token 24.79 s→5.28–5.59 s；报告完整实时赛道中位 .81 s/turn、33.8 s/sample，不是 25Hz 模型推理。FP8 精度与投机解码机制分开，RTX3070 8GB 不等价。两个传送带仍零成功，说明生成速度不足以解决持续动态跟踪。

**训练实现更新：** drgrpo 默认 A=R−组均值，零方差组删除、首轮负梯度豁免（包括单轮失败）、负/正加权优势比按 task 限制；训练实现可选 k3 KL 和同步 SFT anchor、reasoning 权重，默认 KL 与 SFT anchor 权重均为0，按各基准 recipe 显式启用。RoboDojo 发布 checkpoint 是 balanced RSFT consolidation weight soup，和 LIBERO/RoboTwin 的 stage3 不同。官方 5 单元测试本次 3 pass、2 因缺 PyTorch skip；未训练或运行实际机器人。

## 结论

- 先检查失败回执是否可区分未到达、滑落与任务逻辑错。
- 先在同协议复核均值与样本量，再比较表中不同训练规则的方法。
- 物理 M6 四项展示不要转写成量化硬件成功率。

## 局限与风险

相机标定和可见、可达的目标是前提；刚体锚点难以表达快速动态、柔性物体及长视频序列。各基准共享预训练起点，不是共享一个后训练 checkpoint。公开基准、数据与代码不等于已经在本机复现。

## 关联页面

- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [智能体工具接口](../methods/agent-tool-use-interface.md)
- [RUA Leaderboards](./rua-leaderboards.md)、[RoboDojo](./robodojo.md)：静态与动态评测的协议及分母边界。

## 参考来源

- [论文全文与读到的范围](../../sources/papers/native-rua-arxiv-2612-28879.md)
- [源码归档](../../sources/repos/native-rua.md)
- [官网归档](../../sources/sites/native-rua-project.md)

## 推荐继续阅读

- [相关一手技术资源](https://arxiv.org/abs/2611.16009)

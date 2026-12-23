---
type: entity
project_id: native-rua
arxiv: "2612.28879"
project: https://wzdthu.github.io/NativeRUA/
code: https://github.com/WZDTHU/NativeRUA
weights: https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboDojo
dataset: https://huggingface.co/datasets/Good-Fellow/NativeRUA-Dataset
status: complete
updated: 2026-12-22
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
| 公开权重 | [模型卡](https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboDojo) |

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

固定相机和腕相机的外参不能混用。SDK 可分开记录目标、实测到达、位姿误差、抓持状态、停止原因和仿真步预算。抓持失败后刷新锚点，不能仅复发旧命令；仿真推理期间暂停物理，不能拿模拟步数当真机响应时间。

## 评测与证据

作者报告 RoboDojo 42 任务、3 种子共 6,300 回合，五维成功率 51.3%、部分进度分 59.8；不含 Open 的成功率为 52.9%。LIBERO / PRO / Plus 为 95.8% / 74.2% / 83.3%，84.4% 是三个基准的均值。天机 Marvin M6 双臂是四项演示，不是同口径真机成功率。RTX 5090 混合 FP4/FP8 的每次推理约 0.75 秒和 8.3 GB 显存，不能直接套到 RTX 3070 8GB。

## 评测条件对比

RoboTwin 2.0 仅用 clean 条件后训练时，Native-RUA 在 clean 下成功率为 70.8%，在 random 下为 55.6%。应按后训练条件和测试条件成对读取成绩，比较不同方法时也应对齐这两个条件。

## 结论

- 先检查失败回执是否可区分未到达、滑落与任务逻辑错。
- 先在同协议复核均值与样本量，再比较表中不同训练规则的方法。
- 物理 M6 四项展示不要转写成量化硬件成功率。

## 局限与风险

相机标定和可见、可达的目标是前提；刚体锚点难以表达快速动态、柔性物体及长视频序列。各基准共享预训练起点，不是共享一个后训练 checkpoint。公开基准、数据与代码不等于已经在本机复现。

## 关联页面

- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [智能体工具接口](../methods/agent-tool-use-interface.md)

## 参考来源

- [论文全文与读到的范围](../../sources/papers/native-rua-arxiv-2612-28879.md)
- [源码归档](../../sources/repos/native-rua.md)
- [官网归档](../../sources/sites/native-rua-project.md)

## 推荐继续阅读

- [相关一手技术资源](https://arxiv.org/abs/2611.16009)

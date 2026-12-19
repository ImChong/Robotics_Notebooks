---
type: entity
project_id: paper-ura-humanoid
arxiv: "2612.29055"
project: https://ura-humanoid.github.io/
status: complete
updated: 2026-12-19
tags: [paper, humanoid, whole-body-control, model-based-rl, sim2real]
summary: "URA 用真实机器人日志校准跨机体可微世界模型，再在模型中反传更新目标机器人的动作跟踪策略。"
original: ../../sources/papers/ura-humanoid-arxiv-2612-29055.md
sources:
  - ../../sources/papers/ura-humanoid-arxiv-2612-29055.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/model-based-rl.md
  - ../concepts/bptt.md
  - ./nvidia-sonic.md
  - ./paper-matcha-humanoid.md
---

# URA：用分钟级真机数据适配人形动作跟踪 / URA: Universal Real-World Adaptation for Humanoid Motion Tracking in Minutes

## 一句话定义

目标机先执行并记录少量真实动作，即用日志校准动力学模型，再用可微的想象展开更新跟踪器参数；不是在推理时从跟踪器库里挑一套。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| URA | Universal Real-World Adaptation | 统一的真机适配流程 |
| WAV | World–Action–Value | 预测动力学、输出控制动作和估计尾部回报的模型 |
| G-MPJPE | Global Mean Per-Joint Position Error | 全局坐标下的平均关节位置误差 |
| BC | Behavior Cloning | 外部跟踪器更新时用于锚定原策略 |

## 为什么重要

同一台 G1 磨损后，齿隙、摩擦或执行延迟会偏离预训练假设。URA 用实际反馈更新模型时不必逐一辨识这些参数，再只在短窗内利用梯度更新已有策略。

## 核心原理

- 预训练使用跨 61 种机体、约 8,000 机器人小时的重定向仿真动作，WAV 接收本体历史、参考和物理描述。31 槽是按机体屏蔽的标准关节目标接口，不是 31 个真实电机，也不是电机 ID。
- 在目标机器人的日志上校准 W。随后从真实访问过的状态初始化 32 步想象展开，固定已校准 W，更新价值和策略；已知机体的上下文保持冻结。
- 对 GEAR-SONIC、ScaleBFM 这类可微关节目标跟踪器，梯度直接到跟踪器可训练权重；BC 锚定初始策略。并非仅训练一个额外动作残差。

```mermaid
flowchart LR
  A["跨机体仿真预训练 WAV"] --> C["校准动力学 W"]
  B["目标机采集真实状态与动作"] --> C
  C --> D["从真实访问状态做 32 步想象"]
  D --> E["通过模型反传，更新价值与策略"]
  E --> F["部署更新后的跟踪器"]
  F --> B
```

## 实验与评测

- 两台 29-DoF 真机 G1（健康、老化）上，两种跟踪器各按三种采集条件适配。每个条件采集约 5–10 分钟，在 10 个留出片段测得全局误差下降约 5–21%。
- 老化 G1 只采连续走路时，SONIC 全局误差 94.8→74.8 cm；ScaleBFM 为 56.6→44.5 cm，但后者局部误差 3.82→4.14 cm。不能用全局改善推出每项指标都好。
- 特定舞蹈全局误差 149→46.9 cm 是同一舞蹈适配与评估，不是留出泛化。实机后空翻为定性示例；不能把仿真试验数字当真机成功率。

## 与其他工作对比

[MATCHA](./paper-matcha-humanoid.md) 冻结多个跟踪器、学习选择和参考回退；URA 则对一个跟踪器的权重做目标机适配。作者的磨损仿真消融中，ScaleBFM 不校准就用冻结世界模型更新，成功率从 70.7% 降至 65.4%，说明模型梯度也可能指错方向。

## 工程实践

分别记实机采集时间、GPU 更新时间、在线控制周期。论文中 ScaleBFM 的 RTX 5090 更新为 2–13 分钟；3.2 ms/步是策略计算开销，不是闭环时延；真机评测使用 50 Hz 控制。全局位置误差按协议对齐，部分出动捕视野的片段会分段，不能作整班累计漂移。

## 局限

两台 G1 的定量实验不是任意机型的硬件保证，尤其不覆盖所有高动态动作。未核实作者公开可运行代码、数据或权重，本次未复跑。

## 关联

[全身动作跟踪](../methods/whole-body-motion-tracking.md) · [Model-Based RL](../methods/model-based-rl.md) · [BPTT](../concepts/bptt.md) · [SONIC](./nvidia-sonic.md)

## 结论

真实日志用于把世界模型校准到当前机器，随后才在模型内改策略；应同时保留新任务、留出旧动作与不同误差口径。

## 参考来源与继续阅读

[arXiv v1](https://arxiv.org/html/2612.29055v1) §3.4、表 1、附录 B · [作者项目页](https://ura-humanoid.github.io/) · [实验页](https://ura-humanoid.github.io/lab.html)

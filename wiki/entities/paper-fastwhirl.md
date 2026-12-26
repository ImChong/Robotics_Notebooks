---
type: entity
title: "FastWhirl：可微接触世界模型快速在手操作"
project_id: fastwhirl
arxiv: "2612.39492"
project: https://fastwhirl.github.io/
code: https://github.com/JiajuYin/FastWhirl
tags: [paper, dexterous-manipulation, model-based-rl, sim-to-real, actuator, brainco, hkust-gz]
status: complete
updated: 2026-12-25
summary: "局部接触几何、逐步梯度裁剪、双世界模型悲观回报和DICE电流/编码器辨识，支持BrainCo Revo3在手重定向。"
related:
  - ./paper-supermimic.md
  - ../methods/model-based-rl.md
  - ../methods/joint-actuator-parameter-identification.md
original:
  - ../../sources/papers/fastwhirl-arxiv-2612-39492.md
sources:
  - ../../sources/papers/fastwhirl-arxiv-2612-39492.md
  - ../../sources/sites/fastwhirl-project.md
  - ../../sources/repos/fastwhirl.md
---
# FastWhirl: Accelerating and Stabilizing Policy Learning for In-Hand Manipulation

## 一句话定义

用可微手-物世界模型训练在手旋转 actor，借助局部接触几何与逐步梯度裁剪稳定反传，双模型降低乐观误差，同时辨识真实手执行器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WM | World Model | 学习手物状态转移 |
| DICE | Dynamics Identification from Current and Encoder Measurements | 电流及编码器联合辨识 |
| BPTT | Backpropagation Through Time | 通过预测轨迹反传 |
| CRN | Common Random Numbers | 两支共用随机噪声与目标 |
| EMA | Exponential Moving Average | actor评估权重 |
| SR | Success Rate | 试次连续目标成功率 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Jiaju Yin、Ke Zhang、Jie Tan、Lixin Xu、Renjing Xu |
| 机构 | 香港科技大学（广州）（HKUST Guangzhou）、BrainCo |
| 论文 | [arXiv v1](https://arxiv.org/abs/2612.39492v1)，2026-12-23 |
| 接口 | 21关节 Revo3，actor 20Hz；仿真120Hz |
| 代码 | [官方训练、评估、导出](https://github.com/JiajuYin/FastWhirl) |

## 为什么重要

接触建立/滑动带来不连续的梯度，而且高估执行器输出与摩擦可以相互抵消，使角度拟合看似准确。FastWhirl 针对两类问题设计模型学习与真实执行器辨识。

## 核心原理

Actor 读取最近10×124观测（归一化关节位置、4步动作历史、估计物体位姿与目标等），输出21维[-1,1]偏移，qref+0.5a限位后与上一目标各半混合；先hold 0.4s。WM特权57物理状态、21目标、42 tracking error、300局部几何与动力学/形状 context→54状态增量。30个手部点各 p3/w3/margin1/normal3，物体相对速度扣除平动和转动；凸包最大平面 margin不是精确欧氏距离。逐步计算几何、多步监督、每步预测状态梯度clip（3×P90与floor），硬hold前向、平滑STE反传。

多物体两WM同一初态与随机数、独立学习和独立闭环预测，最终累计G1/G2再聚合 J=0.5(G1+G2)−β√((G1−G2)²+1e−6)，β=.5近似最小回报，不把两支逐时最差奖励任意拼接。Actor更新冻结WM/critic参数；执行只有Actor。DICE将编码器、指令、控制增益与相电流联合拟合，处理拇指耦合、电流滞后、摩擦及延迟。

```mermaid
flowchart LR
  S["仿真实际转移"] --> R["Replay"]
  R --> W1["WM 1"]
  R --> W2["WM 2"]
  K["重算局部几何"] --> W1
  K --> W2
  A["Actor"] --> W1
  A --> W2
  W1 --> C["Twin-MinG"]
  W2 --> C
  C --> A
  D["电流+编码器 DICE"] --> S
  A --> O["真机偏移目标"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant T as scripts/train.py
  participant A as adapter
  participant R as Replay
  participant W as FastWhirlTrainer
  participant E as eval.py / export_actor.py
  loop iteration
    T->>A: actor sample and step
    A-->>T: record, target, obs
    T->>R: add real transition
    T->>W: update replay
    W->>R: sample independent WM batches
    W->>W: recompute geometry and fit model
    W->>W: CRN imagine and Twin-MinG actor update
    W->>W: critic target and EMA
  end
  T->>E: saved checkpoint
  E->>E: deterministic evaluation or FP32 TorchScript export
```

对应 [实际代码](../../sources/repos/fastwhirl.md)。导出器需要训练 checkpoint，非独立真机控制 SDK。

## 实验与评测

| 条件 | 结果 |
|---|---|
| 5090 球体65mm 单模型 | 28.7min探索事件P90.14%，1353/1501 events，不含初始化/评估；此刻未独立评估 |
| 球23.4min checkpoint | 独立 SR≥1 58.43%（925/1583） |
| 10物体双模型 | 3.09h平均首次P90%，16000迭代10.22h、48M steps用于泛化 |
| 15未见物体仿真 | P95.71%、SR≥3 70.90%、24.15 goals/drop |
| 真机9未见物体 | 170/180=94.4% SR≥3；walnut/turtle各17/20 |

P=G/(G+D+Z)，SR≥K是20s连续≥K且全程不掉落的试次百分比。球hold=.15s/误差<.15rad，多物体仿真hold=.5s/<.10rad；真机.5s/<.15rad，非同一阈值。15未见的仿真 Turtle/Milk carton SR≥3 9.2/12.6%。

## 与其他工作对比

SuperMimic-style 对照在接触突变出现梯度峰值10748；完整 FastWhirl 9.2。去local geometry、gradient conditioning、second model 后15未见SR≥3分别62.9/49.1/64.1%，完整70.9%。基线训练步数60–407M，不能视为等计算预算。DICE 2ms replay相电流RMSE 186.3→110.1mA，耦合拇指角RMSE1.533→0.968°；部分关节角度/最坏误差仍变差。

## 工程实践

官方依赖 Isaac Lab v3、Newton1.6.1，RTX5090 32GB。多物体train10、公开eval19（10 seen+9 unseen）并非论文全部25物体；先跑可用checkpoint训练与独立eval，再导出 TorchScript / protocol JSON。未发现已训练权重或完整真机驱动；RevoSysID submodule是系统辨识，不是策略部署。未实际执行GPU训练、真机验证或推断3070耗时。

## 结论

**接触感知模型与动力学辨识分别降低训练不稳定与真实执行误差。**

1. 控制和仿真周期明确分开。
2. 把训练事件P和独立trial SR分开。
3. 先核验物体清单、判据与评估协议，再比较结果。
4. 真机用同一策略，不等于模型推理仍需双WM。

## 局限与风险

无触觉反馈，薄平物体难；论文与发布资产评测清单不完全相同。没有已公开完整部署SDK，不能将高成功率视频当作复现。

## 关联页面

- [SuperMimic](paper-supermimic.md)
- [基于模型的强化学习](../methods/model-based-rl.md)
- [关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md)
- [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md)：将电流与编码器回放数据用于执行器辨识，再分别检查跟踪误差与操作任务表现。

## 参考来源

- [论文归档](../../sources/papers/fastwhirl-arxiv-2612-39492.md)
- [实际源码及发布边界](../../sources/repos/fastwhirl.md)
- [项目页核查](../../sources/sites/fastwhirl-project.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2612.39492v1)
- [官方代码](https://github.com/JiajuYin/FastWhirl)

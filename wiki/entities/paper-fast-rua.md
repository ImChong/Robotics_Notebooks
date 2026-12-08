---
type: entity
project_id: fast-rua
arxiv: "2612.06021"
project: https://roboterax.github.io/Fast-RUA/
code: https://github.com/roboterax/Fast-RUA
institutions: [roboterax]
tags: [paper, robot-use-agent, reinforcement-learning, manipulation]
status: complete
updated: 2026-12-08
summary: "Fast-RUA 将空间测量委托给 Python 3D 工具，先用短推理示例监督微调，再用 LIBERO 在线强化学习训练可在本地运行的机器人智能体。"
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-agent-harness.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/fast-rua.md
sources:
  - ../../sources/papers/fast-rua.md
  - ../../sources/repos/roboterax-fast-rua.md
---

# Fast-RUA：后训练实时机器人使用智能体｜Post-Training a Real-Time Robot-Use Agent

## 一句话定义

将目标定位和几何测量交给工具，使视觉语言模型用简短决策调用机器人动作，而不是逐轮用长文本推算空间坐标。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 用工具和执行反馈操作机器人 |
| SFT | Supervised Fine-Tuning | 用成功的专家轨迹训练短推理和工具调用 |
| GRPO | Group Relative Policy Optimization | 用相同初态的一组回合计算相对优势 |
| FR3 | Franka Research 3 | 论文的单臂真机平台 |

## 为什么重要

从观测提交到生成工具调用快，不等于机器人动作快。把决策、视觉工具和低层动作分开测，才能判断瓶颈是模型、感知还是执行。

## 核心机制

- 持久 Python 会话保存测量结果，`find` 定位候选掩码，`measure` 用深度或带标定的视图估计中心与尺寸，再按环境反馈规划动作。
- 对 Qwen3.8-27B 做 SFT：筛选仿真中成功的专家轨迹，训练短文本与 Python 调用；另混入等量 VQA 样本，保留通用视觉推理。
- 用四个 LIBERO 子集在线训练；每个任务初态成组采 8 条轨迹，用终局成败训练，只更新模型生成的 token，不把工具输出当模型动作。

## 流程总览

```mermaid
flowchart LR
  A[专家短推理和仿真执行记录] --> B[与通用视觉问答联合 SFT]
  B --> C[LIBERO 在线 GRPO]
  C --> D[本地模型与 Python 工具]
  D --> E[测量和执行]
  E --> F[读取状态和新观测]
  F --> D
```

## 工程实践：源码运行时序图

按公开仿真回合的调用路径。FR3 是另一个硬件后端，需单独校准并核对运动权限。

```mermaid
sequenceDiagram
  participant R as benches.run
  participant E as runtime.episode
  participant G as 模型网关
  participant K as 持久 Python kernel
  participant S as 环境与 Robot 工具
  R->>E: 选任务、初态与运行配置
  loop 回合未结束且预算未用完
    E->>G: 发送历史、观测和工具定义
    G-->>E: 工具调用或终止
    E->>K: 执行 python 调用
    K->>S: find / measure / goto 等
    S-->>K: 测量、动作反馈和视图
    K-->>E: 结果追加到会话历史
  end
  E->>S: 获取终局判定并保存记录
```

## 实验与评测

- RoboDojo General Pickup：SFT 后 45/50，其中 40 个未见布局成功 36 次；属于训练内任务。
- LIBERO：第 30 次 RL 更新训练曲线到 88.76%，过程约 10 小时和 650 GPU 小时；80.6% 是作者引用的 GPT-6 Astra 参考，不是这次重新训练的对照。
- RoboLab-120：120 项任务各 2 个种子，基础模型加同一工具框架 20.0%，SFT 42.1%，加 LIBERO RL 后 50.8%。
- Franka FR3：5 项任务各 10 次，同工具框架下 35/50 对 9/50。白板手写与汉诺塔另属定性演示，不计入这 50 次。发布的 27B-Real 另用了贴近 FR3 的定制仿真示范，不能写成未借助任务相关仿真。

## 与其他工作对比

相比直接让模型写出计算深度、位姿和运动的长程序，Fast-RUA 用 [机器人智能体执行框架](../methods/robot-agent-harness.md)提供测量与运动原语，并在这个接口上训练短输出。与底层 [机器人操作](../tasks/manipulation.md)策略不同，其亚秒指标只到完整工具调用，不涵盖动作执行、下一帧或全任务耗时。

## 局限与风险

相机遮挡、反光、RGB-D 噪声及标定漂移仍影响工具。离散工具决策不是高频力控；真机操作必须独立验证工作空间、相机和控制参数。模型、GPU 仿真及真机未在本次验证中运行。

## 结论

复现时先把同一工具和解码配置下的基线、SFT 与 RL 分开测；分别记录回合成功率、单轮延迟和传感器到动作的真实闭环耗时。

## 关联页面

- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [论文与官网归档](../../sources/papers/fast-rua.md)
- [源码、权重与数据归档](../../sources/repos/roboterax-fast-rua.md)

## 推荐继续阅读

- [官方真机部署说明](https://github.com/roboterax/Fast-RUA/blob/172d879753d07ed73526185e2f9de4a3bc79bb11/docs/real_robot.md)区分感知、执行、标定与检查点。

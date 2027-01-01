---
type: entity
project_id: visioncoder
arxiv: "2612.48731"
tags: [paper, physical-ai, robot-use-agent, simulation, reinforcement-learning, real2sim]
status: complete
updated: 2027-01-01
summary: "从单物体交互视频编写可运行 MJCF，物理可行性门控和动力学反馈驱动 RLOO 后训练；零机器人轨迹训练向三套仿真操作迁移。"
sources:
  - ../../sources/papers/visioncoder-arxiv-2612-48731.md
original:
  - ../../sources/papers/visioncoder-arxiv-2612-48731.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/policy-gradient-reinforce.md
  - ../concepts/reward-design.md
  - ./paper-robosimready.md
  - ./paper-hexashell.md
---

# VisionCoder：把世界写成可执行代码的物理理解强化学习

[论文](https://arxiv.org/abs/2612.48731) · [作者提交 HF 页面](https://huggingface.co/papers/2612.48731)

## 一句话定义

HexaFuture 用可交互物体的模拟行为作为训练奖励，让视觉语言编码智能体成为能够编写并验证物理模型的生成器，而非只回答空间问题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MJCF | MuJoCo XML Format | 可执行几何、碰撞与关节描述 |
| MLLM | Multimodal Large Language Model | 接收视频并生成代码的模型 |
| RLOO | REINFORCE Leave-One-Out | 扣除同对象其他轨迹平均回报 |
| SFT | Supervised Fine-Tuning | 自生成高分轨迹监督初始化 |
| MoE | Mixture of Experts | 稀疏专家模型与路由重放 |

## 为什么重要

不需要机器人示范即可训练一部分物理先验。对同样闭合的柜门和抽屉，静态形状不足以辨识铰链或滑动轴；主动交互视频揭示运动模式，模型必须给出物理引擎中可检验的模型。这是对 RUA 后训练的补充，而非直接训练低层控制器。与 [RoboSimReady](./paper-robosimready.md) 的实景资产验收互补，VisionCoder 的原始监督来自已有仿真资产。

## 核心机制

```mermaid
flowchart TD
    A["6311个可仿真物体"] --> B["绕拍与推开 保持 释放视频"]
    B --> C["MLLM 编写 MJCF 模型"]
    C --> D["MuJoCo 渲染与反馈修订"]
    D --> C
    D --> E["独立标准化评估器"]
    E --> F{"六项物理门均通过"}
    F -->|否| G["奖励归零"]
    F -->|是| H["尺度 形状 关节 力响应"]
    G --> I["组内 RLOO 更新"]
    H --> I
    I --> C
```

- 6311对象（1309类别），6161训练、150留出验证。模型只能见视频与最小元数据，不接触隐藏参考资产或评估器，并通过最多90轮工具循环修订。
- 物理门检查编译、碰撞、重力平衡、穿透、连杆连接和数值稳定；统一物理设置并清除自带驱动与重力补偿，避免只拟合图像或奖励作弊。四项连续评分权重3:4:7:4，后两项占61.1%；逐关节力探针衡量开启和释放行为，不是下游机械臂控制动作。
- 自举 SFT 筛选587条高分轨迹，RL每步16对象各8条、60步共960对象；组内差值小于0.08省略更新，同对象 RLOO 保留其余失败样本。路由重放与截断重要性采样缓解 vLLM/Megatron 不一致。视觉编码器和投影固定。
- 实验用8张H200，SFT约11小时；不能据此推断RL总耗时或个人8GB显卡可训练。

## 实验与评测对比

| 评测 | Qwen4-35B-A3B | SFT | 物理 RL |
|---|---:|---:|---:|
| VisionCoder-Sim 验证奖励 | 0.476 | 0.555 | 0.665 |
| RoboDojo 成功率 | 26.3% | 25.4% | 29.8% |
| RoboTwin 2.0 成功率 | 54.9% | 52.8% | 60.1% |
| RoboCasa365 成功率 | 9.5% | 8.9% | 11.1% |
| 3DHarnessBench Chamfer（越低越好） | 0.019 | 0.018 | 0.012 |
| VSI-Bench | 30.3% | 30.7% | 33.7% |

相同 HexaShell（禁预建技能）与布局评测仿真操作，RoboDojo1020、RoboTwin750、RoboCasa1500回合；仅外观RL前两套24.6%/50.4%，完整奖励使其增加5.2/9.7个百分点。无工具空间QA中的MMSI提升2.5个百分点、RoboTwin推理token减43%，不等于墙钟速度。Betti拓扑误差略变差；GPT-6 Astra仍明显领先，厨房长任务效果有限。

## 工程实践

公开论文给出了门限、探针与训练参数，但没有核实此版本的评估器、训练源码、资产集或权重发布。可用独立小型资产验证“视觉一致却物理失效”作为开发方向；不要把独立规则或合成测试称为原作者复现。将物体级动力学得分与实际下游机器人任务、真机结果分开。

## 结论

通过执行让视觉重建承担物理后果，能使语言模型学习非纯外观的物理先验。作者的对照显示 SFT 与仅外观RL不足以保证操作迁移，物理奖励成分比较更重要。适合可验证资产数据供给；尚不能证明实际多物体环境或真机任务中的效果。

## 局限与风险

仅使用仿真对象与仿真机器人评测；参考资产物理不一定真实，几何等价不意味着质量、摩擦或接触均准确；规则完整性非真实硬件安全证书。作者预告软件及权重，当前未确认发布，不应将 HexaShell 仓库当作 VisionCoder 实现。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [REINFORCE](../methods/policy-gradient-reinforce.md)、[奖励设计](../concepts/reward-design.md)
- [RoboSimReady](./paper-robosimready.md)、[HexaShell](./paper-hexashell.md)
- [Agentic Robotics 学习路线](../../roadmap/depth-agentic-robotics.md)

## 推荐继续阅读

- [论文全文](https://arxiv.org/html/2612.48731v1)

## 参考来源

- [原文通读归档](../../sources/papers/visioncoder-arxiv-2612-48731.md)

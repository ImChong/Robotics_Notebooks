---
type: entity
project_id: horizon-hwm-0
tags: [horizon-robotics, world-action-models, wam, manipulation, joint-modeling, egocentric-video, flow-matching]
status: draft
updated: 2026-12-09
project: https://horizonrobotics.github.io/HWM/
weights: https://huggingface.co/HorizonRobotics/HWM-0-Preview-RoboDojo
summary: "地平线 HWM-0 用视觉语言条件连接视频与动作专家，先在混合视频上学世界预测，再联合训练视频和动作；完整报告与新版运行源码尚未核实。"
original:
  - ../../sources/sites/hwm-0-horizon-robotics.md
sources:
  - ../../sources/sites/hwm-0-horizon-robotics.md
  - ../../sources/repos/horizonrobotics-hwm.md
  - ../../sources/models/hwm-0-preview-robodojo.md
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../concepts/world-action-models.md
  - ./robodojo.md
  - ./xpolicylab.md
  - ../../roadmap/depth-wam.md
---

# HWM-0：统一世界建模扩展机器人学习 / Scaling Robot Learning through Unified World Modeling

## 一句话定义

HWM-0 是地平线世界模型团队的机器人操作模型，共用视觉语言理解，在潜空间预测未来，再让动作专家读取预测特征生成机器人动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World-Action Model | 联合学习未来观测与机器人动作 |
| VLM | Vision-Language Model | 向两个专家提供场景和任务条件 |
| DiT | Diffusion Transformer | 此处的视频与动作 Transformer 专家，通过流匹配训练 |
| KV | Key–Value | 动作注意力读取的视频键和值 |
| PS / SR | Progress Score / Success Rate | 分别衡量任务完成进度与完整成功 |

## 为什么重要

公开视频能提供大量物理变化，但通常缺失机器人控制标签。HWM-0 先让视频分支只学未来，再利用可得的运动与机器人指令对齐动作分支。其设计值得和两类模型对照：它既不先解码整段 RGB 再估计动作，也不只是训练时加一个未来预测损失，公开结构显示动作专家直接读取视频预测特征。

## 核心原理

1. **理解先学。** 第一个阶段监督微调理解分支，覆盖具身识别、空间定位、子任务和进度预测。
2. **视频先训练。** 在混合人、机、仿真视频上用流匹配建模未来；视频专家不读动作 token，因此该阶段不需要机器人动作标签。项目页给出的约十万小时是混合语料量，不是已开放的数据。
3. **视频与动作联合训练。** 冻结的 VLM 对两个专家提供条件。动作专家的查询在选定层读取当前与加噪未来的视觉 K/V；视频专家不读取动作 token。视频分支不必先把潜变量解码成可观看的 RGB，动作分支就能使用其特征。公开架构图还区分视频内部的时空位置编码与视频–动作注意力的时间对齐，不代表两个分支以相同频率采样。

```mermaid
flowchart LR
    obs["当前图像"] --> vlm["VLM：场景与指令语义"]
    cmd["任务指令"] --> vlm
    obs --> vid["Video DiT：预测未来潜表示"]
    hist["压缩的历史帧"] --> vid
    vlm --> vid
    vlm --> act["Action DiT：生成动作块"]
    state["机器人状态与本体动作表示"] --> act
    vid -->|"选定层的视觉 K/V，单向读取"| act
    act --> ctrl["机器人动作"]
    vid -.-> rgb["可选：可视化未来视频"]
```

## 源码运行时序图

**不适用（本次未核实同版可运行源码）。** 官方 HWM 仓库只有说明与媒体。HF 公开的是另有明确版本的 RoboDojo Preview 权重；模型卡引用的配套适配器未在所核对的 XPolicyLab 快照中找到。上图仅解释项目页公布的模块边界，不是 Python 调用链。

## 工程实践

| 证据 | 官方报告口径 | 使用时要核对 |
|---|---|---|
| RoboDojo Sim 40.89% | 五类任务 SR 的平均，含 Open | 项目页分数，不能自动归给旧版 Preview 检查点 |
| 人视频规模实验 | 机器人数据固定；目标 2k→100k 小时组的域内 RoboCasa Atomic SR 为 33.67%→40.89% | 这是扩展曲线，和项目页 RoboCasa365 全任务汇总不是同一口径；曲线并非所有基准都单调 |
| 真机灵巧操作 | 60 回合，PS 84.5%、SR 65.0% | 进度不等同整项成功，保留衣物和灯泡条件分组 |
| 八项真机通用操作 | PS 75.75%、SR 35.0% | 与 60 回合灵巧操作是两个实验；页面对照的 GR00T 1.7 SR 为 37.5% |

复现时先确认**评测用的检查点和适配器能否配对**。旧版 Preview 模型卡写明 ARX X5、头和双腕相机、14 维绝对关节目标、输出 48 步而默认 30 步后重规划。约 32 GiB 只计权重，不能用来估计整套显存或延迟。没有下载或运行模型。

## 局限与风险

- 技术报告和 API 尚标待发布；模块细节、特定实验的训练/测试重叠、控制节拍和误差条不从项目宣传推断。
- 方案利用多种数据，但独立机器人动作监督并未消失。开环动作 MSE、生成视频是否合理、闭环完成率应分开验证。
- 团队演示的 Agent-guided execution 描述外部智能体下发子任务、HWM-0 执行动作；这些演示不证明模型自身含通用长程规划器。
- HF 同集合还含 CogWAM、Ego4WAM，不能把它们的代码、权重或分数算到 HWM-0 名下。

## 结论

把 HWM-0 当作「语义条件、未来潜变量、动作专家分工」的 Joint WAM 案例；实际部署先检查同版代码与检查点，不以演示代替评测。

## 关联页面

- [VLA](../methods/vla.md)：比较将视觉语言条件直接映射到动作，与 HWM-0 让动作专家额外读取未来视觉特征的做法。
- [机器人操作](../tasks/manipulation.md)：对照通用操作与灵巧操作的任务边界，分开核对仿真与真机的成功率。
- [世界动作模型](../concepts/world-action-models.md)：对照视频计划后解码与联合世界–动作建模。
- [RoboDojo](./robodojo.md)：查看任务类别和仿真/真机边界。
- [XPolicyLab](./xpolicylab.md)：理解策略适配器、权重和客户端之间的契约。
- [世界动作模型纵深路线 Stage 3](../../roadmap/depth-wam.md#stage-3-joint-wam共享骨干下联合预测未来与动作)：比较联合预测中的信息流与训练目标。

## 参考来源

- [HWM-0 官方项目页归档](../../sources/sites/hwm-0-horizon-robotics.md)
- [HorizonRobotics/HWM 仓库核对](../../sources/repos/horizonrobotics-hwm.md)
- [HWM-0-Preview-RoboDojo 模型卡与快照核对](../../sources/models/hwm-0-preview-robodojo.md)

## 推荐继续阅读

- [HWM-0 官方架构与评测面板](https://horizonrobotics.github.io/HWM/#model)
- [RoboDojo Preview 模型卡](https://huggingface.co/HorizonRobotics/HWM-0-Preview-RoboDojo)：单独核对动作表示、观察输入和检查点范围。

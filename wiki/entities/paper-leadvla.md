---
type: entity
project_id: leadvla-follower-aware-route-execution
arxiv: "2611.30149"
project: https://louiszengcn.github.io/LeadVLA_PAGE/
code: https://github.com/louiszengCN/LeadVLA_CODE
code_scope: "官方占位仓，截至 2026-11-30 无训练、权重、仿真或评测实现。"
tags: [paper, navigation, vla, humanoid, social-navigation, sustech, tencent, futian-laboratory]
status: complete
updated: 2026-11-30
summary: "在明示路线 Path 上学习沿路推进 Pace 和局部修正 Residual，让领路机器人响应指令指定的人，而不是周围任意行人；同时核对 LeadBench 与 G1 真机口径。"
original:
  - ../../sources/papers/leadvla_arxiv_2611_30149.md
sources:
  - ../../sources/papers/leadvla_arxiv_2611_30149.md
  - ../../sources/sites/leadvla.md
  - ../../sources/repos/leadvla.md
related:
  - ../tasks/vision-language-navigation.md
  - ../methods/robot-navigation-workflow.md
  - ./paper-starvla-framework.md
  - ./paper-humanoidvln.md
---

# LeadVLA：按固定路线带领指定的人 | Learning Follower-Aware Route Execution for Robot Leading

## 一句话定义

LeadVLA 给机器人一条预先规划的路线，再用前后视觉和语言指定跟随者，学习什么时候减速、等候、恢复前进，以及如何做局部路点偏移。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| VLA | Vision-Language-Action | 把视觉、语言与路线映射为路点 |
| LSR | Lead Success Rate | 按仿真协议判定机器人和目标共同完成 |
| RF | Route Fidelity | 同时考核偏离与沿路线前进 |
| TRS | Target Response Score | 对指定跟随者事件的实际闭环响应 |
| SCS | Social Contract Score | 稳定领路期间的距离、方位和可见性 |

## 为什么重要

相比[视觉语言导航](../tasks/vision-language-navigation.md)里机器人自己到达终点，领路还要确保指定的人跟上。同一名行人停下来，若他是目标就应该等待，若是干扰者则应继续领路。[导航栈](../methods/robot-navigation-workflow.md)在这个问题里要区分路线规划、面向人的执行策略和低层轨迹跟踪。

## 核心原理与方法

1. **Path/Pace/Residual 解耦。** Path 保留名义路线；Pace 调节沿弧长推进的速度并限变化率；Residual 提供逐路点的局部偏移。确定性的 Path Composer 将三者合成 24 步机器人局部路点。
2. **选择性融合。** 前后 RGB、语言和路线输入共享多模态骨干。目标定位、距离、观察、运动、横向位置和队形等辅助头共同塑造表示；只有横向位置和队形显式融合进 Residual，Pace 不直接融合辅助预测。
3. **换指代做反事实。** 同一场景、路线及人员行为，只换语言指代的目标，示范应当产生不同动作。另在同一回合在线换目标，训练策略放弃旧绑定。
4. **用实际互动监督。** Unreal Engine 的 LeadInfra 约 400 万样本、约 1,000 条路线；脚本可支配行人，但专家不读隐藏的未来脚本，按已发生的距离变化或目标丢失监督动作。

```mermaid
flowchart LR
  R["固定路线 Path"] --> C["Path Composer"]
  V["前后 RGB 与语言指代"] --> Q["共享动作表示"]
  R --> Q
  Q --> P["弧长推进 Pace"]
  Q --> E["局部 Residual"]
  Q --> S["辅助跟随者语义"]
  S -->|仅横向位置与队形显式融合| E
  P --> C
  E --> C
  C --> T["局部路点与低层轨迹跟踪"]
  T -->|新观测| V
```

## 源码运行时序图

**待核对（官方仓暂无可运行实现）**：已核查 [`louiszengCN/LeadVLA_CODE`](https://github.com/louiszengCN/LeadVLA_CODE)（提交 `b91a061`），仓库当前仅为包含 README 与配图的发布占位仓，模型权重、训练脚本、LeadInfra 与 LeadBench 评测均处于未发布勾选状态，因此暂无可核验的源码调用时序图。

## 工程实践

论文真机用 G1、前后 D455 的 RGB，先用 SLAM 与 ROS move_base 得到名义路线，运行时不再全局或障碍重规划；原生控制器跟踪局部路点。RTX 5090 服务推理约 100–200 ms，WebSocket 往返另约 100 ms。深度用于线下 SCS，不是策略输入。上图依据论文，不是源码时序：官方仓只有介绍与配图，代码、权重和 benchmark 尚未发布。

## 实验与评测

- **LeadBench：** 108 条冻结的留出闭环回合，环境、路线、人物和场景配置与训练不重叠。单/多人 × Core/Easy/Constrained 共六组，整体 **39.6% LSR** 是条件等权汇总，不直接换算成 108 条中的通关数。Constrained 多人组只有 **4%**，同组人类参考 **75%**。
- **G1 真机：** 四个简化条件各 20 次，无真机策略微调。Core 单人/多人分别 **16/20、12/20**，Easy 单人/多人 **10/20、4/20**。这是简化 SR 协议，未测真机 Constrained。
- **消融：** 匹配骨干、输入与训练预算的直接轨迹模型平均 LSR 17.4%；Path + Pace 35.4%，再加 Residual 39.6%。后一步以较低 RF 换取局部动作灵活性。

## 对比

[StarVLA](./paper-starvla-framework.md) 用作匹配的直接轨迹架构对照而非原论文原样运行。相比 [HumanoidVLN](./paper-humanoidvln.md) 的人形导航到达目标，本任务额外要求机器人持续识别并照顾语言指定的跟随者。

## 局限

路线冻结不等于动态场景安全；相似外观易引起身份混淆，真机左右队形精度、干扰绕行和恢复仍有限。论文主要研究走、停、等候及局部轨迹，不含完整主动沟通或通用动态避障；没有自行复现实验。

## 结论

- 明示路线有助于保留任务意图，不必让网络重新生成完整路径。
- 换目标的反事实能检验模型是否对正确的人做出响应。
- 仿真 LSR、真机简化 SR 和队形评分必须分开解释。
- 开放路线图不等于已有可复现包。

## 关联页面

- [视觉语言导航](../tasks/vision-language-navigation.md) · [机器人导航工作流](../methods/robot-navigation-workflow.md)
- [StarVLA](./paper-starvla-framework.md) · [HumanoidVLN](./paper-humanoidvln.md)

## 参考来源

- [arXiv v1 全文与协议归档](../../sources/papers/leadvla_arxiv_2611_30149.md)
- [官方项目页](../../sources/sites/leadvla.md) · [官方占位仓](../../sources/repos/leadvla.md)

## 推荐继续阅读

在[导航纵深 Stage 4](../../roadmap/depth-navigation.md)比较语言指代、路线执行接口、局部物理控制与评测。

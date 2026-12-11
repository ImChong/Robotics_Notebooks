---
type: entity
tags: [paper, curated-index, awesome-affordance-learning, affordance-learning, embodied-ai]
status: complete
updated: 2026-12-11
project_id: aff-affordances-in-psychology-neuroscience-and-robotics-a-su
doi: "10.1109/TCDS.2016.2594134"
venue: "IEEE TCDS 2018"
summary: "跨心理学、神经科学与机器人学的经典综述，解释行动可能性如何依赖具身能力，并梳理从感觉运动探索到结果预测与规划的研究路线。"
related:
  - ../entities/paper-affordance-learning-embodied-ai-survey.md
  - ../overview/affordance-awesome-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
original: ../../sources/papers/affordance_awesome_affordances-in-psychology-neuroscience-and-robotics-a-su.md
sources:
  - ../../sources/papers/jamone-affordances-survey.md
  - ../../sources/papers/affordance_awesome_affordances-in-psychology-neuroscience-and-robotics-a-su.md
  - ../../sources/papers/affordance_awesome_catalog.md
  - ../../sources/repos/awesome-affordance-learning.md
---

# 可供性的心理学、神经科学与机器人学综述 / Affordances in Psychology, Neuroscience, and Robotics: A Survey

Lorenzo Jamone、Emre Uğur、Angelo Cangelosi、Luciano Fadiga、Alexandre Bernardino、Justus Piater、José Santos-Victor。发表于 *IEEE Transactions on Cognitive and Developmental Systems*, 10(1), 4–25（2018），DOI：[10.1109/TCDS.2016.2594134](https://doi.org/10.1109/TCDS.2016.2594134)。下文依据曼彻斯特大学存档的作者接受稿，章节编号与该开放全文对应。

## 一句话定义

可供性（affordance）描述环境对**特定具身主体**提供的行动机会。它不只取决于物体，也取决于主体能感知什么、能做什么。综述追踪这个概念如何从人体实验与神经证据进入机器人交互建模。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的意义 |
|---|---|---|
| HRI | Human–Robot Interaction | 人类交流与机器人行动之间的联系（§V-F） |
| SMCT | Sensorimotor Contingencies Theory | 用行动相关的感觉变化理解感知与预测（§V-E） |
| VLA | Vision–Language–Action | 站内延伸阅读；不是这篇综述提出的模型 |

## 为什么重要

同一个台阶对高个成年人、幼儿与小型机器人并非同一项能力测试。§III-A 回顾 Warren 的台阶实验：台阶高度相对于腿长的比例，比单独的绝对高度更能说明主体如何判断可攀登性。机器人训练若把可供性写成无条件的物体标签，换夹具、换体型或换动作范围时就容易失效。

## 核心原理

| 原文章节 | 证据或讨论 | 给机器人设计的启发 |
|---|---|---|
| §II–III | 多种可供性定义；身体尺度、心理物理与发育研究 | 把动作能力写入可供性判断，同时区分主观判断与实际成功 |
| §IV | 灵长类视觉通路、视觉运动神经元与物体识别 | 可从视觉线索快速激活候选动作，不必把完整的语义识别设为每种动作的前置条件 |
| §V-A–D | 主动探索、动作效果表征、抓取、工具与多物体交互 | 同时记录环境、实际执行的动作及效果；预测目标物体的变化，不只拟合末端动作 |
| §V-E–G、§VI–VII | 多步规划、交互与发展建模；开放问题 | 用前一步预测的后置条件检查后一步前置条件，并显式处理感知或执行不确定性 |

下面是按原文整理的概念闭环，不是论文发布的统一算法或源码时序。

```mermaid
flowchart LR
  S["具身能力与当前环境"] --> O["选择动作或主动探索"]
  O --> E["观测动作效果"]
  E --> M["学习行动与效果的关联"]
  M --> P["根据目标预测与筛选动作"]
  P --> O
```

## 工程实践

例如，要让机器人利用工具拨动手够不到的物体，可将记录拆为三部分：夹具和工具/物体的状态、实际执行的抓取和拨动、目标物体的位移或失败原因。先验证「能否握稳工具」和「能否触达目标」，再验证「拨动是否产生所需位移」。这例是根据 §V-D–E 提炼的工程检查，不是原论文的新增实验。跨平台对比应分别记录各平台条件，并报告执行失败与效果预测误差，不能只报感知分类准确率。

## 局限

- 这是跨学科综述，不是统一训练协议或排行榜。人类实验、神经观察和机器人案例的证据类型不可互换。
- 直接感知不等于没有中间计算；看到候选动作也不等于自动执行或一定成功。§VI 将概率表示、分阶段发展式学习、以及用效果预测支撑符号规则列为研究方向，未确立跨任务最优算法。
- 未找到属于这篇综述的统一实现或权重，不将其中引用的各项研究误写为综述的复现代码。

### 源码运行时序图

**不适用**：已核对全文文本（`/tmp/b9_pdfs/paper-aff-affordances-in-psychology-neuroscience-and-robotics-a-su.txt`），未见可直接运行且完整开源的对应代码入口，故不绘制源码运行时序图。

## 结论

可供性建模的核心是把**主体具身能力**（感知范围、夹具/体型尺度、可执行动作）与**物体几何及动作效果**绑定，而非给物体贴无条件的静态语义标签。

- **区分主观判断与物理可行性**：设计机器人系统时应分别验证「主体感知到的候选动作」与「实际抓握/触达/位移是否成功」，并显式处理感知与执行不确定性。
- **以动作效果组织表征**：同时记录环境状态、实际执行动作与目标物体变化，用前一步预测的后置条件约束后一步前置条件，以支撑多步工具使用与规划。
- **跨平台评测须对齐具身条件**：不同本体、夹具或动作空间不可直接横向套用分类准确率，应按平台分别记录条件并报告执行失败与效果预测误差。

## 评测与方法学对比

本论文为跨心理学、神经科学与机器人学的概念与证据综述，并非单一算法或排行榜论文，文中重点对不同学科和机器人建模范式下的可供性评估与实现路线进行横向比较：

| 对比维度 | 心理学 / 心理物理路径（§II–III） | 神经科学观测路径（§IV） | 机器人学计算建模路径（§V–VII） |
|---|---|---|---|
| **核心证据** | 人类尺度判断与行为实验（如 Warren 台阶攀登比） | 灵长类视觉通路与视觉运动神经元活动记录 | 主动探索、效果预测、工具交互与多步规划实验 |
| **表征重点** | 身体尺度相对于环境几何的比值关系 | 视觉线索到候选动作的快速激活通道 | 环境–动作–效果三元组及概率/符号前条件模型 |
| **评测重点** | 主观判断边界与实际可执行边界的一致性 | 神经元激活与动作意图/抓握类型的相关性 | 效果预测误差与实际抓握/工具操作成功率 |
| **相对纯感知标签** | 避免脱离主体尺度的静态物体标签 | 说明不需先完成全语义识别即可触发候选动作 | 强调跨本体/跨夹具评测必须对齐动作空间与物理失败记录 |

与后续聚焦深度学习与大模型视觉–语言–动作（VLA）映射的[现代可供性学习综述](./paper-affordance-learning-embodied-ai-survey.md)相比，本综述侧重奠定可供性的**具身相对性**与**行动效果（action–effect）预测**理论基础，为跨夹具、跨本体评测口径提供了方法学前提。

## 关联页面

- [具身 AI 可供性学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)
- [Awesome-Affordance-Learning 技术地图](../overview/affordance-awesome-technology-map.md)
- [机器人操作](../tasks/manipulation.md) · [视觉语言动作模型](../methods/vla.md)

## 参考来源

- [IEEE 出版记录与 DOI](https://doi.org/10.1109/TCDS.2016.2594134)
- [曼彻斯特大学机构库：作者接受稿全文](https://pure.manchester.ac.uk/ws/portalfiles/portal/76585946/77602011.pdf)
- [全文核对记录](../../sources/papers/jamone-affordances-survey.md) · [原清单归档](../../sources/papers/affordance_awesome_affordances-in-psychology-neuroscience-and-robotics-a-su.md)

## 推荐继续阅读

由原文 §III-A 的身体尺度实验出发，再读 §V-B 的效果表征与 §V-E 的多步规划，最后和[现代可供性学习综述](../entities/paper-affordance-learning-embodied-ai-survey.md)对照。

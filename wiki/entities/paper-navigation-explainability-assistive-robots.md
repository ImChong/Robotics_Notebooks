---
type: entity
tags: [quadruped, navigation, assistive-robotics, human-robot-interaction, llm]
status: complete
updated: 2026-12-11
project_id: navigation-explainability-assistive-robots
arxiv: "2610.28920"
venue: "IEEE RO-MAN 2026"
summary: "在 Unitree Go2 上用障碍物观测和 Nav2 前瞻路点生成语音提示；12 人走廊实验衡量信任与解释满意度，而非导盲安全性。"
sources:
  - ../../sources/papers/navigation-explainability-assistive-robots.md
original:
  - ../../sources/papers/navigation-explainability-assistive-robots.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../methods/embodied-agent-benchmarking.md
---

# Navigation Explainability for Object Avoidance with LLMs for Assistive Robots · 导盲机器狗的障碍物与动作语音解释

## 一句话定义

Go2 一边按 Nav2 路径带人走，一边把「看见什么障碍、接下来打算怎么走」说出来。论文比较不同语音输入配置的问卷结果，没有验证听到错误播报后用户会怎么走。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的含义 |
| --- | --- | --- |
| BVI | Blind and Visually Impaired | 盲人和视障参与者 |
| HRI | Human–Robot Interaction | 人机交互 |
| RGB-D | Red, Green, Blue and Depth | 用于估算障碍距离的彩色与深度相机 |
| LLM | Large Language Model | 把结构化导航信息改写成短语的模型 |
| TTS | Text-to-Speech | 把文字解释播成语音 |
| ESS | Explanation Satisfaction Scale | 解释满意度量表，论文使用改编题项 |
| TPS-HRI | Trust Perception Scale for Human–Robot Interaction | 人机交互感知信任量表，论文使用改编题项 |

## 为什么重要

机器人自己绕开椅子，不代表握着导引手柄的人知道为什么偏转，也不代表人的身体有足够通过空间。语音可以帮助用户预期动作，但一旦语音与实际行进不符，解释本身就会提供错误线索。

## 核心原理

1. **感知输入。** RealSense D435i 与 YOLOv8n 给出近期障碍物类别、估计距离和画面中的左右位置。
2. **规划输入。** ROS 2 / Nav2 提供未来路点。带规划的设置给模型完整路线和当前短段前瞻的文字表示；导航控制与解释模块并行运行，语言模型不负责生成控制指令。
3. **语音输出。** Claude Haiku 4.5 根据结构化文本生成短提示，实验提示词要求不超过八个英文词；Google TTS 经机器人上的蓝牙扬声器播放。表 I 的 2 秒、3 秒是模型调用间隔，不是感知到播报的端到端延迟。

```mermaid
flowchart LR
  Cam["RGB-D 与目标检测"] --> Obs["障碍类别、距离、左右位置"]
  Nav["ROS 2 / Nav2"] --> Path["完整路线与短段前瞻"]
  Nav --> Loc["Go2 执行导航"]
  Obs --> Prompt["整理近期观测与启用的规划信息"]
  Path --> Prompt
  Prompt --> LLM["语言模型生成简短解释"]
  LLM --> Speech["文字转语音与扬声器"]
  Speech --> User["参与者理解下一步动作"]
  Loc --> User
```

## 源码运行时序图

不适用。没有核实到本论文公开的可运行实现或用户研究数据。上图依据原文图 2 和 §III 绘制，是模块关系，不是源码时序；Nav2 的公开源码也不能替代这套实验实现。

## 评测与证据

12 人在室内走廊完成三种设置、两个路线方向，每人六次；实验顺序作了平衡。2 人为盲人或视障者，10 人是戴眼罩的健视参与者。每次结束后用五级问卷评估感知信任和解释满意度。

| 条件 | 障碍历史 | 提供规划 | 模型调用间隔 | 解释满意度均值 |
| --- | --- | --- | --- | --- |
| C1 | 1 帧 | 否 | 3 秒 | 3.30 |
| C2 | 1 帧 | 是 | 3 秒 | 3.74 |
| C3 | 4 帧 | 是 | 2 秒 | 3.26 |

- **满意度：** C2 相对 C3 的差异经 Bonferroni 校正仍显著（校正后 p=0.038）；C2 相对 C1 不显著。C2/C3 同时更改历史窗口和调用频率，不能单独归因于频率。
- **感知信任：** C2 与 C3 均值为 3.81、3.49，但两者的差异校正后不显著（p=0.063）。信任与满意度相关（作者报告 r=0.949），不是因果或安全证据。
- **错报转弯：** §VI-C 记载 C2/C3 有时错误预告转弯，一位参与者反馈语音与行进不符，满意度降低。论文没有把错报作为独立干预，也没报告错报次数、用户跟随方向或恢复率。

## 工程实践

如果复做类似研究，可分别记录规划版本、实际转向、语音开始时间和用户动作，再计算播报准确率、提前量、错报后的停顿或恢复。这是建议的评测方案，不是论文已报告的指标。正常带路、异常提示与停车逻辑应分别验证，不把语音模型当作避障控制器。

## 局限与风险

Go2 不感知被引导者的身体空间；实验中部分参与者与未被检测到的墙体或支撑梁发生轻微碰撞。作者还记录了走廊内的偶发定位误差。两位视障参与者的反馈适合做设计线索，但不能外推到长期、户外或无监督导盲。

## 与其他工作对比

论文引用的 [Transforming a Quadruped into a Guide Robot](https://arxiv.org/abs/2306.14055) 更关注路径引导、人机物理交互及安全机制；本研究问的是在现有导航栈上如何解释障碍和动作。两者没有同协议的量化横评。

## 结论

1. 解释模块读规划、不控制规划；语言输出与机器人实际转向的一致性须另外验证。
2. C2 满意度高于 C3 的结果最明确，但不能据此确定最佳播报频率。
3. 错报转弯有定性记录，不是对用户纠错能力的测试；主观信任也不是安全指标。

## 关联页面

- [机器人导航工作流](../methods/robot-navigation-workflow.md)：区分路径规划、执行与面向人的解释。
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：明确问卷指标、行为指标和安全事件各自回答什么。
- [导航纵深](../../roadmap/depth-navigation.md)：辅助导航与交互评测。

## 参考来源

- [论文、正式会议信息和读源范围](../../sources/papers/navigation-explainability-assistive-robots.md)

## 推荐继续阅读

- [原文全文：优先读 §IV、§V 与 §VI-C](https://arxiv.org/html/2610.28920v1)
- [RO-MAN 2026 官方议程：WeF02.4](https://ro-man2026.org/program-at-a-glance/)

---
type: entity
project_id: hierarchical-dexterous-policy-survey
arxiv: "2612.24999"
project: https://sage-physicalai.github.io/dexmanip_survey.github.io/
tags: [paper, survey, dexterous-manipulation, tactile]
status: complete
updated: 2026-12-16
summary: "用任务决策、动作生成、接触执行三层梳理灵巧操作，以及各层的接口、反馈和训练数据。"
original: ../../sources/papers/hierarchical-dexterous-policy-survey-arxiv-2612-24999.md
sources:
  - ../../sources/papers/hierarchical-dexterous-policy-survey-arxiv-2612-24999.md
  - ../../sources/sites/dexterous-policy-survey.md
related:
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/whole-body-control.md
---

# 灵巧操作分层策略学习：现状与未来 | Hierarchical Policy Learning for Dexterous Manipulation: Status and Future

## 一句话定义

综述把多指灵巧操作拆成「决定做哪一步」「生成怎样的动作」「接触出变化时怎样修正」三层，并用接口和反馈来判定模块归属。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 从视觉、语言等输入生成机器人动作 |
| WAM | World Action Model | 将动作生成与世界变化预测结合 |
| PD | Proportional-Derivative | 典型的关节位置与速度误差反馈，不自动等于接触闭环 |
| MPC | Model Predictive Control | 根据模型滚动预测并选择控制动作 |

## 为什么重要

同一个手指姿态可能在牢牢捏住物体，也可能正在滑。相机和关节状态可以提示风险，但并不直接告诉控制器接触点和夹持力发生了什么。作者借鉴全身控制的分层方式，主张把处理接触扰动的职责单独拿出来检验。

## 核心机制

| 层 | 职责 | 接口与数据 |
| --- | --- | --- |
| System 2 | 选物体、子任务和技能顺序 | 向下给目标、子任务或抓取意图；任务标注、网络和人类视频可提供语义监督 |
| System 1 | 决定本技能怎样运动 | 向下给关节目标、腕指轨迹、物体目标或接触意图；示范、重定向轨迹、仿真和真机后训练支撑动作学习 |
| System 0 | 在上层两次更新之间应对接触变化 | 结合本体、物体或触力反馈修正执行；理想情况下向上报告接触状态，数据依赖实测触力、传感采集或经验证的物理仿真 |

```mermaid
flowchart TD
    A["S2 选对象、子任务和技能"] -->|任务意图| B["S1 生成腕指运动或接触目标"]
    B -->|参考和命令| C["S0 用局部反馈修正接触执行"]
    C -->|执行| D["多指手与物体接触"]
    D -->|滑移、触力或物体状态| C
    C -->|接触状态| B
    B -->|任务进度| A
```

S2 与 S1 按输出职责判定，S1 与 S0 按是否在上级命令间闭环处理接触判定，不按模型名或某个固定频率。一个 WAM 为另一策略生成视频计划时可承担 S2，利用预测为自身产出动作时则承担 S1。S0 也不必只靠显式力传感；综述把隐式状态反馈、显式接触观测、柔顺响应、力目标控制分开讨论。

### 200 毫秒内，三个时钟不能混读

[作者的交互时序图](https://sage-physicalai.github.io/dexmanip_survey.github.io/#layers)在 0–200 ms 窗口内画了四行：关节伺服 **500 Hz**（2 ms 一次）、原始触觉采样**最高 180 Hz**、相机 **30 Hz**（约 33 ms 一帧），以及视觉重规划 **1–10 Hz**（图中为 10 Hz，约 100 ms 一次）。

```mermaid
flowchart LR
    A["40 ms：滑移开始"] --> B["63 ms：触觉检出"]
    B --> C["约 66.7 ms：下一相机帧"]
    C --> D["100 ms：图中下一视觉重规划刻度"]
    B -.-> E["S0 可在上层刷新前修正指令；图未标定纠偏完成时刻"]
```

图中的约 23 ms 是「滑移发生 → 触觉检出」，不是纠偏完成时延。相机拿到新帧也不等于策略已经重规划。工程验收应分别记录事件、检出、控制指令更新及物体重新稳定的时间。这是时序示意，不是某台机器人上的测量结果，也不是 S0/S1 的固定分界频率。

## 实验与评测

文章没有训练并横测一个新系统。作者建议把抓取保持、接触切换、滑移恢复和整任务成功分开，固定另外两层再替换一层；还要检查接口互换是否要求重新训练。人形全身操作应在同一次评测中看抓握、物体运动和身体平衡，而非分别取各环节最优数字。

## 与其他工作对比

与只按模仿学习、RL、VLA 或 WAM 分类相比，这篇先问方法解决哪层问题。例如 [DexForesight](./paper-dexforesight.md) 把空间预测知识嵌入动作策略，按本文综述的职责划分更接近 S1；这不意味着另有经过验证的、独立的 S0 接触控制器。

## 工程实践

以旋瓶盖为例，S2 选旋开技能，S1 给腕指运动和物体目标，S0 处理指尖打滑或夹紧力异常。实际接口至少应写明坐标系、单位、命令有效时间、反馈含义和失效条件。关节目标受 PD 增益、传动和扭矩限幅共同影响，不能把继续闭指直接当成明确的夹持力设定。

## 局限

分层和瓶颈向接触执行下移是作者的研究判断，不是对所有方案的统计定律。可复用、跨手且支持接触意图的 S0 仍是目标。人手触觉到机器人触觉如何跨传感器对齐并规模训练也尚未解决。无可执行统一实现，因此不把方法图当源码时序图。

## 结论

实用的选型问题不只是谁生成动作，而是谁能及时发现并纠正接触变化，以及它能否把状态反馈给上层。把这两点写入接口和分层验收，比仅看整体成功率更容易定位失败。

## 关联页面

- [接触丰富操作](../concepts/contact-rich-manipulation.md)
- [全身控制](../concepts/whole-body-control.md)
- [VLA](../methods/vla.md) · [模仿学习](../methods/imitation-learning.md)

## 参考来源

- [论文 v1](https://arxiv.org/pdf/2612.24999v1) · [作者英文 PDF](https://sage-physicalai.github.io/dexmanip_survey.github.io/assets/main_en.pdf) · [分层及时序图的核对记录](../../sources/sites/dexterous-policy-survey.md) · [一手资料笔记](../../sources/papers/hierarchical-dexterous-policy-survey-arxiv-2612-24999.md)

## 推荐继续阅读

先看 §2.3 的接口，再读 §7.3 和附录 E 的逐层评测建议；对照[接触力环带宽](../concepts/contact-force-loop-bandwidth.md)，区分慢策略刷新与快速执行环。

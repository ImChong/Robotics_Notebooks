---
type: entity
project_id: extendbfm
project: https://extendbfm.github.io/
tags: [project, humanoid, bfm, motion-tracking, loco-manipulation, sim2real, unitree-g1]
status: complete
updated: 2026-12-08
related:
  - ../concepts/behavior-foundation-model.md
  - ../tasks/loco-manipulation.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ./paper-scaling-bfm-humanoid.md
  - ./paper-omnicontact-humanoid-loco-manipulation.md
sources:
  - ../../sources/sites/extendbfm-project.md
original: ../../sources/sites/extendbfm-project.md
summary: "ExtendBFM 用附着于身体与物体的点集统一训练目标，用参考位姿与接触标签指挥同一个冻结的人形全身控制器。"
---

# ExtendBFM：面向交互感知的人形全身控制 / Extending Behavior Foundation Models for Interaction-Aware Humanoid Control

## 一句话定义

ExtendBFM 将[人形行为基础模型](../concepts/behavior-foundation-model.md)从跟踪身体动作扩展到落实支撑、抓持等物理交互。

## 英文缩写速查

| 缩写 | 英文 | 本文含义 |
| --- | --- | --- |
| BFM | Behavior Foundation Model | 可复用的行为基础控制器 |
| RTC | Real-Time Chunking | 规划器滚动重规划时衔接新旧动作块 |

## 为什么重要

身体跟对了不等于物体也被搬对了。显式表达接触意图，并在训练中检查物体实际响应，可以区分运动看起来相似、物理结果却不同的执行。

## 核心机制与控制接口

ExtendBFM 将行为基础模型（BFM）放在全身执行层：上层提供运动参考和接触意图，冻结的控制器负责维持协调运动并落实接触。它不根据语言目标规划任务，也不会仅凭本体感知辨认手里是什么物体。

- **统一训练目标。** 给 14 个机器人连杆各附着 8 个点，给物体附着 32 个点，在世界坐标系下分别对照参考的位置、姿态、线速度和角速度。物体点跟随仿真中的真实物体运动，因此手臂轨迹相似但把箱子掉在地上，并不会得到相同的交互奖励。
- **本体中心接口。** Actor 用本体感知，接收未来 0.1 秒的 15 连杆参考位姿（也可仅用骨盆、双踝、头、双腕这 6 个连杆），另接收骨盆、双腕、双脚的二元接触标签。标签告诉控制器何时、何处接触，不指明接触对象，也不提供实测力。作者用相同参考分别切换腕部或骨盆标签，展示提箱与仅触碰、坐下承重与自主深蹲之间的区别。

```mermaid
flowchart LR
    A["机器人连杆与物体的参考运动"] --> B["刚体表面附着点"]
    B --> C["统一评估位置、姿态及线角速度"]
    C --> D["仿真预训练"]
    D --> E["冻结的全身控制器"]
    F["参考位姿和接触标签"] --> E
    G["本体感知"] --> E
    E --> H["全身运动和接触执行"]
```

## 部署：参考回放与视觉重规划

- **回放。** 将动作重定向并对齐场景后，按时序发送参考和接触标签。作者用这条链路做三组仿真评测，也在真机展示行走和物体交互。
- **在线规划。** 地形实验把头部深度图留给上层流匹配规划器，不直接传给控制器。规划器每 0.2 秒读过去 1 秒的本体感知与深度，预测未来 1 秒共 51 帧的 6 连杆目标与接触标签。作者为每种地形分别训练规划器，复用同一冻结控制器。
- **Reference forcing。** 在线或离线轨迹都要转换成相对当前根坐标的控制窗口。作者用上一时刻指令中的根位置（可选同时用偏航角）代替实测定位。这样不依赖外部定位，但跟踪误差会累积，不能把它理解成消除漂移，也不是整个系统不需要环境感知。

## 结果及适用范围

| 作者报告的仿真评测 | ExtendBFM | 对照与条件 |
| --- | ---: | --- |
| 运动回放，10,000 段 | 98.8% | ScaleBFM 99.4%；此组屏蔽接触标签 |
| 地形回放，1,371 段 | 98.5% | ViBe 54.3%；已经提供对齐地形的参考 |
| 箱子搬运回放，365 段 | 63.6% | OmniContact 39.2%（可观测物体状态），ScaleBFM 38.6%；使用同一 MuJoCo 评估器 |

物体任务中，换成分离的身体跟踪与物体位姿奖励时为 54.0%，移除接触标签时为 50.4%；同一检查点用 6 连杆稀疏控制为 64.7%，不据此断言稀疏接口普遍更优。给控制器补第一视角深度的地形结果为 97.9%，仅说明在这组准确参考下没有提升。

由上层在线生成参考、每类地形各 96 个仿真回合时，上楼梯、下楼梯和斜坡成功率分别为 83.3%、81.2% 和 62.5%。这组是闭环规划结果，不能和地形回放的 98.5% 混为一谈。官方展示了真实 Unitree G1 的运行片段，未见相应规模的真机成功率表，也未独立复现。

## 参考来源与发布状态

- [extendbfm-project](../../sources/sites/extendbfm-project.md)
- [作者项目页（含技术正文、消融与视频）](https://extendbfm.github.io/)
- [项目网站快照](https://github.com/extendbfm/extendbfm.github.io/blob/ee65f99f0b9c39cfc6ceff9b8e7df484374acb69/index.html)：归档的是网站，不是训练或真机运行代码。
- 作者：Kangning Yin、Weishuai Zeng、Xiang Zhuo、Qiang Zhang、Yang Li、Kailin Li、Dahua Lin、Ming Zhou、Weinan Zhang。机构：上海交通大学、香港中文大学、上海人工智能实验室、上海创智学院、中国科学技术大学。
- 截至 2026-12-08，官网的 Paper、arXiv、Code 均为待发布，未核实到可运行源码、检查点或完整论文。流程图依据项目正文，不当作源码运行时序。

## 源码运行时序图

**不适用**：链接仓 `extendbfm/extendbfm.github.io` 截至本次核查为空仓库（0 文件），无公开可执行源码。

## 工程实践与局限

做[移动操作](../tasks/loco-manipulation.md)时，应分别核对上层命令是否对齐场景，以及下层是否真正保持接触、带动物体。这个工作验证的是接触感知的执行接口，不是给定任意桌面指令即可完成自主抓放。对[楼梯与障碍移动](../tasks/stair-obstacle-perceptive-locomotion.md)，应分别测量准确参考的跟踪成功率和在线规划的端到端成功率。

## 关联页面

- [ScaleBFM](./paper-scaling-bfm-humanoid.md)：对照大规模动作跟踪与接触结果之间的差距。
- [OmniContact](./paper-omnicontact-humanoid-loco-manipulation.md)：对照显式物体状态输入和仅靠参考接触标签的控制接口。

## 推荐继续阅读

- [作者部署说明](https://extendbfm.github.io/#deployment)：对照参考回放与在线规划，区分执行器能力和系统闭环能力。

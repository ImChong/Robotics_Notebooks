---
type: entity
project_id: roboline
tags: [paper, nvidia, uw, navigation, hri]
status: complete
updated: 2026-12-10
arxiv: "2612.06297"
venue: "arXiv:2612.06297v1"
project: "https://research.nvidia.com/labs/amri/projects/RoboLINE/"
summary: "让移动机器人继续向独立目标导航，并在适当时机朝向当前讲话人。"
original: ../../sources/papers/roboline_arxiv_2612_06297.md
sources:
  - ../../sources/papers/roboline_arxiv_2612_06297.md
  - ../../sources/sites/roboline-project.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../methods/humanoid-voice-interaction.md
  - ../tasks/vision-language-navigation.md
title: "RoboLINE：从第一视角人类视频学习交互感知导航 | RoboLINE: Learning Interaction-Aware Navigation from Egocentric Human Videos"
---

# RoboLINE：从第一视角人类视频学习交互感知导航 | RoboLINE: Learning Interaction-Aware Navigation from Egocentric Human Videos

## 一句话定义

RoboLINE 把去哪里和何时朝向说话者当成两个可协调的控制信号，用第一视角人类视频学习交互导航，再重定向到机器人。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| HRI | Human–Robot Interaction | 人机交互 |
| SR | Success Rate | 到达目标成功率 |
| SPL | Success weighted by Path Length | 按路径长度加权的到达成功率 |
| FMM | Fast Marching Method | 因果安全路点回退所用的路径方法 |

## 为什么重要

用于医院或家庭的机器人不该把每个说话人都当作导航目标。明确区分目的地、说话者和限时转向，才能评估对人的回应是否以长时间停滞或碰撞为代价。

## 核心机制

- 视觉编码将人等动态实体与桌柜等静态实体分开，形成有三维定位的 token；空间音频与语音线索共同估计说话者。
- 交互模块预测 +0.25/+0.5 秒的视向并生成有截止时间的 Look 控制。目标、实体和 Look 一起条件化 flow matching 的 2 秒根部与头部运动。
- Real-to-Sim 后训练与运动重定向把人类轨迹转换为机器人能执行的走、转、停；安全回退来自独立的深度地图和规划检查，不是生成模型本身的保证。

## 工程实践

为到达、朝向限时和碰撞分别记录指标；否则停下朝向说话者可能看起来成功但走不完。复现时区分评测共享的安全回退和模型本身的贡献，并标清空间音频设置及可用地图信息。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 项目流程图

```mermaid
flowchart TD
    A[第一视角视频] --> B[静态与动态实体三维表征]
    C[空间音频和语音] --> D[限时 Look 转向预测]
    B --> D
    B --> E[生成根部和头部运动]
    D --> E
    F[独立导航目标] --> E
    E --> G[意图重定向和安全检查]
    G --> H[机器人导航执行]
    H --> B
```

## 实验与评测

| 设置 | 作者报告 |
| --- | --- |
| 表 1 Social-MP3D 零样本 | 带 Look 的 RoboLINE 到达 SR 52.08%，关掉 Look 时 53.47%；SocialNav-Map 分别 46.23% 和 52.89%。 |
| 说话者响应 | Nymeria 分析中，面向说话者由未预测视向的 38.18% 提升到预测视向的 64.32%；真值说话者条件 86.59%，它不是可实际部署的感知输入。 |
| 单 GPU 路径 | 感知 10 FPS、视向预测低于 100 ms、一个 2 秒动作块约 0.45 s；各阶段延迟不能直接等同实机控制周期。 |

## 对比

与不按 Look 条件生成的导航方法相比，RoboLINE 可为限时转向之后的避让调整路径，不只是事后插入原地转向。

## 结论

把交互要求变成带时间约束的条件，比把所有人直接当目的地更适合做导航和交互的联合评测。

- 分别记录到达率、路径效率和朝向讲话人，避免单指标误读。
- 保留同一安全回退规则和 Look 时序比较基线。
- 寻找更贴近实机的移动对话数据，并实测传感、避障和控制延迟。

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 英伟达；华盛顿大学 |
| 作者 | Mingfei Chen、Amrita Mazumdar、Elie Aljalbout、Alperen Degirmenci、Shengze Wang、Claudia D’Arpino、Christian Jacobsen、Yashraj Narang、Eli Shlizerman、Shalini De Mello、Koki Nagano |
| 原文 | [arXiv:2612.06297v1](https://arxiv.org/abs/2612.06297v1) |

## 局限与风险

研究有真实第一视角捕获，但重点是 Habitat 仿真导航和 G1 渲染演示，不能将 real-to-sim 或真实视频输入视为实体 G1 部署。对话数据与移动数据分离且音频回放简化；截至 2026-12-05 项目页未核实公开机器人代码、训练权重或完整数据流水线。

## 关联页面

- [机器人导航工作流](../methods/robot-navigation-workflow.md)
- [人形语音交互](../methods/humanoid-voice-interaction.md)
- [视觉语言导航](../tasks/vision-language-navigation.md)

## 参考来源

- [RoboLINE: Learning Interaction-Aware Navigation from Egocentric Human Videos 原文归档](../../sources/papers/roboline_arxiv_2612_06297.md)
- [roboline 项目页归档](../../sources/sites/roboline-project.md)

## 推荐继续阅读

- [官方项目：交互可视化和仿真](https://research.nvidia.com/labs/amri/projects/RoboLINE/)
- [论文附录](https://arxiv.org/html/2612.06297v1)

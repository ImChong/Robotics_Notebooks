---
type: entity
project_id: paper-narcissus
arxiv: "2612.26114"
project: https://jin-cao-tma.github.io/narcissus/
tags: [paper, real-to-sim, sim2real, digital-twin, manipulation]
status: complete
updated: 2026-12-21
summary: "Narcissus 从视频与已知机器人几何构建可执行孪生，分离快速物理与离线光学，再用真机日志校准接触、硬件扰动与恢复流程。"
original: ../../sources/papers/narcissus-arxiv-2612-26114.md
sources:
  - ../../sources/papers/narcissus-arxiv-2612-26114.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/sim2real-transfer-workflow.md
  - ./paper-real2worlds2real.md
---

# Narcissus：从真实视频构建可回灌的机器人孪生 | Any-Video, Any-Robot Real-to-Sim for Sim-to-Real Agent Evolution

## 一句话定义

用视频和已知机器人几何建出能试动作的仿真工位，再用真机日志回校孪生，让策略能先在仿真中遇到现实里会出的问题。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
| --- | --- | --- |
| RGB-D | Red, Green, Blue and Depth | 建场可选的彩色与深度观测，不是真机部署必选输入 |
| CAD | Computer-Aided Design | 用实测尺寸校正工装、物体与碰撞体 |
| VLM | Vision-Language Model | 单帧视觉盲评的判别器，不是接触准确性的度量 |

## 为什么重要

仿真里能把物体拿起来，未必代表真机能闭合到同一位置。电机下垂、夹爪偏置和障碍物尺寸误差都可能让名义轨迹在实物上失败。论文的关键是让同一工位反复经过重放、故障归因、校准和复测。

## 核心机制

```mermaid
flowchart LR
    A["视频、已知机器人几何与可选日志"] --> B["尺度与相机配准，实测尺寸修正资产"]
    B --> C["刚体和柔性体接触验收，不用抓取焊接"]
    C --> D["快速 MuJoCo 试验、扰动和失败分支"]
    C --> E["离线光追与相机光学校准"]
    E --> D
    D --> F["冻结控制与保护逻辑后部署到真机"]
    F --> G["回放真机日志，更新孪生和离线预检"]
    G --> D
```

按论文 §2 和附录 A，先验收尺度、资产、接触与光学，再做压力测试与真实回放。快速物理用于并行筛选，离线光追用于曝光、模糊和材质核对，并不处在每一步控制的路径上。策略演进示例调整的是程序规则，不是模型权重。

## 实验与评测

| 证据 | 论文口径 |
| --- | --- |
| 视觉盲评 | 8 个场景、96 张单帧，判别正确 51/96；部分静态背景用真实底图，不等于闭环视觉等价 |
| 快速物理 | 1,024 个并行 YAM 拼板在 GPU 上合计达到约 49.5 倍实时，不是单环境 FPS |
| 跨本体 | 24 平台是重建覆盖；π0.5 测试是重建的双臂环境中的零样本定性演示，不是 24 台实机部署 |
| 仿真规则改进 | 120 块拼板从 51 块提升到 120 块，用失败记录修订 5 条规则，不更新权重 |
| 真实 YAM 工位 | 35 块 Cat 布局校准后，冻结控制器完成独立 Cat 复测（1/1）及 5 个未见布局，连续过程中无安全停机或人工复位。表 4 三个基线各 0/3；不等样本量，不是跨工位成功率 |

## 与其他工作对比

[Real2Worlds2Real](./paper-real2worlds2real.md) 关注如何扩展实物任务的数字表亲及仿真练习；Narcissus 的 YAM 证据着重同一工位用日志贴合硬件偏差，再换目标布局。表 4 中的对照是作者在这套工位上的集成，不代表对照系统在其原始任务上无效。

## 结论

先验证仿真能否重现真机会失败的情形，再决定它是否值得拿来训练和部署。

- 视觉相似、物理可用、真机通过分开验收。
- 匹配同一工位的一次校准不证明能跨工位迁移。
- 区分通过日志改规则、校准孪生和更新模型权重。

## 工程实践

用[机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)明确源视频、模型/碰撞体和标定日志的版本，再按 [Sim2Real 迁移流程](../methods/sim2real-transfer-workflow.md)分开留校准与评估结果。作者的流程图来自论文，不是公开源码运行图。

## 局限

“Any-Video, Any-Robot”是框架定位，不表示任意无标定视频都足够；上游跟踪与深度估计误差会传入孪生。报告称框架开源，但项目页代码按钮当前仅链接到 Robota 的说明性仓库快照，未发现论文的可运行实现。

## 关联页面

- [General Instinct UMI2Sim2Real](./general-instinct-umi2sim2real.md)：用双夹爪手持真机示范做留出接触复演，再训练并蒸馏视觉运动策略。

- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)：放在真实日志回灌和仿真到真机验收阶段。

## 参考来源

- [arXiv 正文与作者项目页归档](../../sources/papers/narcissus-arxiv-2612-26114.md)。

## 继续阅读

- 看[全文 §4.5 与表 4](https://arxiv.org/html/2612.26114v1#S4.SS5)，先区分 Cat 校准、冻结后复测、五布局迁移。

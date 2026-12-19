---
type: entity
project_id: demo2skill
tags: [paper, robot-use-agent]
status: complete
updated: 2026-12-19
summary: "把视频转成可编辑场景与可验证的交互；一段人类示范可以为不同机器人手重新指定腕和指尖。"
arxiv: "2611.39453"
project: https://orangerangeangenge.github.io/Demo2Skill/
code: https://github.com/OrangeRangeAngeNge/Demo2Skill
repository_owner: OrangeRangeAngeNge
original: ../../sources/papers/paper-demo2skill.md
sources:
  - ../../sources/papers/paper-demo2skill.md
  - ../../sources/sites/demo2skill.md
  - ../../sources/repos/demo2skill.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
---

# Demo2Skill：把第一视角演示转成灵巧技能 | Demo2Skill: Equipping Robo-Use Agents with Dexterous Skills through Demonstration and Simulation

## 一句话定义

把视频转成可编辑场景与可验证的交互；一段人类示范可以为不同机器人手重新指定腕和指尖。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |

## 为什么重要

几何形状对了，开合机构也可能做错；单个抓握姿态对了，双手交接仍可能失败。Demo2Skill 用真实交互结果检查可编辑场景和连续动作，而不是只比视频或逐帧关键点。

## 核心原理

把单目第一视角视频变成可以编辑、回放和验证的场景。用视频手轨迹给机器人动作初始化，而不是强行复制人的关节角；在物理仿真中用物体终态和接触反馈修改腕、手指或时序。通过的程序可封装成技能，也可以在随机场景中反复滚动，生成 VLA 的训练轨迹。

```mermaid
flowchart LR
  A["人类第一视角视频"] --> B["几何定位与 Blender 场景重建"]
  B --> C["MuJoCo 检查关节、间隙与物体响应"]
  C -->|失败后修改场景| B
  A --> D["动作分段、手部跟踪和重定向"]
  C --> E["基于接触及物体终态的轨迹验证"]
  D --> E
  E --> F["已验证的轨迹 / 可调用操作程序"]
  F --> G["场景随机化，筛选成功轨迹训练 VLA"]
```

## 源码运行时序图

静态核对固定提交的 [`ego2skill.pipeline`](https://github.com/OrangeRangeAngeNge/Demo2Skill/blob/08643e8231b6bc85db600afa535d0ca34abff163/src/ego2skill/pipeline.py) 与 [执行模块](https://github.com/OrangeRangeAngeNge/Demo2Skill/blob/08643e8231b6bc85db600afa535d0ca34abff163/src/ego2skill/execution/stage.py)，未运行。

```mermaid
sequenceDiagram
  participant P as ego2skill.pipeline
  participant R as reconstruction.stage
  participant O as orchestration.stage
  participant A as execution.alignment
  participant E as execution.stage
  P->>R: 重建或复用资产，定手尺度并装配机器人场景
  R-->>P: 场景、初态、视频元数据
  P->>O: 划分操作段和目标
  O-->>P: 分段列表
  loop 每一段，失败即停
    P->>A: 生成基于 HaWoR 的腕指轨迹初稿
    A-->>P: 世界坐标下的轨迹初稿
    P->>E: MuJoCo 试跑、修正、验收和导出
    E-->>P: 任务与物理结果、终态
    Note over P: 成功段终态作为下一段初态
  end
  P->>P: 写 result.json
```

## 评测

| 评测 | 作者报告 | 边界 |
| --- | --- | --- |
| OakInk2 重定向 | 23/25，Do as I Do 为 22/25 | 不是策略真机试验 |
| EgoDex 仿真 | Wuji、Shadow、Sharpa Wave 均为 10/12；手部自穿插率仍为 3.37%–15.29% | 同样成功率不代表接触质量相同，也不代表零穿插 |
| π0.5 仿真训练后上真机 | 每任务用 500 条仿真轨迹微调；Gento Luna V2.0 双臂配 Sharpa Wave，抓放 8/11、双手倒水 5/11、手内喷雾 6/11 | 与论文的直接轨迹回放是两条证据链，也不是 Qwen 的结果 |
| Qwen 27B 技能调用 | 薄沿碗完整任务 1/11 → 8/11；只看抓握是 3/11 → 9/11 | 是在该任务换入专用技能的结果，不是通用灵巧度或新任务零样本成功率 |

## 与其他工作对比

- **对比纯视频/逐帧关键点或直接复制人手关节角路线**：Demo2Skill 以视频手轨迹作初始化，但在物理仿真中依据物体终态与接触反馈修正腕、手指及分段时序，避免仅按几何外观或关节角匹配导致机构开合与双手交接失败。
- **对比 OakInk2 重定向基线与跨手型对照**：作者报告 OakInk2 重定向为 23/25（对比 Do as I Do 的 22/25）；EgoDex 仿真中 Wuji、Shadow 与 Sharpa Wave 均达成 10/12，但手部自穿插率分布在 3.37%–15.29%，说明相同成功率下接触质量仍存在差异。
- **对比通用基线与专用技能调用**：在薄沿碗任务上，为 Qwen 27B 换入经仿真验证封装的专用技能后，完整任务由 1/11 升至 8/11（仅看抓握 3/11 → 9/11）；该对比与 π0.5 仿真数据微调上真机、论文直接轨迹回放分属不同证据链，不可横向混并。

## 工程实践

先按[动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)复查输入尺度、关节映射及各段交接状态，再按[技能打包](../methods/agent-skill-packaging.md)保存目标条件、执行预算、最终物体状态与复验记录。论文 EgoDex 的 18.6 分钟只计动作生成阶段；README 的钢琴与折叠支架公示用时为整条仓库流程，分别约 6 小时 34 分钟和 3 小时 56 分钟，任务和计时范围都不同。

## 局限与风险

公开仓库是仿真重建、轨迹合成与验证导出的实现，依赖外部模型、工具和可用的 Codex 后端，技能目录从空白开始；未核实论文完整训练、策略权重或真机部署材料公开。复现前宜给模型调用、试跑轮数和总时长设预算；入口中多个预算默认 0 表示不限。没有运行结果，不把静态源码核查写成复现。

## 结论

值得借鉴的是用物体终态和接触验收来约束可编辑程序，而不是把一段人手视频直接等同于一条可部署策略。

## 关联页面

- [Real2Sim 纵深](../../roadmap/depth-real2sim.md)
- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)

## 参考来源

- [作者原文或官方材料](https://arxiv.org/abs/2611.39453v1)
- [论文核对记录](../../sources/papers/paper-demo2skill.md)
- [作者项目页](../../sources/sites/demo2skill.md) · [公开仓库范围](../../sources/repos/demo2skill.md)

## 推荐继续阅读

先看[一手材料](https://arxiv.org/abs/2611.39453v1)的任务与输入约定，再回到 [RUA 项目索引](../overview/robot-use-agent-december-2026-map.md)比较各路线。

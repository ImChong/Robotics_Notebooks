---
type: entity
project_id: robotarena-infinity-360
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-12
arxiv: "2612.15479"
project: https://robotarena360.github.io/
code: https://github.com/pcseanlo/RobotArena360
original:
  - ../../sources/papers/robotarena-infinity-360.md
sources:
  - ../../sources/papers/robotarena-infinity-360.md
  - ../../sources/repos/robotarena-infinity-360.md
  - ../../sources/sites/robotarena-infinity-360.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-simulation-integration.md
summary: "让实景照片成为可交互仿真任务，并用确定性物理状态评分刻画中间进展。"
---

# 开放世界机器人仿真与智能体评分 / RobotArena∞ 360: Open-World Robot Evaluation with Simulation-Native Agentic Scoring

## 一句话定义

让实景照片成为可交互仿真任务，并用确定性物理状态评分刻画中间进展。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| DROID | Distributed Robot Interaction Dataset | 该评测的实景参考来源 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 卡内基梅隆大学等 |
| 作者或维护者 | Pang-Chi Lo、Kashu Yamazaki、Yash Jangir、Brian Yang、Yidi Zhang、Katerina Fragkiadaki |

让实景照片成为可交互仿真任务，并用确定性物理状态评分刻画中间进展。

## 核心原理

由参考 RGB 图重建场景与可交互前景，结合标定相机与已知复位姿态做米制对齐及碰撞布局；编码智能体事先生成由里程碑与终止谓词构成的评分程序。生成后由人确认或修正成功条件，评测执行时不再调用模型裁判。

```mermaid
flowchart LR
  S0["用标定的参考图重建交互场景"] --> S1
  S1["预生成任务里程碑和评分代码"] --> S2
  S2["仿真执行并记录特权状态"] --> S3
  S3["检查终局成功和连续进度"]
```

## 源码运行时序图

固定提交 [`332240968`](https://github.com/pcseanlo/RobotArena360/tree/33224096810147522418a672d063db5530b0f6d2)，依据[源码入口](https://github.com/pcseanlo/RobotArena360/blob/33224096810147522418a672d063db5530b0f6d2/robotarena360/cli.py)静态追踪，未运行完整训练或评测。

```mermaid
sequenceDiagram
  participant U as 入口
  participant P as 任务管线
  participant E as 执行模块
  participant O as 产物
  U->>P: CLI 选择场景、策略和合并配置
  P->>E: Evaluator 装配场景并建立策略客户端
  E->>E: 执行回合并记录仿真状态
  E-->>O: 使用任务规范输出成功与进度
```

## 评测与证据

论文用 20 个 DROID 重建环境评测六种策略。连续进度区分终局成功率掩盖的差异；作者也发现阴影、控制器动力学和推理时延会改变结果。

## 与其他工作的对比

- **对比纯二元终局成功率评测**：通过里程碑与终止谓词记录连续物理进度，能够区分终局均失败或均成功时策略的中间完成度差异。
- **对比推理期 VLM/LLM 裁判评分**：由编码智能体预先生成确定性物理状态评分代码并经人工审核，评测执行期间不再调用大模型裁判，确保可复现性与零裁判漂移。

## 结论

基于标定实景重建与确定性物理状态评分的仿真基准，可在不依赖在线模型裁判的前提下提供更细粒度的策略退化诊断。

- 复现与横向比较不同策略时，须同时固定重建场景资产、控制步长、推理节拍与评分脚本版本。
- 「确定性」不等于「物理与语义绝对正确」：使用前仍需人工审核对象身份、几何接触与成功阈值。
- 仿真连续进度只能用于策略排序与回归排查，不能替代真机实测验收。

## 工程实践

官方仓提供 Eden/Genesis/Nyx 接入、可下载场景资产、策略适配器和评分脚本。复现时固定场景资源、控制步长、推理节拍和评分版本，再比成功与进度。

## 局限与风险

确定性不等于正确：对象身份、几何接触、成功阈值、参考条件都要审核；模拟结果不能作为实机验收。

## 关联页面

- [方法入口：embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)
- [交叉阅读：robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [论文原文归档](../../sources/papers/robotarena-infinity-360.md)
- [官方发布材料](../../sources/repos/robotarena-infinity-360.md)
- [官方项目入口](../../sources/sites/robotarena-infinity-360.md)

## 推荐继续阅读

- [RobotArena∞ 360: Open-World Robot Evaluation with Simulation-Native Agentic Scoring（arXiv HTML）](https://arxiv.org/html/2612.15479v1)

---
type: entity
project_id: grimodex
arxiv: "2612.28344"
project: https://oscarhuangwind.github.io/GrimoDex/
tags: [paper, robotics, simulation]
status: complete
updated: 2026-12-21
summary: "开发时由代理搜索并修订触觉反馈驱动的操作程序；评测时运行冻结程序，不调用语言模型。"
original: ../../sources/papers/grimodex-arxiv-2612-28344.md
sources:
  - ../../sources/papers/grimodex-arxiv-2612-28344.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-visual-perception.md
---

# GrimoDex：跨本体灵巧操作的机器人使用代理 / GrimoDex: How Far Can Robot-Use Agents Reach in Cross-Embodiment Dexterous Manipulation?

## 一句话定义

开发时由代理搜索并修订触觉反馈驱动的操作程序；评测时运行冻结程序，不调用语言模型。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RUA | Robot-Use Agent | 开发操作策略的代理 |
| CaP | Code-as-Policy | 以独立程序承载策略 |
| LSCR | Latched Stage Completion Rate | 累计阶段完成率 |

## 为什么重要

不同手型可共享触觉判据和运动工具，但稳定抓握仍取决于本体、物体和接触约束。

## 核心机制

物理层提供构型知识和手势，探索者可查询阶段反馈但看不到评测器代码、种子和真值布局；主代理、实现者与审查者将部分成果晋升至手册或通用原语库。任务程序冻结后不读任务记忆。

```mermaid
flowchart LR
  A["本体知识和任务"] --> B["代理探索与技能蒸馏"]
  B --> C["冻结触觉策略程序"] --> D["Bench2Dex 仿真评测"]
```

## 评测与对比

Bench2Dex 26 项、12 种臂手组合；四种扰动各 50 回合，预算为专家长度的 1.5 倍。成功率 80.3%、LSCR 91.6%、总分 86.4；TouchWAM-preview 69.3%、85.1%、79.0。开发阶段 26 项探索约 123 亿 token；部署省调用不等于开发便宜。

## 工程实践

筛选跨手可复用的触停判据与测量工具，换手后重新验证承力与抓取稳定性；保留开发和测试的观测边界。

## 局限与风险

Bench2Dex 是仿真；作者把实物验证留到后续。榜单不等于有官方程序下载，也不能证明跨任意手型。

## 结论

不同手型可共享触觉判据和运动工具，但稳定抓握仍取决于本体、物体和接触约束。 筛选跨手可复用的触停判据与测量工具，换手后重新验证承力与抓取稳定性；保留开发和测试的观测边界。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：区分场景设计、仿真评测和独立实物验证。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：区分模型可观察量、参考坐标和仿真真值。

## 参考来源

- [论文原文](https://arxiv.org/html/2612.28344v1)
- [一手材料核对记录](../../sources/papers/grimodex-arxiv-2612-28344.md)

## 推荐继续阅读

- [任务与场景的复现边界](../methods/robot-simulation-scene-generation.md)

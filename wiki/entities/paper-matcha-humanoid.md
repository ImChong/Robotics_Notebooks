---
type: entity
project_id: matcha-humanoid
arxiv: "2612.22832"
project: https://matcha-humanoid.github.io/
tags: [paper, whole-body-control]
status: complete
updated: 2026-12-19
original:
  - ../../sources/papers/matcha-humanoid-arxiv-2612-22832.md
sources:
  - ../../sources/papers/matcha-humanoid-arxiv-2612-22832.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
summary: "用分支试跑学习何时维持当前控制器、何时移交、以及从哪一参考帧继续。控制器冻结，上层根据腕部、脚步或全局等目标决定用谁，不直接生成力矩。"
---

# 按任务目标调度人形动作跟踪器 | Playing to Their Strengths: Matching Task Objectives to Humanoid Motion-Tracker Capabilities

## 一句话定义

用分支试跑学习何时维持当前控制器、何时移交、以及从哪一参考帧继续。

## 英文缩写速查

- **FK**（Forward Kinematics）：正运动学。

## 为什么重要

同一机体追脚步和追手腕会得到不同的最优动作；调度层允许显式交换优先级。

## 核心机制

用分支试跑学习何时维持当前控制器、何时移交、以及从哪一参考帧继续。控制器冻结，上层根据腕部、脚步或全局等目标决定用谁，不直接生成力矩。

```mermaid
flowchart LR
    A["参考动作与目标权重"] --> B
    B["观察当前状态和前后参考"] --> C
    C["选择跟踪器与参考帧"] --> D
    D["闭环执行或回退"]
```

## 实验与评测

未见过的动作片段拼成长任务时，MATCHA 在 Isaac Sim 和 MuJoCo 分别完成 84.1% 与 68.5%；同列最佳单跟踪器为 46.5% 与 40.8%。去掉回退并重新训练后分别为 75.4% 与 58.9%。这些是仿真长任务结果，不是下面的真机短参考试验。

§IV-H 与表 VI：G1 上 10 个短参考各做 3 次，成功 28/30，手写硬切 14/30；同起点和保护，均未加交接平滑。腕优先降低某些手部误差时也可能增大骨盆误差。

## 与其他工作对比

与训练单一万能跟踪器不同，它依赖现有技能库与已给的参考。加新控制器需要重采分支并重训选择器，在线结果不能外推到无参考任务。

## 工程实践

验收时记录策略交接、参考帧回退与整体成功，不能只看单模型跟踪误差。

## 局限

项目页的代码地址未核实为可下载的公开实现。

## 结论

用分支试跑学习何时维持当前控制器、何时移交、以及从哪一参考帧继续。

## 推荐继续阅读

复查§IV-H、表 VI、附录 A 和 D。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [方法入口](../methods/whole-body-motion-tracking.md)
- [应用与验证](../tasks/loco-manipulation.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.22832v1) · [作者项目页](https://matcha-humanoid.github.io/)
- [核查归档](../../sources/papers/matcha-humanoid-arxiv-2612-22832.md)

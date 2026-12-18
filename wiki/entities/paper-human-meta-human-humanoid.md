---
type: entity
project_id: human-meta-human-humanoid
arxiv: "2612.23185"
project: https://swjthedad.github.io/hmh/
tags: [paper, humanoid, control]
status: complete
updated: 2026-12-18
original:
  - ../../sources/papers/human-meta-human-humanoid.md
sources:
  - ../../sources/papers/human-meta-human-humanoid.md
related:
  - ../methods/robot-motion-retargeting-workflow.md
  - ../tasks/loco-manipulation.md
  - ./paper-supermimic.md
summary: "第三视角人类操作到仿真中分层验收。"
---

# 从单目第三视角视频重建人形带载操作 | Human, Meta-Human, Humanoid: One Small Step Toward Scaling Whole-Body Dexterous Humanoid Data from Third-Person Videos

## 一句话定义

把第三视角人类视频编译为可做动力学验收的人形带载参考。

## 英文缩写速查

- **A4R**：智能体引导的四维重建。
- **CWBR**：接触引导的全身重定向。
- **DWMC**：可微世界模型控制。

## 为什么重要

这个案例把「第三视角人类操作」和「仿真中分层验收」放在同条链路上；两端的数据与验收口径需要分开。

## 核心机制

把第三视角人类视频编译为可做动力学验收的人形带载参考。稳定持握期间用共享的物体相对腕姿补足遮挡；重定向联合处理接触、腕位姿、全身姿态和落脚点。残差策略在可微模型中推演机器人、物体和接触，输出参考角修正。

```mermaid
flowchart LR
  N0["第三视角人类操作"] --> N1
  N1["三维重建及稳定接触段"] --> N2
  N2["接触引导的重定向"] --> N3
  N3["可微残差控制"] --> N4
  N4["仿真中分层验收"]
```

## 实验与评测

InterCap 18 段接触识别 Macro-F1 0.941 对 0.690。六任务 125 段视频中 85 段通过参考生成，每段 128 次随机试验。10,880 次 MuJoCo-Warp 仿真不在回合中重置物体；参考跟踪 76.7%，附加禁止下肢接触 73.6%，再加姿态及步态限制 46.3%。

## 与其他工作对比

在 12 条固定纸箱与拖把参考轨迹的受控对比（Table 4，S2 每条 64 次试验）中，稳定化世界模型控制（Stabilized WM Phase II）取得 65.9% 总体成功率与 76.9% 平均完成度，优于基线世界模型控制器（Baseline WM Phase II：44.3% SR / 63.2% CF）及关节 PD 回放（0.0% SR / 16.1% CF）。相对已有重定向与视频转人形框架（Table 5）：InterMimic 依赖多目动捕且未覆盖室内障碍，VideoMimic 支持单目视频与地形家具但缺少五指灵巧手与自由物体动力学，HDMI/OmniRetarget/EMR/HOI-Retarget 亦各自缺失五指动作、双足平衡或室内障碍建模，而本工作在同一闭环仿真管线中同时支持上述维度。

## 源码运行时序图

不适用。本次未核实可运行的官方实现；上图来自原文公开说明，不表示代码调用关系。

## 工程实践

复验优先锁定输入来源、机器人本体与执行条件，再按上面列出的协议比较。同一案例的平均得分、任务通过率与真机证据不可互换。

## 局限与风险

单目尺度和遮挡仍会产生误差；初态可能比视频首帧晚。只有仿真 A3 Ultra 的批量评测，不是真机成功率。项目页写代码待发布，作者计划重构后公开。

## 结论

把第三视角人类视频编译为可做动力学验收的人形带载参考。

- 复查训练和上线分别保留哪些模块。
- 记录评测分母与适用条件。
- 清楚标注相应代码、权重和公开验证的边界。

## 关联页面

- [机器人重定向工作流](../methods/robot-motion-retargeting-workflow.md)
- [移动操作](../tasks/loco-manipulation.md)
- [SuperMimic](./paper-supermimic.md)

## 参考来源

- [项目页核对](../../sources/sites/human-meta-human-humanoid.md)

- [一手原文及核对记录](../../sources/papers/human-meta-human-humanoid.md)
- [作者项目页](https://swjthedad.github.io/hmh/)

## 推荐继续阅读

对照原文所列训练流程、对应的实验设置和限制；以官方材料而非本页数值替代验收。
